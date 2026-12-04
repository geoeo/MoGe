#!/usr/bin/env python3
"""Compile the MoGe-3 depth pipeline to a self-contained AOTInductor .pt2 package.

    python scripts/aot_compile_depth.py --count 1
    python scripts/aot_compile_depth.py --dataset-pt2 outputs/dataset_depth.pt2 --clean
    python scripts/aot_compile_depth.py --precision fp16 --refine-steps 1 \
        --resolution 1024x768 --output-dir /opt/models/moge

What is compiled is `DepthExport` (moge/export/depth_pipeline.py): the depth path of
`MoGeModel.infer(image, fov_x=...)` and nothing else of the model.

    depth, mask = package(image, fov_x)

    image  [1, 3, H, W]  float32, RGB, 0..1, contiguous
    fov_x  [1]           float32, horizontal field of view in degrees
    depth  [1, H, W]     float32, metres, +inf where mask is False
    mask   [1, H, W]     bool

Three things are parameters of a build, and all three are baked into the graph:

  --precision        the arithmetic mode; see below.
  --refine-steps     the number of sparse refinement iterations (0 leaves the refiner
                     out).
  --resolution       the image size WIDTHxHEIGHT. The first selected image, resized to
                     it, becomes the tracing example; a package accepts exactly that
                     size.

--resolution-level (MoGe's internal token count) is baked in as well. It is independent
of the image size and decides most of the run time.

The default build directory is named after all of them,
outputs/aoti/<checkpoint>/<precision>_<width>x<height>_r<refine steps>/, and holds
moge_depth.pt2 and its build_info.json. The package alone is enough to run inference:
the compiled .so, the weights and every generated kernel live inside one zip archive,
which the loader unpacks to a temporary directory. Copy it anywhere.

    Python: torch._inductor.aoti_load_package(path)
    C++:    torch::inductor::AOTIModelPackageLoader loader(path);
            loader.run(inputs);

A package is locked to the torch that built it, so it must be recompiled after a torch
upgrade. build_info.json records the version and run_depth_aoti.py reports a mismatch
at startup.

Precision. fp32, tf32 and default are float32 modes of the *running process*: cuDNN and
cuBLAS read the TF32 flags at call time, so --precision here only sets the mode of the
build's own check against eager (moge/export/precision.py). fp16 is the exception: the
network is exported under float16 autocast, as `MoGeModel.infer(use_fp16=True)` runs it,
and such a package computes in float16 whatever the loading process sets.

Step 1 of 2. Takes a few minutes.
"""

import argparse
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Must precede any `moge` import: sets XFORMERS_DISABLED.
import depth_export_common as common  # noqa: E402

import torch  # noqa: E402

# Above these mean relative depth differences against the eager model, a build gets a
# warning. They are a few times the largest value measured on a sound build
# (docs/aoti_export.md has the table): 1e-6 for fp32 without refinement; up to 4e-4 for
# fp32 with it, because the refiner's depth binning amplifies rounding; up to 7e-4 for
# fp16, where fused and unfused kernels do not round alike to begin with.
FP32_MEAN_REL_LIMIT_UNREFINED = 1e-5
FP32_MEAN_REL_LIMIT = 2e-3
FP16_MEAN_REL_LIMIT = 5e-3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_frame_args(parser)
    common.add_model_args(parser)
    common.add_precision_arg(parser)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="build directory, created if absent (default: "
                             "outputs/aoti/<checkpoint>/<precision>_<width>x<height>_r<steps>/). "
                             "Holds the moge_depth.pt2 package and its build_info.json.")
    parser.add_argument("--clean", action="store_true",
                        help="empty the build directory first")
    parser.add_argument("--skip-check", action="store_true",
                        help="skip loading the package and comparing against eager")
    args = common.parse_args(parser)

    precision = common.apply_precision(args)

    print("building model ...")
    model, inputs = common.build_model_and_inputs(args)

    height, width = inputs[0].shape[-2:]
    rows, cols = model.token_grid(height, width)
    print(f"  token grid {rows}x{cols}, refiner point map {cols * 16}x{rows * 16}")
    resize_error = model.image_resize_error(inputs[0])
    print(f"  image resize {width}x{height} -> {cols * 14}x{rows * 14}: substituted filter is "
          f"{resize_error:.1e} from F.interpolate(antialias=True)")
    if resize_error > 1e-4:   # torch's own CPU and CUDA kernels are ~3e-5 apart
        raise SystemExit("the export-safe image resize does not reproduce F.interpolate; "
                         "see moge/export/image_resize.py")
    build_dir = (args.output_dir or common.default_build_dir(args, precision, width, height)).resolve()
    if args.clean:
        common.clean_dir(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    output = build_dir / common.PACKAGE_NAME

    with torch.no_grad():
        reference = model(*inputs)
    valid = reference[0][reference[1]]
    print(f"  eager depth {tuple(reference[0].shape)} range=[{valid.min():.3f}, {valid.max():.3f}] m, "
          f"{reference[1].float().mean() * 100:.1f}% valid")

    print("exporting the graph ...")
    with torch.no_grad():
        exported = torch.export.export(model, inputs)
    targets = [str(node.target) for node in exported.graph.nodes]
    print(f"  {len(targets)} graph nodes")
    if any("_aa" in target for target in targets):
        # Not fatal: the proxy executor does run it. But it means the substitution in
        # moge/export/image_resize.py is not in effect, which nothing here should allow.
        print("  WARNING: an antialias resize op is in the graph; it will go through "
              "the proxy executor (see moge/export/image_resize.py)")

    print(f"compiling -> {output} (a few minutes) ...")
    started = time.time()
    with torch.no_grad():
        package = Path(torch._inductor.aoti_compile_and_package(exported, package_path=str(output)))
    print(f"  compiled in {time.time() - started:.0f}s "
          f"({package.stat().st_size / 2**20:.0f} MiB)")

    # The eager model has done its part: the reference is computed and the graph is
    # compiled. Release it before the package is loaded, so that the weights are on the
    # GPU once and not twice (common.release_gpu_memory()).
    num_tokens = model.num_tokens
    common.release_gpu_memory(model)
    del model, exported

    check = {"precision": precision, "ran": False}
    if not args.skip_check:
        runner = torch._inductor.aoti_load_package(str(package))
        with torch.no_grad():
            got = runner(*inputs)
        sums = common.diff_sums(got, reference)
        print(f"  package vs eager: {common.format_diff(sums)}")
        check.update(ran=True, mean_rel=common.mean_rel(sums), max_abs_m=sums["max_abs"],
                     mask_diff_px=int(sums["mask_diff"]))
        if precision == "fp16":
            limit = FP16_MEAN_REL_LIMIT
        else:
            limit = FP32_MEAN_REL_LIMIT if args.refine_steps > 0 else FP32_MEAN_REL_LIMIT_UNREFINED
        if precision in ("tf32", "default"):
            print(f"  (under --precision {precision} package and eager do not round "
                  f"alike; check with --precision fp32 to judge the build)")
        elif check["mean_rel"] > limit:
            print(f"  WARNING: mean relative depth difference above {limit:g} against "
                  f"the eager model under {precision} -- more than was measured on any "
                  f"sound build, the build is suspect")
        if args.refine_steps > 0:
            print("  (with refinement this figure is mostly amplified rounding; "
                  "scripts/check_export_refiner.py compares the compiled refiner on "
                  "identical inputs and is the sharper test)")

    common.write_manifest(build_dir, output.name, args, num_tokens, (rows, cols), inputs, check)
    audit(package)

    print(f"\nbuild directory: {build_dir}")
    print(f"run it with: python scripts/run_depth_aoti.py --package {package} "
          f"--precision {precision}")
    return 0


def audit(package: Path) -> None:
    """Report what the .pt2 package contains, by file type.

    Everything the runtime needs is inside the archive -- the compiled .so, the weights
    and the generated kernels -- and nothing is referenced by an absolute path, so the
    package is relocatable. This just makes the contents visible.
    """
    with zipfile.ZipFile(package) as archive:
        entries = [e for e in archive.infolist() if not e.is_dir()]

    mib = lambda items: sum(i.file_size for i in items) / 2**20
    by_ext: dict[str, list[zipfile.ZipInfo]] = {}
    for entry in entries:
        by_ext.setdefault(Path(entry.filename).suffix or "(none)", []).append(entry)

    print(f"  {len(entries)} entries, {mib(entries):.0f} MiB uncompressed:")
    for ext, items in sorted(by_ext.items(), key=lambda kv: -mib(kv[1])):
        print(f"    {len(items):>4} {ext:<8} {mib(items):>8.1f} MiB")
    if not by_ext.get(".so"):
        print("  WARNING: no .so inside the package")


if __name__ == "__main__":
    raise SystemExit(main())
