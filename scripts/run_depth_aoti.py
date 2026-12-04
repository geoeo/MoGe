#!/usr/bin/env python3
"""Run a compiled AOTInductor depth package over images.

Takes the same image-selection arguments as the other export scripts:

    python scripts/run_depth_aoti.py \
        --package outputs/aoti/moge-3-vitg/fp32_640x480_r3/moge_depth.pt2

    python scripts/run_depth_aoti.py --package ... \
        --dataset-pt2 outputs/dataset_depth.pt2 \
        --compare-eager --benchmark --output-dir outputs/aoti_depth

The build directory's build_info.json is checked at startup, to catch a torch version
that no longer matches the one that compiled the package, and an image size the package
was not compiled for (--resolution resizes the images to the size it wants).

--precision sets the arithmetic mode of this process, which is what a float32 package
then computes in: the mode is not compiled in (see moge/export/precision.py). It
defaults to fp32, the mode in which --compare-eager is a verdict on the build. fp16 is
the exception: it is compiled in, so a package exported under fp16 is run with
--precision fp16.

One caveat on --compare-eager: the eager model built here is the export-safe one the
package was compiled from (moge/export/depth_pipeline.py), with --checkpoint,
--refine-steps and --resolution-level as given here -- they have to match the build,
and build_info.json is checked for it. The reported diff is therefore
package-vs-inductor, which is what you want when checking that a build is sound. It is
*not* the gap against the depth `MoGeModel.infer` produces; scripts/check_depth_export.py
measures that. The eager model runs over all images first and is taken off the GPU
before the package is loaded, so the two never hold the weights at the same time.

Step 2 of 2. This is the Python stand-in for the C++ loader: it drives the same .pt2
through torch._inductor.aoti_load_package(), the counterpart of C++'s
torch::inductor::AOTIModelPackageLoader.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Must precede any `moge` import: sets XFORMERS_DISABLED.
import depth_export_common as common  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def time_calls(fn, inputs, iters: int) -> float:
    """Mean milliseconds per call, after two untimed warm-up calls."""
    with torch.no_grad():
        for _ in range(2):
            fn(*inputs)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(iters):
            fn(*inputs)
        torch.cuda.synchronize()
    return (time.perf_counter() - started) / iters * 1000


def colorize(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Depth as a BGR image, 2nd..98th percentile of the valid pixels, invalid black."""
    image = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if mask.any():
        low, high = np.percentile(depth[mask], (2, 98))
        scaled = np.clip((np.where(mask, depth, low) - low) / max(high - low, 1e-9), 0, 1)
        image = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        image[~mask] = 0
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_frame_args(parser)
    common.add_model_args(parser)
    parser.add_argument("--package", type=Path, required=True,
                        help="compiled .pt2 package to run (from aot_compile_depth.py)")
    common.add_precision_arg(parser)
    parser.add_argument("--compare-eager", action="store_true",
                        help="also build the eager model and diff against it. NOTE: that "
                             "is the export-safe model the package was compiled from, "
                             "not MoGeModel.infer; see scripts/check_depth_export.py.")
    parser.add_argument("--benchmark", action="store_true",
                        help="time the package (and the eager model, with --compare-eager)")
    parser.add_argument("--bench-iters", type=int, default=8, help="benchmark iterations")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="write depth_<image>.npy (H x W, metres, inf where invalid), "
                             "mask_<image>.npy and a colour-coded depth_<image>.png here")
    parser.add_argument("--clean", action="store_true",
                        help="empty --output-dir first, so results of earlier runs do "
                             "not mix with the new ones")
    args = common.parse_args(parser)

    if not args.package.is_file():
        raise SystemExit(f"no such package: {args.package} (build it with aot_compile_depth.py)")

    precision = common.apply_precision(args)
    manifest = common.check_manifest(args.package)
    common.check_precision(manifest, precision)

    # The eager pass comes first and is finished before the package is loaded: each of
    # the two holds the weights on the GPU, and together they do not fit a 12 GiB card
    # for ViT-G (common.release_gpu_memory()). The references wait on the CPU.
    references: dict[str, tuple[torch.Tensor, torch.Tensor, float | None]] = {}
    if args.compare_eager:
        print("building eager model for comparison ...")
        model = common.build_model(args)
        common.check_model_matches("the package was built from another model than "
                                   "--checkpoint/--refine-steps/--resolution-level select "
                                   "for the eager comparison",
                                   manifest.get("model"),
                                   common.model_info(args, num_tokens=model.num_tokens))
        depth = mask = None
        for name, inputs in common.iter_frames(args):
            common.check_input_shape(manifest, inputs, name)
            with torch.no_grad():
                depth, mask = model(*inputs)
            eager_ms = time_calls(model, inputs, args.bench_iters) if args.benchmark else None
            references[name] = (depth.cpu(), mask.cpu(), eager_ms)
        common.release_gpu_memory(model)
        del model, depth, mask
        print(f"  eager reference for {len(references)} image(s); eager model released")

    print(f"loading {args.package} ...")
    # No device argument: the package is compiled for one device and carries it.
    # --device still decides where the input tensors are placed, and must agree.
    runner = torch._inductor.aoti_load_package(str(args.package))

    if args.output_dir:
        if args.clean:
            common.clean_dir(args.output_dir)
        args.output_dir.mkdir(parents=True, exist_ok=True)

    total = None
    count = 0
    for name, inputs in common.iter_frames(args):
        common.check_input_shape(manifest, inputs, name)
        count += 1
        with torch.no_grad():
            depth, mask = common.as_outputs(runner(*inputs))
        valid = depth[mask]
        print(f"\n[{name}]")
        if valid.numel():
            print(f"  depth {tuple(depth.shape)} on {depth.device} range=[{valid.min():.3f}, "
                  f"{valid.max():.3f}] m mean={valid.mean():.3f} m, {mask.float().mean() * 100:.1f}% valid")
        else:
            print(f"  depth {tuple(depth.shape)} on {depth.device}: no valid pixel")

        reference = None
        if name in references:
            reference = tuple(tensor.to(depth.device) for tensor in references[name][:2])
            sums = common.diff_sums((depth, mask), reference)
            total = common.merge_sums(total, sums)
            print(f"  vs eager: {common.format_diff(sums)}")

        if args.benchmark:
            per_call = time_calls(runner, inputs, args.bench_iters)
            line = (f"  {per_call:.1f} ms/call over {args.bench_iters} iters "
                    f"({1000 / per_call:.2f} calls/s)")
            if reference is not None:
                line += f"; eager {references[name][2]:.1f} ms/call"
            print(line)

        if args.output_dir:
            depth_np, mask_np = depth[0].cpu().numpy(), mask[0].cpu().numpy()
            np.save(args.output_dir / f"depth_{name}.npy", depth_np)
            np.save(args.output_dir / f"mask_{name}.npy", mask_np)
            cv2.imwrite(str(args.output_dir / f"depth_{name}.png"), colorize(depth_np, mask_np))
            if reference is not None:
                np.save(args.output_dir / f"depth_{name}_eager.npy", reference[0][0].cpu().numpy())
            print(f"  wrote depth_{name}.npy/.png and mask_{name}.npy to {args.output_dir}")

    if count == 0:
        raise SystemExit("the image selection is empty")
    print(f"\nran {count} image(s)")
    if str(args.device).startswith("cuda"):
        # torch's counters see the package's intermediates only. Its weights are
        # allocated by the AOTInductor runtime itself, and the CUDA context comes on
        # top; nvidia-smi's figure for the process has all three, and since torch does
        # not hand cached memory back, its value now is the peak.
        line = (f"GPU memory of the package: intermediates peak at "
                f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB "
                f"({torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved by torch)")
        process_mib = common.process_gpu_memory_mib()
        if process_mib is not None:
            line += f"; {process_mib / 1024:.2f} GiB for the whole process with weights and CUDA context"
        print(line)
    if total is not None:
        print(f"package vs eager over all images: {common.format_diff(total)}")
        if precision in ("tf32", "default"):
            print(f"NOTE: under --precision {precision} package and eager do not round "
                  f"alike; run with --precision fp32 to judge the build (see "
                  f"docs/aoti_export.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
