#!/usr/bin/env python3
"""Check the export-safe refiner against FlexGEMM, eager and compiled, on identical inputs.

    python scripts/check_export_refiner.py --count 3
    python scripts/check_export_refiner.py --input example_images --fov-x 60 \
        --resolution 640x480 --checkpoint pretrained/moge-3-vitl.pt

`TorchSparseRefiner` (moge/export/sparse_unet_torch.py) replaces the FlexGEMM refiner in
everything these scripts export. This is the test that it is the same function, and
that AOTInductor compiles it correctly. For every selected image it captures the
refiner's inputs out of `MoGeModel.infer`, one per refinement step, and compares on
exactly those tensors, in full fp32:

  1. FlexGEMM's refiner (with its own TF32 switch turned off) vs TorchSparseRefiner,
     eager. Expected: float32 rounding, ~1e-9 mean and below 1e-6 in log-depth.
  2. TorchSparseRefiner eager vs the same module compiled by AOTInductor to a
     temporary package. Expected: the same.
  3. For scale, TorchSparseRefiner eager vs itself with the input perturbed by 1e-7
     relative, i.e. by one float32 rounding step.

Why this exists beside the end-to-end comparisons. The refiner quantises log-depth
into bins before it convolves, so a rounding-size change of its input can move a pixel
into another bin and change that pixel's output by a percent (line 3 shows it). An
end-to-end "package vs eager" figure after three refinement steps is therefore
dominated by amplified rounding of the network in front of the refiner, and cannot tell
a sound refiner from a subtly wrong one. Comparing on identical inputs can: the one
miscompile met so far (see the note on z-major keys in sparse_unet_torch.py) passed
eager and `ExportedProgram.module()` and showed only in the compiled package, as a
difference the size of the whole refinement update.

Exits non-zero if either comparison exceeds its limit.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Must precede any `moge` import: sets XFORMERS_DISABLED.
import depth_export_common as common  # noqa: E402

import flex_gemm  # noqa: E402
import torch  # noqa: E402

from moge.export.sparse_unet_torch import TorchSparseRefiner  # noqa: E402

# Largest tolerated difference in log-depth on identical inputs, in full fp32.
MAX_LOGZ_DIFFERENCE = 1e-5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_frame_args(parser)
    common.add_model_args(parser)
    parser.add_argument("--skip-compile", action="store_true",
                        help="only compare against FlexGEMM in eager; skip the AOTInductor part")
    args = common.parse_args(parser)
    if args.refine_steps < 1:
        raise SystemExit("--refine-steps must be at least 1: there is no refiner to check otherwise")

    # Full fp32 on both sides. FlexGEMM does not follow torch's flags; it has its own.
    args.precision = "fp32"
    common.apply_precision(args)
    flex_gemm.config.SPCONV_ALLOW_TF32 = False

    core = common.load_core(args)
    num_tokens = common.resolve_num_tokens(core, args)

    # Capture what MoGeModel.infer hands its refiner, and what FlexGEMM returns.
    captured: list[tuple[str, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    flexgemm_refine = core._refine_logz
    current = {"name": "", "step": 0}

    def spy(point_coord, encoder_feature):
        result = flexgemm_refine(point_coord, encoder_feature)
        captured.append((current["name"], current["step"], point_coord.clone(),
                         encoder_feature.clone(), result.clone()))
        current["step"] += 1
        return result

    core._refine_logz = spy
    print(f"capturing refiner inputs from MoGeModel.infer ({num_tokens} tokens, "
          f"{args.refine_steps} steps) ...")
    for name, (image, fov_x) in common.iter_frames(args):
        current.update(name=name, step=0)
        core.infer(image[0], num_tokens=num_tokens, fov_x=fov_x.item(),
                   refine_steps=args.refine_steps, use_fp16=False)
    core._refine_logz = flexgemm_refine
    if not captured:
        raise SystemExit("the image selection is empty")
    # Two things about these tensors. infer() runs under inference_mode, so they are
    # copied outside it to be traceable. And they are made contiguous: the first step's
    # point map is a permuted view (channels-first strides), the later ones are not,
    # and a compiled package reads its inputs with the strides of the tracing example
    # without checking. Fed the other layout it sees scrambled depths -- which, here,
    # shows up as an out-of-memory error, because scrambled depths do not pool.
    captured = [(name, step, *(tensor.contiguous().clone() for tensor in tensors))
                for name, step, *tensors in captured]

    refiner = TorchSparseRefiner(core.refiner, core.refiner_depth_resolution).to(args.device).eval()

    runner = None
    if not args.skip_compile:
        example = (captured[0][2], captured[0][3])
        print(f"compiling the refiner alone for a {tuple(example[0].shape[1:3])} point map ...")
        started = time.time()
        scratch = tempfile.TemporaryDirectory()
        with torch.no_grad():
            exported = torch.export.export(refiner, example)
            package = torch._inductor.aoti_compile_and_package(
                exported, package_path=str(Path(scratch.name) / "refiner.pt2"))
        print(f"  {len(list(exported.graph.nodes))} graph nodes, compiled in {time.time() - started:.0f}s")
        runner = torch._inductor.aoti_load_package(package)

    torch.manual_seed(0)
    worst_flexgemm = worst_package = 0.0
    for name, step, point_coord, encoder_feature, flexgemm_out in captured:
        with torch.no_grad():
            ours = refiner(point_coord, encoder_feature)
            perturbed = refiner(point_coord * (1 + 1e-7 * torch.randn_like(point_coord)), encoder_feature)
        update = (ours - point_coord[..., 2].float()).abs()
        versus_flexgemm = (ours - flexgemm_out).abs()
        sensitivity = (perturbed - ours).abs()
        worst_flexgemm = max(worst_flexgemm, versus_flexgemm.max().item())
        line = (f"[{name} step {step}] update mean={update.mean():.1e} max={update.max():.1e} | "
                f"vs FlexGEMM mean={versus_flexgemm.mean():.1e} max={versus_flexgemm.max():.1e}")
        if runner is not None:
            with torch.no_grad():
                compiled = runner(point_coord, encoder_feature)
            compiled = compiled[0] if isinstance(compiled, (list, tuple)) else compiled
            versus_package = (compiled - ours).abs()
            worst_package = max(worst_package, versus_package.max().item())
            line += f" | package vs eager mean={versus_package.mean():.1e} max={versus_package.max():.1e}"
        line += f" | input +-1e-7: mean={sensitivity.mean():.1e} max={sensitivity.max():.1e}"
        print(line)

    print(f"\nlog-depth, largest difference on identical inputs over {len(captured)} refiner calls "
          f"(limit {MAX_LOGZ_DIFFERENCE:g}):")
    failed = False
    for label, worst, ran in (("TorchSparseRefiner vs FlexGEMM", worst_flexgemm, True),
                              ("compiled package vs eager", worst_package, runner is not None)):
        if not ran:
            print(f"  {label}: skipped")
            continue
        ok = worst <= MAX_LOGZ_DIFFERENCE
        failed |= not ok
        print(f"  {label}: {worst:.2e}  {'ok' if ok else 'FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
