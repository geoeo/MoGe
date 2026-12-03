#!/usr/bin/env python3
"""Measure how far the export-safe depth model is from `MoGeModel.infer`.

    python scripts/check_depth_export.py --count 3
    python scripts/check_depth_export.py --precision fp16 --checkpoint pretrained/moge-3-vitl.pt
    python scripts/check_depth_export.py --flexgemm-tf32 off      # isolate the implementation

The other scripts compare a compiled package with the eager `DepthExport` it was
compiled from, which says whether the *compile* is sound. This one answers the other
question: is `DepthExport` the same function as the pipeline it stands in for? It runs

    reference   MoGeModel.infer(image, fov_x=..., refine_steps=..., use_fp16=...)
                in a child process, so that it runs as scripts/depth_inference.py runs
                it: xformers enabled, FlexGEMM refiner, scipy shift recovery.
    ours        DepthExport (moge/export/depth_pipeline.py), eager, in this process.

and reports their difference per image, plus the share of it that the shift recovery
accounts for on its own. The reference is computed twice, and the difference between
its two runs is printed alongside: that is the resolution of the comparison.

What to expect. `DepthExport` substitutes three things, and they are not equally exact:

  * the refiner is the same function as FlexGEMM's to float32 rounding -- but only
    when both compute in the same arithmetic. FlexGEMM's convolutions use TF32 unless
    `flex_gemm.config.SPCONV_ALLOW_TF32` is turned off, whatever torch's flags say, so
    under --precision fp32 the reference refines in TF32 and ours in fp32.
    --flexgemm-tf32 off turns it off in the reference and shows the two agree.
  * the shift recovery converges, where scipy stops at `ftol=1e-3`; the two shifts
    differ by a small constant offset over the whole image.
  * the image resize is within torch's own CPU/CUDA spread of `F.interpolate`.

The refinement is also sensitive to its input: MoGe's own two runs of the same image
differ (FlexGEMM is not bit-reproducible), so a pixel on a depth edge can move by far
more than the mean.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Must precede any `moge` import: sets XFORMERS_DISABLED (except in the reference child).
import depth_export_common as common  # noqa: E402

import torch  # noqa: E402

from moge.export.focal_shift import solve_shift  # noqa: E402
from moge.utils.geometry_torch import recover_focal_shift  # noqa: E402


def reference_child(args) -> int:
    """Run MoGeModel.infer over the selected images and save (depth, mask) per image."""
    import flex_gemm

    from moge.export.precision import is_half

    if args.flexgemm_tf32 == "off":
        flex_gemm.config.SPCONV_ALLOW_TF32 = False
    common.apply_precision(args)
    core = common.load_core(args)
    num_tokens = common.resolve_num_tokens(core, args)
    results = []
    for name, (image, fov_x) in common.iter_frames(args):
        row = {"name": name}
        for suffix in ("", "_again"):   # twice: FlexGEMM is not bit-reproducible
            output = core.infer(image[0], num_tokens=num_tokens, fov_x=fov_x.item(),
                                refine_steps=args.refine_steps, use_fp16=is_half(args.precision))
            row["depth" + suffix] = output["depth"][None].cpu()
            row["mask" + suffix] = output["mask"][None].cpu()
        results.append(row)
    torch.save(results, args.reference_out)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_frame_args(parser)
    common.add_model_args(parser)
    common.add_precision_arg(parser)
    parser.add_argument("--flexgemm-tf32", choices=["default", "off"], default="default",
                        help="default: leave FlexGEMM as MoGeModel.infer runs it (TF32 "
                             "convolutions). off: full fp32 in the reference's refiner, "
                             "to compare the two implementations in the same arithmetic.")
    parser.add_argument("--reference-out", type=Path, default=None, help=argparse.SUPPRESS)
    args = common.parse_args(parser)

    if args.reference_out is not None:
        return reference_child(args)

    precision = common.apply_precision(args)

    print("running MoGeModel.infer in a child process (xformers enabled, FlexGEMM, scipy) ...")
    with tempfile.TemporaryDirectory() as scratch:
        reference_path = Path(scratch) / "reference.pt"
        environment = dict(os.environ, MOGE_EXPORT_KEEP_XFORMERS="1")
        environment.pop("XFORMERS_DISABLED", None)
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--reference-out", str(reference_path)],
                       check=True, env=environment, stdout=subprocess.DEVNULL)
        references = torch.load(str(reference_path), map_location=args.device)

    print("building the export-safe model ...")
    model = common.build_model(args)
    half = model.half

    total = None
    noise = None
    worst_shift = 0.0
    for (name, (image, fov_x)), reference in zip(common.iter_frames(args), references, strict=True):
        if name != reference["name"]:
            raise RuntimeError(f"image order mismatch: {name!r} != {reference['name']!r}")
        with torch.no_grad():
            ours = model(image, fov_x)
            # The shift recovery on its own: both solvers on our point map.
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                points, mask, metric_scale = model._network(image)
            points, mask_binary, metric_scale = points.float(), mask.float() > 0.5, metric_scale.float()
            aspect_ratio = image.shape[-1] / image.shape[-2]
            focal = aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5 / torch.tan(torch.deg2rad(fov_x.float() / 2))
            _, shift_scipy = recover_focal_shift(points, mask_binary, focal=focal)
            shift_ours = solve_shift(points, mask_binary, focal)
        shift_gap = ((shift_ours - shift_scipy).abs() * metric_scale).max().item()
        worst_shift = max(worst_shift, shift_gap)

        sums = common.diff_sums(ours, (reference["depth"], reference["mask"]))
        total = common.merge_sums(total, sums)
        noise = common.merge_sums(noise, common.diff_sums((reference["depth_again"], reference["mask_again"]),
                                                          (reference["depth"], reference["mask"])))
        print(f"[{name}] {common.format_diff(sums)} | shift solver alone: {shift_gap:.3e} m")

    if total is None:
        raise SystemExit("the image selection is empty")
    print(f"\nexport-safe model vs MoGeModel.infer over {len(references)} image(s), "
          f"precision {precision}, FlexGEMM TF32 {args.flexgemm_tf32}:")
    print(common.format_diff(total))
    print(f"largest depth offset from the shift solver alone: {worst_shift:.3e} m")
    print("for scale, MoGeModel.infer vs its own second run on the same images:")
    print(common.format_diff(noise))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
