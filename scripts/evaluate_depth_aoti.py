#!/usr/bin/env python3
"""Diff a compiled depth package against the eager reference stored in a snapshot.

    python scripts/evaluate_depth_aoti.py \
        --package outputs/aoti/moge-3-vitg/fp32_640x480_r3/moge_depth.pt2 \
        --dataset-pt2 outputs/dataset_depth.pt2

The reference is `depth_eager` / `mask_eager`: what the eager export-safe model produced
for the very same input tensors, recorded by scripts/export_dataset.py. So the reported
numbers are a plain elementwise difference between two depth maps in metres, on the
pixels both call valid, plus the number of pixels on which the two masks disagree.
There is no scale alignment: both maps come from the same model on the same inputs.

Unlike run_depth_aoti.py --compare-eager this needs neither the checkpoint nor the
model code, only the package and the snapshot.

--precision must match how the snapshot's eager reference was produced, and for fp16
how the package was built; both are checked at startup, because a mismatch shows up as
a difference in the depths and reads as a broken build.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Must precede torch/moge imports; this also matches the compiled runner's setup.
import depth_export_common as common  # noqa: E402

import torch  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True,
                        help="compiled AOTInductor .pt2 package")
    parser.add_argument("--dataset-pt2", type=Path, required=True,
                        help="dataset snapshot containing the model inputs and depth_eager")
    parser.add_argument("--device", default="cuda",
                        help="device for the snapshot tensors; must match the compiled package")
    common.add_precision_arg(parser)
    args = parser.parse_args()

    if not args.package.is_file():
        raise SystemExit(f"no such compiled package: {args.package}")

    precision = common.apply_precision(args)
    manifest = common.check_manifest(args.package)
    common.check_precision(manifest, precision)
    payload = common.load_snapshot(args.dataset_pt2)
    common.check_eager_meta(payload, precision)
    common.check_model_matches("the snapshot's eager reference came from another model "
                               "than the package was built from",
                               payload.get("model"), manifest.get("model"))

    print(f"loading compiled package {args.package} ...")
    runner = torch._inductor.aoti_load_package(str(args.package))

    total = None
    for row in payload["frames"]:
        name = row["name"]
        inputs = (row["image"].to(args.device).contiguous(), row["fov_x"].to(args.device))
        common.check_input_shape(manifest, inputs, name)
        reference = (row["depth_eager"].to(args.device), row["mask_eager"].to(args.device))
        with torch.no_grad():
            prediction = common.as_outputs(runner(*inputs))
        try:
            sums = common.diff_sums(prediction, reference)
        except ValueError as error:
            raise SystemExit(f"{name}: {error}") from error
        total = common.merge_sums(total, sums)
        print(f"[{name}] {common.format_diff(sums)}")

    if total is None:
        raise SystemExit("the snapshot contains no images")
    print(f"\noverall ({len(payload['frames'])} image(s), {int(total['valid'])} valid pixels)")
    print(common.format_diff(total))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
