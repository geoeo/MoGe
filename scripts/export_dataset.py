#!/usr/bin/env python3
"""Export the selected images' input tensors, and the eager reference depth for them,
to a .pt2 snapshot.

    python scripts/export_dataset.py --input custom/realm_2_100m_w_tandem/imgs \
        --count 3 --output outputs/dataset_depth.pt2
    python scripts/export_dataset.py --resolution 1024x768 --refine-steps 1 --count 3

The resulting .pt2 is self-contained: pass it to aot_compile_depth.py,
run_depth_aoti.py and evaluate_depth_aoti.py via --dataset-pt2, and nothing is re-read
from the image folder.

Each image also carries `depth_eager` and `mask_eager`: what the eager export-safe
model (moge/export/depth_pipeline.py) produces for it. That is the reference
evaluate_depth_aoti.py scores a compiled package against.

Because the model is run here, this script needs the checkpoint and a GPU, and
--checkpoint, --refine-steps, --resolution-level and --precision must match what the
package under test is compiled with. All four are recorded in the snapshot and checked
before any comparison.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Must precede any `moge` import: sets XFORMERS_DISABLED.
import depth_export_common as common  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_frame_args(parser)
    common.add_model_args(parser)
    common.add_precision_arg(parser)
    parser.add_argument("--output", type=Path,
                        default=common.REPO_ROOT / "outputs" / "dataset_depth.pt2",
                        help="destination .pt2 holding the input tensors and the eager reference")
    args = common.parse_args(parser)
    if args.dataset_pt2 is not None:
        raise SystemExit("--dataset-pt2 is an input of the other scripts; this one writes it (--output)")

    # Before the model is built: the eager reference is only valid for the mode it was
    # produced under, and that is what gets recorded.
    precision = common.apply_precision(args)

    print("building model ...")
    model = common.build_model(args)
    saved = common.export_dataset(args, model, args.output, precision)
    print(f"saved input tensors + eager reference to {saved} "
          f"({saved.stat().st_size / 2**20:.0f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
