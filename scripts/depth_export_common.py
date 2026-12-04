"""Shared pieces for the depth export pipeline.

IMPORTANT: importing this module sets `XFORMERS_DISABLED` before anything under `moge`
is imported. It is read at *import* time
(moge/model/modules/dinov2/layers/swiglu_ffn.py): with xformers present, the ViT-G
backbone's feed-forward layers are xformers' fused SwiGLU, an opaque custom op that
`torch.export` cannot capture. The fallback is the plain `SwiGLUFFN` in the same file,
which is the same arithmetic in ATen operators. ViT-L has no SwiGLU and is unaffected.

So `import depth_export_common` must come before any `moge` import.

Two more substitutions are part of the model these scripts build, `DepthExport`
(moge/export/depth_pipeline.py): the sparse refiner runs on plain PyTorch operators
instead of FlexGEMM's Triton kernels, and the shift recovery is solved in tensor
arithmetic instead of scipy. The eager model these scripts build is therefore the
export-safe one, and "package vs eager" measures the compile and nothing else.
scripts/aot_compile_depth.py quotes how far that eager model is from what
`MoGeModel.infer` computes, and scripts/check_depth_export.py measures it.
"""

import os

# scripts/check_depth_export.py sets MOGE_EXPORT_KEEP_XFORMERS in the child process that
# computes the MoGeModel.infer reference, so that it runs the model as the ordinary
# pipeline does. Nothing else should.
if os.environ.get("MOGE_EXPORT_KEEP_XFORMERS") is None:
    os.environ["XFORMERS_DISABLED"] = "1"

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from moge.export.depth_pipeline import DepthExport, num_tokens_for_level  # noqa: E402
from moge.export.precision import MODES, describe_precision, is_half, set_precision  # noqa: E402
from moge.model.v3 import MoGeModel  # noqa: E402

DEFAULT_CHECKPOINT = REPO_ROOT / "pretrained" / "moge-3-vitg.pt"
DEFAULT_DATA_ROOT = REPO_ROOT / "custom" / "realm_2_100m_w_tandem"
DEFAULT_REFINE_STEPS = 3      # MoGeModel.infer's default
DEFAULT_RESOLUTION_LEVEL = 9  # MoGeModel.infer's default
PACKAGE_NAME = "moge_depth.pt2"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# Recorded in build_info.json; see DepthExport.
INPUT_LAYOUT = "contiguous NCHW"


# --------------------------------------------------------------------------- arguments


def parse_resolution(text: str) -> tuple[int, int]:
    """'WIDTHxHEIGHT' -> (width, height)."""
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, e.g. 640x480, got {text!r}") from None
    if width < 1 or height < 1:
        raise argparse.ArgumentTypeError(f"resolution must be positive, got {text!r}")
    return width, height


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """Checkpoint selection and the two knobs that are baked into the graph."""
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="MoGe-3 checkpoint (default: pretrained/moge-3-vitg.pt, as "
                             "scripts/depth_inference.py)")
    parser.add_argument("--refine-steps", type=int, default=DEFAULT_REFINE_STEPS,
                        help="sparse refinement iterations baked into the graph "
                             f"(default: {DEFAULT_REFINE_STEPS}, MoGeModel.infer's default; 0 "
                             "leaves the refiner out)")
    parser.add_argument("--resolution-level", type=int, choices=range(10), default=DEFAULT_RESOLUTION_LEVEL,
                        help="MoGe's internal resolution, 0..9: the number of ViT tokens "
                             "goes from 1200 to 3600, and the refiner works on a point map "
                             f"of 256 times that many pixels (default: {DEFAULT_RESOLUTION_LEVEL}). "
                             "Independent of the image size; decides most of the run time.")
    parser.add_argument("--num-tokens", type=int, default=None,
                        help="set the number of ViT tokens directly instead of through "
                             "--resolution-level")


def add_frame_args(parser: argparse.ArgumentParser) -> None:
    """Image selection. Two sources, in order of precedence: a snapshot written by
    export_dataset.py, or an image folder with a camera intrinsics file."""
    parser.add_argument("--dataset-pt2", type=Path, default=None,
                        help="snapshot written by export_dataset.py; if set it takes "
                             "precedence over every other option in this group")
    parser.add_argument("--input", type=Path, default=DEFAULT_DATA_ROOT / "imgs",
                        help="image folder, as for scripts/depth_inference.py (default: "
                             "custom/realm_2_100m_w_tandem/imgs)")
    parser.add_argument("--intrinsics", type=Path, default=None,
                        help="text file holding `fx fy cx cy width height`, as for "
                             "scripts/depth_inference.py (default: intrinsics.txt beside "
                             "the image folder)")
    parser.add_argument("--fov-x", type=float, default=None,
                        help="horizontal field of view in degrees, instead of --intrinsics")
    parser.add_argument("--offset", type=int, default=0, help="index of the first image")
    parser.add_argument("--count", type=int, default=None,
                        help="number of images (default: every image from --offset on)")
    parser.add_argument("--resolution", type=parse_resolution, default=None,
                        help="resize every image to WIDTHxHEIGHT first (default: as "
                             "stored). H and W are baked into the graph, so this is what "
                             "decides the image size a package accepts.")
    parser.add_argument("--device", default="cuda")


def add_precision_arg(parser: argparse.ArgumentParser) -> None:
    """`--precision fp32|tf32|default|fp16`, the arithmetic mode of *this process*.

    The three float32 modes are not a property of a package: the same package runs
    under whichever of them the loading process is in (see moge/export/precision.py).
    fp32 is the default because it is the mode in which a build can be validated.

    fp16 is compiled into a package that is exported under it (check_precision()).
    """
    parser.add_argument("--precision", choices=MODES, default="fp32",
                        help="fp32 (default): full fp32. tf32: allow TF32 everywhere. "
                             "default: leave torch's flags alone (TF32 convolutions, "
                             "fp32 matmul). fp16: float16 autocast of the network, as "
                             "MoGeModel.infer(use_fp16=True); compiled into the package.")


def parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse the command line and validate what argparse cannot."""
    args = parser.parse_args()
    if getattr(args, "refine_steps", 0) < 0:
        raise SystemExit(f"--refine-steps must not be negative, got {args.refine_steps}")
    if getattr(args, "num_tokens", None) is not None and args.num_tokens < 1:
        raise SystemExit(f"--num-tokens must be positive, got {args.num_tokens}")
    if getattr(args, "count", None) is not None and args.count < 1:
        raise SystemExit(f"--count must be at least 1, got {args.count}")
    if getattr(args, "offset", 0) < 0:
        raise SystemExit(f"--offset must not be negative, got {args.offset}")
    return args


def apply_precision(args) -> str:
    """Apply --precision to this process and report. Returns the mode."""
    set_precision(args.precision)
    print(f"precision: {args.precision} ({describe_precision()})")
    return args.precision


def clean_dir(path: Path) -> None:
    """Empty a build or output directory, refusing anything outside the repository's
    outputs/ unless it already looks like one of ours."""
    path = Path(path).resolve()
    if not path.exists():
        return
    ours = (REPO_ROOT / "outputs").resolve()
    looks_like_build = (path / "build_info.json").is_file() or any(path.glob("depth_*.npy"))
    if ours not in path.parents and not looks_like_build and any(path.iterdir()):
        raise SystemExit(f"refusing to --clean {path}: it is outside {ours} and does not "
                         f"look like a directory these scripts wrote")
    shutil.rmtree(path)
    print(f"cleaned {path}")


def _repo_relative(path: Path) -> str:
    """A path as it should be recorded: relative to the repository when inside it, so the
    record reads the same from the host and from the devcontainer."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ------------------------------------------------------------------------------- model


def load_core(args) -> MoGeModel:
    """The trained MoGe-3 model, as `MoGeModel.from_pretrained` loads it."""
    if not Path(args.checkpoint).is_file():
        raise SystemExit(f"no such checkpoint: {args.checkpoint}")
    core = MoGeModel.from_pretrained(args.checkpoint)
    return core.to(args.device).eval()


def resolve_num_tokens(core: MoGeModel, args) -> int:
    if getattr(args, "num_tokens", None) is not None:
        return int(args.num_tokens)
    return num_tokens_for_level(core, args.resolution_level)


def model_info(args, core: MoGeModel | None = None, num_tokens: int | None = None) -> dict:
    """What identifies the model a result came from. Plain str/int only: this goes into
    snapshots, which have to stay readable from C++ (see SNAPSHOT_SAFE_GLOBALS).

    `num_tokens` is the value that matters; it needs the checkpoint's token range, so
    pass `core` (or the resolved number) to have it filled in.
    """
    if num_tokens is None and core is not None:
        num_tokens = resolve_num_tokens(core, args)
    if num_tokens is None and getattr(args, "num_tokens", None) is not None:
        num_tokens = int(args.num_tokens)
    return {
        "checkpoint": _repo_relative(args.checkpoint),
        "refine_steps": int(args.refine_steps),
        "num_tokens": num_tokens,
    }


def build_model(args, core: MoGeModel | None = None) -> DepthExport:
    """Load the trained weights and wrap them in the export signature."""
    half = is_half(getattr(args, "precision", None))
    if half and not str(args.device).startswith("cuda"):
        raise SystemExit("--precision fp16 needs a CUDA device")
    if core is None:
        core = load_core(args)
    num_tokens = resolve_num_tokens(core, args)
    if args.refine_steps > 0 and not hasattr(core, "refiner"):
        raise SystemExit(f"{args.checkpoint} has no refiner; pass --refine-steps 0")
    print(f"  {_repo_relative(args.checkpoint)}, {num_tokens} ViT tokens, "
          f"{args.refine_steps} refinement steps" + (", float16 autocast" if half else ""))
    return DepthExport(core, num_tokens, args.refine_steps, half=half).to(args.device).eval()


def release_gpu_memory(model: torch.nn.Module | None = None) -> None:
    """Take an eager model off the GPU before a package is loaded.

    A compiled package holds its own copy of the weights on the GPU (the runtime
    allocates them with cudaMalloc, outside torch's allocator), so an eager model and a
    package of it need the weights twice while both are alive: 2 x 4.6 GiB for ViT-G,
    which a 12 GiB card does not have. The scripts therefore never keep the two at once.

    The model is moved to the CPU, not just dropped: after a compile, Inductor keeps a
    graph module alive that shares the model's parameters, so deleting every reference
    the caller has frees nothing (torch 2.15). `Module.to` swaps the parameters' storage
    in place, whoever else holds them. The caller should not use the model afterwards.
    """
    if model is not None:
        model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def process_gpu_memory_mib() -> int | None:
    """GPU memory nvidia-smi attributes to this process, in MiB; None if it cannot say
    (no nvidia-smi, or a container whose process ids are not the host's).

    This is the figure that decides whether a package fits a card. torch's own counters
    miss two parts of it: the package's weights (see release_gpu_memory()) and the CUDA
    context with the cuDNN and cuBLAS handles.
    """
    try:
        listing = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in listing.splitlines():
        pid, _, used = line.partition(",")
        if pid.strip() == str(os.getpid()) and used.strip().isdigit():
            return int(used)
    return None


def as_outputs(result) -> tuple[torch.Tensor, torch.Tensor]:
    """(depth, mask) out of whatever a model, exported module or package returns."""
    if isinstance(result, torch.Tensor) or len(result) != 2:
        raise TypeError("expected two outputs (depth, mask)")
    depth, mask = result
    return depth, mask


# ------------------------------------------------------------------------------ frames


def load_intrinsics_fov_x(path: Path) -> float:
    """Horizontal field of view in degrees from a `fx fy cx cy width height` file.

    Only fx and the width enter: MoGe takes the principal point at the image centre.
    The value is unaffected by resizing the image, uniformly or not, as long as it is
    not cropped.
    """
    values = np.loadtxt(path, comments="#", dtype=np.float64).reshape(-1)
    if values.size != 6:
        raise SystemExit(f"expected `fx fy cx cy width height` in {path}")
    focal_x, _, _, _, image_width, _ = values
    if focal_x <= 0 or image_width <= 0:
        raise SystemExit(f"fx and width must be positive in {path}")
    return math.degrees(2.0 * math.atan(image_width / (2.0 * focal_x)))


def resolve_fov_x(args) -> float:
    if args.fov_x is not None:
        if not 0 < args.fov_x < 180:
            raise SystemExit(f"--fov-x must be in (0, 180) degrees, got {args.fov_x}")
        return float(args.fov_x)
    path = args.intrinsics or args.input.parent / "intrinsics.txt"
    if not Path(path).is_file():
        raise SystemExit(f"no camera intrinsics: {path} does not exist; pass --intrinsics or --fov-x")
    return load_intrinsics_fov_x(path)


def load_image(path: Path, resolution: tuple[int, int] | None) -> torch.Tensor:
    """One image as a contiguous [1, 3, H, W] float32 RGB tensor in 0..1."""
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise SystemExit(f"could not read image: {path}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if resolution is not None and tuple(resolution) != (image.shape[1], image.shape[0]):
        shrinking = resolution[0] <= image.shape[1] and resolution[1] <= image.shape[0]
        image = cv2.resize(image, tuple(resolution),
                           interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    tensor = torch.from_numpy(image).permute(2, 0, 1).float().div(255.0)
    return tensor.unsqueeze(0).contiguous()


def iter_frames(args, device=None):
    """Yield (name, (image, fov_x)) for every selected image, lazily.

    The tensors are exactly what the model is called with: image [1, 3, H, W] float32
    RGB in 0..1, contiguous; fov_x [1] float32, degrees. `name` is the file stem.
    """
    device = device or args.device
    if args.dataset_pt2 is not None:
        print(f"  using dataset snapshot {args.dataset_pt2}; ignoring the other image options")
        for row in load_snapshot(args.dataset_pt2)["frames"]:
            yield row["name"], (row["image"].to(device).contiguous(), row["fov_x"].to(device))
        return

    if not args.input.is_dir():
        raise SystemExit(f"no such image folder: {args.input}")
    paths = sorted(p for p in args.input.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.offset >= len(paths):
        raise SystemExit(f"--offset {args.offset} is past the {len(paths)} images of {args.input}")
    stop = len(paths) if args.count is None else min(args.offset + args.count, len(paths))
    fov_x = torch.tensor([resolve_fov_x(args)], dtype=torch.float32)
    for path in paths[args.offset:stop]:
        yield path.stem, (load_image(path, args.resolution).to(device), fov_x.to(device))


def first_inputs(args):
    """The first selected image, used as the tracing example."""
    try:
        name, inputs = next(iter_frames(args))
    except StopIteration:
        raise SystemExit("the image selection is empty") from None
    print(f"  tracing example: image {name}, fov_x {inputs[1].item():.4f} deg")
    print("  input shapes: " + ", ".join(str(tuple(t.shape)) for t in inputs))
    return inputs


def build_model_and_inputs(args):
    """Build the model and return it with one example input tuple."""
    model = build_model(args)
    return model, first_inputs(args)


# -------------------------------------------------------------------------- comparison


def diff_sums(result, reference) -> dict[str, float]:
    """Difference between two (depth, mask) results, as running totals.

    Depth is compared in metres on the pixels both results call valid; elsewhere it is
    +inf by construction. The masks themselves are compared as a count of pixels on
    which they disagree: a pixel whose mask probability sits at 0.5 can fall either way
    under rounding, so a handful is not a defect.
    """
    depth, mask = as_outputs(result)
    depth_ref, mask_ref = as_outputs(reference)
    for name, got, want in (("depth", depth, depth_ref), ("mask", mask, mask_ref)):
        if got.shape != want.shape:
            raise ValueError(f"{name} shape {tuple(got.shape)} does not match the "
                             f"reference's {tuple(want.shape)}")
    mask, mask_ref = mask.bool(), mask_ref.bool()
    both = mask & mask_ref
    if not torch.isfinite(depth[mask]).all():
        raise ValueError("depth is not finite inside its own mask")
    if not torch.isfinite(depth_ref[mask_ref]).all():
        raise ValueError("reference depth is not finite inside its own mask")

    got, want = depth[both].double(), depth_ref[both].double()
    error = (got - want).abs()
    relative = error / want.abs().clamp(min=1e-6)
    empty = error.numel() == 0
    return {
        "pixels": float(mask.numel()),
        "valid": float(error.numel()),
        "abs_error": error.sum().item(),
        "sq_error": error.square().sum().item(),
        "rel_error": relative.sum().item(),
        "max_abs": 0.0 if empty else error.max().item(),
        "max_rel": 0.0 if empty else relative.max().item(),
        "mask_diff": float((mask != mask_ref).sum().item()),
        "bitexact": float(torch.equal(depth, depth_ref) and torch.equal(mask, mask_ref)),
    }


def merge_sums(total: dict[str, float] | None, sums: dict[str, float]) -> dict[str, float]:
    """Fold one image's diff_sums() into a running total (None to start one)."""
    if total is None:
        return dict(sums)
    merged = {key: total[key] + sums[key]
              for key in ("pixels", "valid", "abs_error", "sq_error", "rel_error", "mask_diff")}
    merged["max_abs"] = max(total["max_abs"], sums["max_abs"])
    merged["max_rel"] = max(total["max_rel"], sums["max_rel"])
    merged["bitexact"] = min(total["bitexact"], sums["bitexact"])
    return merged


def mean_rel(sums: dict[str, float]) -> float:
    return sums["rel_error"] / max(sums["valid"], 1.0)


def format_diff(sums: dict[str, float]) -> str:
    valid = max(sums["valid"], 1.0)
    return (
        f"depth mean|d|={sums['abs_error'] / valid:.3e} m max|d|={sums['max_abs']:.3e} m "
        f"rmse={(sums['sq_error'] / valid) ** 0.5:.3e} m meanrel={mean_rel(sums):.3e} "
        f"maxrel={sums['max_rel']:.3e} | mask differs on {int(sums['mask_diff'])} of "
        f"{int(sums['pixels'])} px | bitexact={bool(sums['bitexact'])}"
    )


# ---------------------------------------------------------------------------- manifest


def compute_dtype(precision: str | None) -> str:
    """What a package exported under `precision` computes its network in (build_info.json)."""
    return "float16" if is_half(precision) else "float32"


def check_precision(manifest: dict, precision: str) -> None:
    """Report when --precision and the package's compiled-in dtype do not go together:
    float16 is part of a build, not a run-time switch (moge/export/precision.py)."""
    built = manifest.get("compute_dtype", "float32") if manifest else "float32"
    wanted = compute_dtype(precision)
    if built != wanted:
        print(f"  *** MISMATCH: the package computes in {built} (compiled in), but "
              f"--precision {precision} asks for {wanted}. ***")


def manifest_path(package_path: Path) -> Path:
    return Path(package_path).parent / "build_info.json"


def default_build_dir(args, precision: str, width: int, height: int) -> Path:
    """outputs/aoti/<checkpoint stem>/<precision>_<width>x<height>_r<refine steps>/"""
    return (REPO_ROOT / "outputs" / "aoti" / Path(args.checkpoint).stem
            / f"{precision}_{width}x{height}_r{args.refine_steps}")


def write_manifest(build_dir: Path, package_name: str, args, num_tokens: int,
                   token_grid: tuple[int, int], inputs, check: dict) -> None:
    """Record how a build was compiled, next to the .pt2 package.

    None of this can be read back out of the package, and every item decides what a
    package computes, how fast, or whether it runs at all. The float32 arithmetic mode
    is deliberately not among them: it belongs to the process that runs the package
    (moge/export/precision.py). `compute_dtype` is: float16 is compiled in when the
    package was exported under --precision fp16. `check` is the build's own comparison
    against eager, kept for the record.
    """
    rows, cols = token_grid
    (build_dir / "build_info.json").write_text(json.dumps({
        "package": package_name,
        "torch": torch.__version__,
        "device": str(inputs[0].device),
        "inputs": ["image", "fov_x"],
        "input_shape": list(inputs[0].shape),
        "input_layout": INPUT_LAYOUT,
        "input_range": "RGB, 0..1",
        "fov_x": "degrees, shape [batch]",
        "outputs": ["depth", "mask"],
        "compute_dtype": compute_dtype(getattr(args, "precision", None)),
        "model": model_info(args, num_tokens=num_tokens),
        "token_grid_hw": [rows, cols],
        "refiner_point_map_hw": [rows * 16, cols * 16],
        "check": check,
        "created": datetime.now().isoformat(timespec="seconds"),
    }, indent=2) + "\n")


def check_manifest(package_path: Path) -> dict:
    """Report what the package was built for and warn if the runtime's torch differs;
    return the manifest (empty when there is none).

    An AOTInductor build is locked to the torch that produced it, both its C++ ABI and
    its runtime API, so a package compiled under a different version either fails to
    load or is subtly wrong. Worth catching before inference rather than after.
    """
    path = manifest_path(package_path)
    if not path.is_file():
        print("  no build_info.json beside the package; cannot verify the torch "
              "version, the image size or the model it was built for")
        return {}
    info = json.loads(path.read_text())
    if info.get("package") not in (None, Path(package_path).name):
        print(f"  note: build_info.json describes {info['package']}, not "
              f"{Path(package_path).name}; its contents may not apply")
    model = info.get("model", {})
    shape = info.get("input_shape") or [None] * 4
    print(f"  build_info.json: {model.get('checkpoint')}, {model.get('refine_steps')} "
          f"refinement steps, {model.get('num_tokens')} tokens, images {shape[3]}x{shape[2]}, "
          f"{info.get('compute_dtype', 'float32')}")

    built_torch = info.get("torch")
    if built_torch and built_torch != torch.__version__:
        print(f"  *** MISMATCH: package was compiled with torch {built_torch}, "
              f"running torch {torch.__version__}. An AOTInductor build is not "
              f"portable across torch versions -- recompile it with "
              f"aot_compile_depth.py. ***")
    return info


def check_model_matches(what: str, theirs: dict | None, ours: dict | None) -> None:
    """Warn when two records of "which model" disagree (see model_info()).

    A package compared against a reference from another checkpoint, another number of
    refinement steps or another token count is a comparison between two models, and
    that reads as a broken build.
    """
    if not theirs or not ours:
        return
    differing = [key for key in ("checkpoint", "refine_steps", "num_tokens")
                 if theirs.get(key) is not None and ours.get(key) is not None
                 and theirs.get(key) != ours.get(key)]
    if differing:
        detail = ", ".join(f"{key}: {theirs.get(key)} vs {ours.get(key)}" for key in differing)
        print(f"  *** MISMATCH: {what} ({detail}). A difference between the two is then "
              f"a different model, not a compile error. ***")


def check_input_shape(manifest: dict, inputs, name: str) -> None:
    """Stop on an image size or memory layout the package was not compiled for. H and W
    are static in the graph and the runtime's own complaint about them is not readable;
    a wrong layout draws no complaint at all, only wrong depth (see DepthExport)."""
    if not all(t.is_contiguous() for t in inputs):
        raise SystemExit(f"image {name} is not contiguous; the package would misread it")
    built = manifest.get("input_shape")
    if built and list(inputs[0].shape) != list(built):
        raise SystemExit(
            f"image {name} is {tuple(inputs[0].shape)} but the package was compiled for "
            f"{tuple(built)}; the image size is baked in. Pass --resolution "
            f"{built[3]}x{built[2]}, or recompile with aot_compile_depth.py."
        )


# ---------------------------------------------------------------------------- snapshot


def export_dataset(args, model: DepthExport, output_path: str | Path, precision: str) -> Path:
    """Serialize every selected image's input tensors, and the depth and mask the eager
    Python model produces for them, to a .pt2 snapshot.

    Embedding the tensors makes the snapshot self-contained: nothing is re-read from
    --input afterwards, and a C++ input pipeline can be checked against the exact
    tensors the model was fed.

    `depth_eager` / `mask_eager` are the reference a compiled package is scored
    against: the eager export-safe model's own output. They depend on the arithmetic
    mode the model ran under, so that is recorded alongside and checked by
    check_eager_meta() before any comparison.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    shape = None
    for name, (image, fov_x) in iter_frames(args):
        if shape is None:
            shape = image.shape
        if image.shape != shape:
            raise SystemExit(f"image {name} is {tuple(image.shape)}, earlier images are "
                             f"{tuple(shape)}; a snapshot holds one image size (pass --resolution)")
        with torch.no_grad():
            depth, mask = model(image, fov_x)
        frames.append({
            "name": name,
            "image": image.cpu(),
            "fov_x": fov_x.cpu(),
            "depth_eager": depth.cpu(),
            "mask_eager": mask.cpu(),
        })
        valid = depth[mask]
        print(f"  {name}: embedding eager depth {tuple(depth.shape)} "
              f"range=[{valid.min():.3f}, {valid.max():.3f}] m, "
              f"{mask.float().mean() * 100:.1f}% valid")
    if not frames:
        raise SystemExit("the image selection is empty")
    torch.save({
        "frames": frames,
        "model": model_info(args, num_tokens=model.num_tokens),
        "eager": {
            "precision": precision,
            # str(): torch.__version__ is a TorchVersion, see SNAPSHOT_SAFE_GLOBALS.
            "torch": str(torch.__version__),
            "created": datetime.now().isoformat(timespec="seconds"),
        },
    }, str(path))
    return path


SNAPSHOT_SAFE_GLOBALS: tuple[type, ...] = ()
"""Types a snapshot payload may hold beyond tensors and plain containers.

Deliberately empty, and it should stay that way.

A snapshot is meant to remain readable by libtorch's IValue unpickler
(`torch::pickle_load`), so that a C++ input pipeline can use it as the reference for
building correct input tensors. That unpickler resolves only a fixed set of pickle
GLOBALs -- `torch._utils._rebuild_tensor_v2`, the storage types,
`collections.OrderedDict`. Anything else makes the *whole* file unreadable from C++, not
just the offending key, because the payload deserializes into one IValue.

`torch.__version__` is exactly that trap: it is a `TorchVersion`, not a `str`, and
storing it directly emits a GLOBAL that libtorch cannot construct. Hence the `str()` at
the write site in export_dataset(), and the plain types in model_info().
"""


def load_snapshot(path: str | Path) -> dict:
    """Read a .pt2 snapshot written by export_dataset().

    The single entry point for reading these files. torch's `weights_only=True` default
    is left in place: against an empty allowlist it fails on precisely the types
    libtorch cannot read, so every Python-side load doubles as a check that a C++ reader
    could still open the file.
    """
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"no such dataset snapshot: {path}")
    if SNAPSHOT_SAFE_GLOBALS:
        with torch.serialization.safe_globals(list(SNAPSHOT_SAFE_GLOBALS)):
            payload = torch.load(str(path), map_location="cpu")
    else:
        payload = torch.load(str(path), map_location="cpu")
    if not isinstance(payload, dict) or "frames" not in payload:
        raise SystemExit(f"{path} is not a snapshot written by export_dataset.py")
    return payload


def check_eager_meta(payload: dict, precision: str) -> None:
    """Warn when the snapshot's eager reference was produced under another arithmetic
    mode than this process runs in.

    Nothing in the stored tensor says which mode produced it, and a mismatch reads as a
    slightly broken compile when it is only a rounding-mode difference.
    """
    meta = payload.get("eager", {})
    if meta.get("precision") == precision:
        print(f"  snapshot eager reference: precision {precision} -- matches")
    else:
        print(f"  *** MISMATCH: snapshot's eager reference was produced under precision "
              f"{meta.get('precision')} but this process runs under {precision}. The "
              f"diff will be precision noise, not a compile error. ***")
    made_with = meta.get("torch")
    if made_with and made_with != torch.__version__:
        print(f"  note: eager reference came from torch {made_with}, "
              f"running torch {torch.__version__}")
