import argparse
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from moge.model.v3 import MoGeModel


DEFAULT_INPUT_DIR = Path("/workspaces/custom/realm_1_100m_w_tandem/imgs")
DEFAULT_INTRINSICS = Path("/workspaces/custom/realm_1_100m_w_tandem/intrinsics.txt")
DEFAULT_CHECKPOINT = Path("/workspaces/pretrained/moge-3-vitg.pt")
PATCH_SIZE = 14


def load_intrinsics(intrinsics_path: Path) -> tuple[float, float, float, float, float, float]:
  values = np.loadtxt(intrinsics_path, comments="#", dtype=np.float64).reshape(-1)
  if values.size != 6:
    raise ValueError(f"Expected fx fy cx cy width height in {intrinsics_path}")

  focal_x, focal_y, center_x, center_y, image_width, image_height = values
  if focal_x <= 0 or focal_y <= 0 or image_width <= 0 or image_height <= 0:
    raise ValueError(f"Focal lengths and image dimensions must be positive in {intrinsics_path}")
  return tuple(float(value) for value in values)


def scale_intrinsics(
  intrinsics: tuple[float, float, float, float, float, float],
  resized_width: int,
  resized_height: int,
) -> tuple[float, float, float, float, float, float]:
  focal_x, focal_y, center_x, center_y, image_width, image_height = intrinsics
  scale_x = resized_width / image_width
  scale_y = resized_height / image_height
  print(
    f"Rescaling instrinsics with scale_x={scale_x:.6f}, scale_y={scale_y:.6f}. "
    f"Old image size: {image_width}x{image_height}, New image size: {resized_width}x{resized_height}"
  )
  return (
    focal_x * scale_x,
    focal_y * scale_y,
    center_x * scale_x,
    center_y * scale_y,
    float(resized_width),
    float(resized_height),
  )


def calculate_fov(
  intrinsics: tuple[float, float, float, float, float, float],
) -> tuple[float, float]:
  focal_x, focal_y, _, _, image_width, image_height = intrinsics
  fov_x = math.degrees(2.0 * math.atan(image_width / (2.0 * focal_x)))
  fov_y = math.degrees(2.0 * math.atan(image_height / (2.0 * focal_y)))
  return fov_x, fov_y


def resize_for_model(image: np.ndarray, max_size: int) -> np.ndarray:
  """Preserve aspect ratio while making both dimensions patch-compatible."""
  height, width = image.shape[:2]
  scale = min(1.0, max_size / max(height, width))
  resized_height = max(PATCH_SIZE, math.floor(height * scale / PATCH_SIZE) * PATCH_SIZE)
  resized_width = max(PATCH_SIZE, math.floor(width * scale / PATCH_SIZE) * PATCH_SIZE)

  if (resized_height, resized_width) == (height, width):
    return image

  interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
  return cv2.resize(image, (resized_width, resized_height), interpolation=interpolation)


def load_image(image_path: Path, max_size: int, device: torch.device) -> tuple[np.ndarray, torch.Tensor]:
  image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
  if image_bgr is None:
    raise ValueError(f"Could not read image: {image_path}")

  image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
  image = resize_for_model(image, max_size)
  image_tensor = torch.from_numpy(image).to(device=device, dtype=torch.float32)
  image_tensor = image_tensor.permute(2, 0, 1).contiguous() / 255.0
  return image, image_tensor


def show_depth(image: np.ndarray, depth: np.ndarray, mask: np.ndarray, title: str) -> None:
  valid = mask & np.isfinite(depth)
  if valid.any():
    minimum, maximum = np.percentile(depth[valid], (2, 98))
  else:
    minimum, maximum = float(np.nanmin(depth)), float(np.nanmax(depth))

  figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
  axes[0].imshow(image)
  axes[0].set_title(title)
  axes[0].axis("off")

  depth_image = axes[1].imshow(depth, cmap="turbo", vmin=minimum, vmax=maximum)
  axes[1].set_title("Metric depth")
  axes[1].axis("off")
  figure.colorbar(depth_image, ax=axes[1], label="Depth")
  plt.show()
  plt.close(figure)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Display MoGe-3 depth maps for a folder of images.")
  parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR, help="Image folder")
  parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="MoGe-3 checkpoint")
  parser.add_argument("--intrinsics", type=Path, default=DEFAULT_INTRINSICS, help="Camera intrinsics file")
  parser.add_argument("--max-size", type=int, default=1024, help="Maximum resized image dimension")
  parser.add_argument("--resolution-level", type=int, choices=range(10), default=9)
  parser.add_argument(
    "--refine-steps",
    type=int,
    default=0,
    help="Sparse refinement steps (requires a compatible FlexGEMM/Triton installation)",
  )
  parser.add_argument("--device", default="cuda", help="PyTorch device, for example cuda or cuda:0")
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  if args.max_size < PATCH_SIZE:
    raise ValueError(f"--max-size must be at least {PATCH_SIZE}")
  if args.refine_steps < 0:
    raise ValueError("--refine-steps must be non-negative")
  if not args.input.is_dir():
    raise NotADirectoryError(args.input)
  if not args.checkpoint.is_file():
    raise FileNotFoundError(args.checkpoint)
  if not args.intrinsics.is_file():
    raise FileNotFoundError(args.intrinsics)

  image_paths = sorted(
    path
    for path in args.input.rglob("*")
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
  )
  if not image_paths:
    raise FileNotFoundError(f"No JPEG or PNG images found in {args.input}")

  device = torch.device(args.device)
  if device.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA was requested but is not available")

  intrinsics = load_intrinsics(args.intrinsics)
  model = MoGeModel.from_pretrained(args.checkpoint).to(device).eval()

  for image_path in image_paths:
    image, image_tensor = load_image(image_path, args.max_size, device)
    resized_intrinsics = scale_intrinsics(intrinsics, image.shape[1], image.shape[0])
    fov_x, fov_y = calculate_fov(resized_intrinsics)
    print(
      f"Inferring {image_path.name} at {image.shape[1]}x{image.shape[0]} "
      f"with FOV {fov_x:.6f} x {fov_y:.6f} degrees"
    )
    output = model.infer(
      image_tensor,
      fov_x=fov_x,
      resolution_level=args.resolution_level,
      refine_steps=args.refine_steps,
      use_fp16=device.type == "cuda",
    )
    depth = output["depth"].cpu().numpy()
    mask = output["mask"].cpu().numpy().astype(bool)
    show_depth(image, depth, mask, image_path.name)


if __name__ == "__main__":
  main()