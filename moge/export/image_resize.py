"""Export-safe antialiased bilinear resize.

`DINOv2Encoder.forward` brings the image to the token grid with
`F.interpolate(..., mode="bilinear", antialias=True)`. That is recorded as
`aten._upsample_bilinear2d_aa`, which has no c-shim (torch 2.15), so AOTInductor can
only reach it through the proxy executor. `antialias_bilinear_resize` is the same
filter written as an explicit weighted sum over a few input rows and columns per
output pixel: gathers, multiplies and adds, which Inductor compiles and fuses.

The tap positions and weights depend only on the two sizes, which are static in the
exported graph. They are computed here in numpy, not torch, on purpose: inside a traced
forward every torch call is recorded, including one on a constant, and the point is to
keep the antialias operator out of the graph. The numpy arithmetic follows
`_compute_indices_weights_aa` in ATen (triangle filter, support widened by the scale
when shrinking), in float32 as ATen does it.

How close that is, measured on torch 2.15.0+cu134 for 640x480 -> 966x728: 1.2e-07 from
`F.interpolate` on the CPU, i.e. rounding, and 3.2e-05 from `F.interpolate` on CUDA --
which is exactly how far torch's own CPU and CUDA kernels are from each other, because
they round the tap weights differently. (Image values are 0..1, so that is 1/120 of an
8-bit step.) `max_abs_difference()` reports the figure for a given image;
scripts/aot_compile_depth.py runs it on every build.

Deliberately not a pair of matmuls with dense resize matrices: those would be cuBLAS
calls and pick up TF32 rounding (1e-3 relative) in the tf32 and fp16 modes, which
`F.interpolate` does not have.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def _taps(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Input positions [out, K] and weights [out, K] of the 1-D antialiased linear filter."""
    f32 = np.float32
    scale = f32(in_size) / f32(out_size)
    support = scale if scale >= 1.0 else f32(1.0)
    inverse_scale = f32(1.0) / scale if scale >= 1.0 else f32(1.0)
    rows = []
    for out_index in range(out_size):
        center = scale * f32(out_index + 0.5)
        start = max(int(center - support + f32(0.5)), 0)
        count = min(int(center + support + f32(0.5)), in_size) - start
        position = (np.arange(count, dtype=np.float32) + f32(start) - center + f32(0.5)) * inverse_scale
        weight = np.clip(f32(1.0) - np.abs(position), 0.0, None).astype(np.float32)
        rows.append((start, weight / weight.sum(dtype=np.float32)))
    taps = max(len(weight) for _, weight in rows)
    index = np.zeros((out_size, taps), dtype=np.int64)
    weights = np.zeros((out_size, taps), dtype=np.float32)
    for out_index, (start, weight) in enumerate(rows):
        # Pad short rows with weight 0 on an in-range position.
        index[out_index] = np.minimum(start + np.arange(taps), in_size - 1)
        weights[out_index, :len(weight)] = weight
    return index, weights


def _resize_dim(x: Tensor, out_size: int, dim: int) -> Tensor:
    in_size = x.shape[dim]
    index, weights = _taps(in_size, out_size)
    taps = index.shape[1]
    index_t = torch.from_numpy(index.reshape(-1)).to(x.device)
    weights_t = torch.from_numpy(weights).to(device=x.device, dtype=x.dtype)
    gathered = x.index_select(dim, index_t).unflatten(dim, (out_size, taps))    # ..., out, K, ...
    shape = [1] * gathered.ndim
    shape[dim], shape[dim + 1] = out_size, taps
    return (gathered * weights_t.view(shape)).sum(dim=dim + 1)


def antialias_bilinear_resize(image: Tensor, height: int, width: int) -> Tensor:
    """`F.interpolate(image, (height, width), mode="bilinear", align_corners=False,
    antialias=True)` for a [B, C, H, W] tensor, without the antialias operator."""
    if image.ndim != 4:
        raise ValueError(f"expected [B, C, H, W], got {tuple(image.shape)}")
    # Columns first, then rows: the order ATen applies the two separable passes in.
    return _resize_dim(_resize_dim(image, width, dim=3), height, dim=2)


def max_abs_difference(image: Tensor, height: int, width: int) -> float:
    """Largest difference from `F.interpolate(..., antialias=True)` on `image`."""
    reference = F.interpolate(image, (height, width), mode="bilinear", align_corners=False, antialias=True)
    return (antialias_bilinear_resize(image, height, width) - reference).abs().max().item()
