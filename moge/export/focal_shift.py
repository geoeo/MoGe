"""Export-safe recovery of the z-shift of an affine point map, for a known focal.

`moge.utils.geometry_torch.recover_focal_shift` moves the points to the CPU and calls
scipy's Levenberg-Marquardt (`least_squares(..., method='lm', ftol=1e-3)`). Neither
survives `torch.export()`. `solve_shift` minimises the same objective,

    sum_i | focal * xy_i / (z_i + shift) - uv_i |^2      over the valid pixels i

on the same 64x64 nearest-neighbour subsample, with a fixed number of damped
Gauss-Newton steps in float64: plain tensor arithmetic with static shapes.

It is the same problem, not the same number. scipy stops as soon as a step improves the
cost by less than 0.1% (`ftol=1e-3`), so it returns a point near the optimum; this runs
to convergence, and ends at an equal or lower cost. scripts/check_depth_export.py
reports the depth offset between the two for the images it is given, and
docs/aoti_export.md quotes what was measured.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from ..utils.geometry_torch import normalized_view_plane_uv

DOWNSAMPLE_SIZE = (64, 64)
# A scalar Gauss-Newton update converges quadratically near the optimum. With the field
# of view the image was taken at, the shift is at float32 resolution after 4 to 8
# steps (REALM sequences and the example images). A field of view far from the true
# one puts the optimum far from the start; the slowest such case tried (an example
# image at half its field of view, optimum at shift = 14) was still 2e-2 short after
# 12 steps and converged within 32. A step costs a few sums over 4096 samples.
ITERATIONS = 32
# Step lengths tried per iteration, longest first.
_STEP_SCALES = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.015625)


def _cost_and_step(xy: Tensor, z: Tensor, uv: Tensor, weight: Tensor, focal: Tensor,
                   shift: Tensor) -> tuple[Tensor, Tensor]:
    """Cost at `shift` and the Gauss-Newton step from it. All [B, N, ...]; shift [B]."""
    denom = z + shift[:, None]
    proj = xy / denom[..., None]
    residual = focal[:, None, None] * proj - uv                      # [B, N, 2]
    jacobian = -focal[:, None, None] * proj / denom[..., None]       # d residual / d shift
    w = weight[..., None]
    cost = (w * residual.square()).sum(dim=(1, 2))
    step = -(w * jacobian * residual).sum(dim=(1, 2)) / (w * jacobian.square()).sum(dim=(1, 2)).clamp_min(1e-30)
    return cost, step


def solve_shift(points: Tensor, mask: Tensor, focal: Tensor) -> Tensor:
    """The z-shift that best explains an affine point map under a known focal.

        points  [B, H, W, 3]  affine point map (x, y, z), float32
        mask    [B, H, W]     bool, the pixels to fit
        focal   [B]           relative to half the image diagonal, as in
                              `recover_focal_shift`
        -> shift [B] float32; 0 for an image with fewer than two valid samples
    """
    height, width = points.shape[1], points.shape[2]
    uv = normalized_view_plane_uv(width, height, dtype=points.dtype, device=points.device)   # [H, W, 2]

    # The subsample recover_focal_shift takes: nearest-neighbour, 64x64.
    points_lr = F.interpolate(points.permute(0, 3, 1, 2), DOWNSAMPLE_SIZE, mode="nearest").permute(0, 2, 3, 1)
    uv_lr = F.interpolate(uv.permute(2, 0, 1).unsqueeze(0), DOWNSAMPLE_SIZE, mode="nearest").squeeze(0).permute(1, 2, 0)
    mask_lr = F.interpolate(mask.to(torch.float32).unsqueeze(1), DOWNSAMPLE_SIZE, mode="nearest").squeeze(1) > 0

    batch = points.shape[0]
    xy = points_lr[..., :2].reshape(batch, -1, 2).double()
    z = points_lr[..., 2].reshape(batch, -1).double()
    uv_flat = uv_lr.reshape(1, -1, 2).double()
    weight = mask_lr.reshape(batch, -1).double()
    focal = focal.double()

    # Masked-out samples must not produce inf/nan that 0 * x would keep.
    xy = torch.where(weight[..., None] > 0, xy, 0.0)
    z = torch.where(weight > 0, z, 1.0)

    # The objective has a pole wherever z_i + shift = 0, and beyond the first one lie
    # other local minima in which some points have negative depth. The answer wanted
    # is the one on the near side, where every fitted point stays in front of the
    # camera -- which is also where scipy, starting from 0, ends up. So a step is only
    # taken if it keeps the smallest fitted z positive. (z itself is positive: it is
    # the exponential of the predicted log-depth, so shift = 0 is always feasible.)
    z_min = torch.where(weight > 0, z, torch.inf).amin(dim=1)

    shift = torch.zeros(batch, dtype=torch.float64, device=points.device)
    cost, step = _cost_and_step(xy, z, uv_flat, weight, focal, shift)
    for _ in range(ITERATIONS):
        # Damping without a data-dependent branch: of the full step and a few
        # shortened ones, keep the feasible candidate with the lowest cost, or stay put.
        best_shift, best_cost, best_step = shift, cost, step
        for scale in _STEP_SCALES:
            candidate = shift + scale * step
            candidate_cost, candidate_step = _cost_and_step(xy, z, uv_flat, weight, focal, candidate)
            better = (candidate_cost < best_cost) & (z_min + candidate > 0)     # False for nan
            best_shift = torch.where(better, candidate, best_shift)
            best_step = torch.where(better, candidate_step, best_step)
            best_cost = torch.where(better, candidate_cost, best_cost)
        shift, cost, step = best_shift, best_cost, best_step

    enough = weight.sum(dim=1) >= 2
    return torch.where(enough, shift, 0.0).to(points.dtype)
