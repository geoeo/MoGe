"""The depth part of `MoGeModel.infer` (v3) as one exportable module.

`DepthExport` is `infer(image, fov_x=..., refine_steps=N, resolution_level=L,
use_fp16=...)` reduced to what produces the depth map, written so that
`torch.export()` + AOTInductor can compile all of it:

    encoder -> neck -> points head, mask head, scale head
            -> N sparse refinement steps on log-depth
            -> resize to the image, shift recovery for the given field of view,
               metric scale, validity mask

Left out on purpose, because they are other workflows of the same model: the normal
head, the point map (`force_projection`), the per-step outputs, and estimating the
field of view when none is given.

Three parts of that path cannot be compiled as they are, and are substituted:

  * the refiner (FlexGEMM Triton kernels) by moge/export/sparse_unet_torch.py, the same
    function on plain PyTorch operators;
  * the shift recovery (scipy on the CPU) by moge/export/focal_shift.py, the same
    objective solved in tensor arithmetic;
  * the antialiased resize of the image to the token grid (no c-shim, so it would go
    through AOTInductor's proxy executor) by moge/export/image_resize.py, the same
    filter as an explicit weighted sum.

The module is therefore the export-safe model: "package vs eager" in the scripts
compares a compiled package against *this*, which measures the compile and nothing
else. How far this is from `MoGeModel.infer` itself is a separate number;
scripts/aot_compile_depth.py quotes both.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..model.v3 import MoGeModel
from ..utils.geometry_torch import normalized_view_plane_uv
from .focal_shift import solve_shift
from .image_resize import antialias_bilinear_resize, max_abs_difference
from .sparse_unet_torch import TorchSparseRefiner


def num_tokens_for_level(model: MoGeModel, resolution_level: int) -> int:
    """`MoGeModel.infer`'s mapping from resolution_level (0..9) to base ViT tokens."""
    min_tokens, max_tokens = model.num_tokens_range
    return int(min_tokens + (resolution_level / 9) * (max_tokens - min_tokens))


class DepthExport(nn.Module):
    """The deployment signature: tensors in positionally, depth and mask out.

        depth, mask = model(image, fov_x)

        image   [B, 3, H, W]  float32, RGB, 0..1 (not normalised), contiguous
        fov_x   [B]           float32, horizontal field of view in degrees
        -> depth [B, H, W]    float32, metres; +inf where `mask` is False
        -> mask  [B, H, W]    bool, the model's validity mask and depth > 0

    This is what `MoGeModel.infer(image, fov_x=fov_x)` returns as `depth` and `mask`.
    `fov_x` is `2 * atan(width / (2 * fx))` and does not change when the image is
    resized.

    Baked in as constants: the image size, the batch size, the number of ViT tokens
    (`num_tokens`, i.e. the resolution level), the number of refinement steps, and with
    `half` the float16 autocast of the network. Only the voxel counts inside the
    refiner are dynamic.

    "Contiguous" is part of the signature of a compiled package: the generated code
    reads its inputs with the strides of the tracing example and does not check them.
    The scripts hand out plain contiguous NCHW tensors for tracing and running alike.
    """

    def __init__(self, core: MoGeModel, num_tokens: int, refine_steps: int, half: bool = False):
        super().__init__()
        for name in ("points_head", "mask_head", "scale_head"):
            if not hasattr(core, name):
                raise ValueError(f"the checkpoint has no {name}; the depth pipeline needs it")
        if core.remap_output != "exp":
            raise ValueError(f"expected an 'exp' point remap (MoGe-3), got {core.remap_output!r}")
        if refine_steps < 0:
            raise ValueError(f"refine_steps must not be negative, got {refine_steps}")
        if refine_steps > 0 and not hasattr(core, "refiner"):
            raise ValueError("the checkpoint has no refiner but refine_steps > 0")
        self.core = core
        self.num_tokens = int(num_tokens)
        self.refine_steps = int(refine_steps)
        self.half = bool(half)
        self.refiner = (
            TorchSparseRefiner(core.refiner, core.refiner_depth_resolution)
            if refine_steps > 0 else None
        )

    def token_grid(self, height: int, width: int) -> tuple[int, int]:
        """(rows, cols) of the base ViT token grid for an image size, as in forward()."""
        aspect_ratio = width / height
        return round((self.num_tokens / aspect_ratio) ** 0.5), round((self.num_tokens * aspect_ratio) ** 0.5)

    def image_resize_error(self, image: Tensor) -> float:
        """How far the substituted image resize is from `F.interpolate(antialias=True)`
        on this image, as the largest absolute difference (image values are 0..1)."""
        rows, cols = self.token_grid(image.shape[-2], image.shape[-1])
        return max_abs_difference(image, rows * 14, cols * 14)

    def _encode(self, image: Tensor, rows: int, cols: int) -> tuple[Tensor, Tensor]:
        """`DINOv2Encoder.forward(..., return_class_token=True)` with the export-safe
        image resize; everything else is that method, line for line."""
        encoder = self.core.encoder
        image_14 = antialias_bilinear_resize(image, rows * 14, cols * 14)
        image_14 = (image_14 - encoder.image_mean) / encoder.image_std
        features = encoder.backbone.get_intermediate_layers(image_14, n=encoder.intermediate_layers,
                                                            return_class_token=True)
        x = torch.stack([
            proj(feat.permute(0, 2, 1).unflatten(2, (rows, cols)).contiguous())
            for proj, (feat, _) in zip(encoder.output_projections, features)
        ], dim=1).sum(dim=1)
        return x, features[-1][1]

    def _network(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """`MoGeModel.forward` without the normal head: affine points, mask, scale."""
        core = self.core
        batch_size, _, img_h, img_w = image.shape
        aspect_ratio = img_w / img_h
        base_h, base_w = self.token_grid(img_h, img_w)

        features, cls_token = self._encode(image, base_h, base_w)
        features = [features, None, None, None, None]
        for level in range(5):
            uv = normalized_view_plane_uv(width=base_w * 2 ** level, height=base_h * 2 ** level,
                                          aspect_ratio=aspect_ratio, dtype=image.dtype, device=image.device)
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
            features[level] = uv if features[level] is None else torch.concat([features[level], uv], dim=1)

        neck_features = core.neck(features)
        raw_coord = core.points_head(neck_features)[-1]
        mask = core.mask_head(neck_features)[-1]
        metric_scale = core.scale_head(cls_token)

        # B3HW -> BHW3 at (x/z, y/z, logz); refine logz in place of the head's value.
        coord = raw_coord.permute(0, 2, 3, 1).float()
        for _ in range(self.refine_steps):
            refined_logz = self.refiner(coord, features[0])
            coord = torch.cat([coord[..., :2], refined_logz.unsqueeze(-1)], dim=-1)

        coord = F.interpolate(coord.movedim(-1, -3), (img_h, img_w), mode="bilinear",
                              align_corners=False, antialias=False).movedim(-3, -1)
        points = core._remap_points(coord)
        mask = F.interpolate(mask, (img_h, img_w), mode="bilinear", align_corners=False,
                             antialias=False).squeeze(1).sigmoid()
        metric_scale = metric_scale.squeeze(1).exp()
        return points, mask, metric_scale

    def forward(self, image: Tensor, fov_x: Tensor) -> tuple[Tensor, Tensor]:
        img_h, img_w = image.shape[-2:]
        aspect_ratio = img_w / img_h

        if self.half:
            with torch.autocast("cuda", dtype=torch.float16):
                points, mask, metric_scale = self._network(image)
        else:  # no autocast region in a float32 graph
            points, mask, metric_scale = self._network(image)

        # Everything from here on is fp32, as in infer().
        points, mask, metric_scale = points.float(), mask.float(), metric_scale.float()
        mask_binary = mask > 0.5

        focal = aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5 / torch.tan(torch.deg2rad(fov_x.float() / 2))
        shift = solve_shift(points, mask_binary, focal)

        depth = (points[..., 2] + shift[:, None, None]) * metric_scale[:, None, None]
        mask_binary = mask_binary & (depth > 0)
        depth = torch.where(mask_binary, depth, torch.inf)
        return depth, mask_binary
