"""The MoGe-3 sparse refiner in plain PyTorch operators, for `torch.export`.

`moge.model.modules.sparse_unet.Sparse3DUNet` runs on FlexGEMM, whose convolution,
pooling and neighbour search are Triton kernels launched from Python. Nothing of that
survives `torch.export()` + AOTInductor: the kernels are not ATen operators, and the
hash maps around them are sized with `.item()` calls. `TorchSparseRefiner` computes the
same function from the same trained parameters with operators AOTInductor compiles:
sort, searchsorted, gathers and addmm.

What makes that tractable is the shape of the problem. `MoGeModel._voxelize` emits
exactly one voxel per pixel, at `(batch, i, j, z_bin)` with `z_bin` the quantised
log-depth. So:

  * level 0 needs no search at all: its voxels are the pixels, in pixel order, and
    the 3x3x3 neighbour of a pixel in direction (di, dj, dz) exists iff the z_bin of
    pixel (i+di, j+dj) is exactly dz away.
  * a pooled level is kept as sorted int64 keys `z * cells + pixel` (`cells` being
    the number of pixels of that level), and looks its neighbours up with
    `searchsorted`.
  * the voxels form a surface, so nearly all neighbours of a voxel are in its own
    depth plane. The convolution computes those nine taps for every voxel and the
    other eighteen only where one exists.

The voxel count of every coarser level depends on the depth map, and so does the number
of voxels with an off-plane neighbour, so those tensors have data-dependent sizes. They
enter the exported graph as unbacked symbolic dimensions (from `nonzero`), which
AOTInductor supports; nothing here branches on them, and a count of zero is fine.

Conventions taken from FlexGEMM (b2fadb2) and checked numerically against it by
scripts/check_export_refiner.py:

  * SubmanifoldConv3d: weight `(Co, 3, 3, 3, Ci)`, kernel offsets enumerated as
    `itertools.product(range(-1, 2), repeat=3)` over (i, j, z), i.e. the flat kernel
    index is `(di+1)*9 + (dj+1)*3 + (dz+1)`, and
    `out[n] = bias + sum_v weight[:, v] @ in[neighbour(n, v)]`.
  * SparsePool3d(kernel=stride=2, mean): parent voxel is `coords // 2` in i, j and z;
    the mean is over the children that exist.
  * SparseUpsample3d(nearest) onto the skip coordinates: every child copies its parent.
  * under autocast the convolution computes in the autocast dtype and returns it.

FlexGEMM itself is not bit-reproducible from run to run (its hash maps are built with
atomics), so "the same function" means agreement to rounding, not bit equality. This
module is reproducible: nothing in it accumulates in a thread-dependent order (see
`_Pooling.mean`), so one process gives the same bits for the same input every time.

Why the keys are z-major. Inductor (torch 2.15) evaluates arithmetic on a kernel's own
loop index in int32 and widens only the result: `arange(n) * 2**20`, fused into a
kernel, is emitted as `(1048576 * x0).to(int64)` and wraps from the 2048th element on.
Eager and the exported module are right; only the compiled package is wrong, silently.
So nothing here multiplies a pixel index by a large constant. A key is
`z * cells + pixel`: the large factor meets `z`, which is loaded from memory as int64,
and the pixel index is only ever added. Keep it that way when changing this file, and
keep scripts/check_export_refiner.py passing on a *compiled* package, not just eager.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..model.modules.flex_sparse_blocks import SparseResBlock3d
from ..model.modules.sparse_unet import Sparse3DUNet

# z is the quantised log-depth relative to the per-image minimum, at
# 1/refiner_depth_resolution (1/256) per bin, so 2**20 bins span 4096 nats of
# log-depth: unreachable. Values are clamped into it regardless, so that a non-finite
# depth cannot push `z * cells + pixel` out of int64.
Z_LIMIT = 1 << 20
_KEY_SENTINEL = torch.iinfo(torch.int64).max

# Flat kernel index v = (di+1)*9 + (dj+1)*3 + (dz+1), FlexGEMM's enumeration.
_KERNEL_OFFSETS = [(di, dj, dz) for di in (-1, 0, 1) for dj in (-1, 0, 1) for dz in (-1, 0, 1)]
# The voxels are a depth surface: about nine in ten of a voxel's neighbours sit in its
# own depth plane (dz == 0), and most voxels have no neighbour off it at all. So the
# nine in-plane taps are computed for every voxel and the eighteen off-plane taps only
# for the voxels that have one, which roughly halves the work of a convolution.
_PLANE_TAPS = [v for v, (_, _, dz) in enumerate(_KERNEL_OFFSETS) if dz == 0]
_OFF_TAPS = [v for v, (_, _, dz) in enumerate(_KERNEL_OFFSETS) if dz != 0]


class _Level:
    """One resolution level of the sparse voxel set.

    pixel    [M] int64: (batch * height + i) * width + j
    z        [M] int64: depth bin
    keys     [M] int64, sorted ascending: z * cells + pixel. None at level 0, whose
             voxels are simply the pixels in order.
    batch, height, width   the dense extent of this level, python ints (static)

    Neighbours are rows of the zero-padded feature table: 0 where the neighbour does
    not exist, row + 1 where it does. Built on first use:

    plane     [M, 9]   the in-plane taps (_PLANE_TAPS) of every voxel
    off_rows  [R]      the voxels with at least one off-plane neighbour
    off       [R, 18]  their off-plane taps (_OFF_TAPS)
    """

    def __init__(self, pixel: Tensor, z: Tensor, keys: Tensor | None,
                 batch: int, height: int, width: int):
        self.pixel = pixel
        self.z = z
        self.keys = keys
        self.batch = batch
        self.height = height
        self.width = width
        self._neighbors: tuple[Tensor, Tensor, Tensor] | None = None

    @property
    def cells(self) -> int:
        return self.batch * self.height * self.width

    def neighbors(self) -> tuple[Tensor, Tensor, Tensor]:
        """(plane, off_rows, off)."""
        if self._neighbors is None:
            self._neighbors = (_dense_neighbors(self) if self.keys is None else _searched_neighbors(self))
        return self._neighbors


def _dense_neighbors(level: _Level) -> tuple[Tensor, Tensor, Tensor]:
    """Level 0: one voxel per pixel, in pixel order, so voxel row == pixel index, and
    the neighbour in direction (di, dj, dz) exists iff pixel (i+di, j+dj) is dz bins away."""
    batch, height, width = level.batch, level.height, level.width
    z = level.z.view(batch, height, width)
    table_row = level.pixel.view(batch, height, width) + 1
    # Out-of-image neighbours get a z no real voxel is within 1 of, and table row 0.
    z_padded = F.pad(z, (1, 1, 1, 1), value=-4)
    row_padded = F.pad(table_row, (1, 1, 1, 1), value=0)

    plane = []
    has_off = torch.zeros_like(z, dtype=torch.bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            delta = z_padded[:, 1 + di:1 + di + height, 1 + dj:1 + dj + width] - z
            row_there = row_padded[:, 1 + di:1 + di + height, 1 + dj:1 + dj + width]
            plane.append(torch.where(delta == 0, row_there, 0).reshape(-1))
            has_off = has_off | (delta.abs() == 1)

    # Data-dependent length: the voxels with a neighbour one bin up or down.
    off_rows = torch.nonzero(has_off.reshape(-1)).squeeze(1)
    image = off_rows // (height * width)
    i = (off_rows // width) % height
    j = off_rows % width
    padded_width = width + 2
    here = (image * (height + 2) + i + 1) * padded_width + j + 1
    z_flat, row_flat = z_padded.reshape(-1), row_padded.reshape(-1)
    z_here = level.z.index_select(0, off_rows)
    off = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            there = here + (di * padded_width + dj)
            delta = z_flat.index_select(0, there) - z_here
            row_there = row_flat.index_select(0, there)
            for dz in (-1, 1):
                off.append(torch.where(delta == dz, row_there, 0))
    return torch.stack(plane, dim=1), off_rows, torch.stack(off, dim=1)


def _searched_neighbors(level: _Level) -> tuple[Tensor, Tensor, Tensor]:
    """Coarser levels: look every neighbour key up in the sorted key list."""
    height, width, cells = level.height, level.width, level.cells
    keys, pixel, z = level.keys, level.pixel, level.z
    i = (pixel // width) % height
    j = pixel % width
    offsets = torch.tensor(_KERNEL_OFFSETS, dtype=torch.int64, device=keys.device)     # [27, 3]
    di, dj, dz = offsets[:, 0], offsets[:, 1], offsets[:, 2]
    inside = ((i[:, None] + di >= 0) & (i[:, None] + di < height)
              & (j[:, None] + dj >= 0) & (j[:, None] + dj < width) & (z[:, None] + dz >= 0))
    query = keys[:, None] + (dz * cells + di * width + dj)                             # [M, 27]
    position = torch.searchsorted(keys, query)
    # One trailing sentinel, so that a search result of M (past the end) reads a key
    # that matches nothing instead of needing a clamp against a symbolic size.
    keys_padded = torch.cat([keys, keys.new_full((1,), _KEY_SENTINEL)])
    found = inside & (keys_padded[position] == query)
    table_row = torch.where(found, position + 1, 0)

    plane = table_row[:, _PLANE_TAPS]
    off = table_row[:, _OFF_TAPS]
    # Data-dependent length: the voxels with a neighbour one bin up or down.
    off_rows = torch.nonzero((off > 0).any(dim=1)).squeeze(1)
    return plane, off_rows, off.index_select(0, off_rows)


class _Pooling:
    """How a level maps onto its 2x2x2 parents.

    parent_row  [M]      for every voxel, the row of its parent
    children    [Mp, 8]  for every parent, its children as rows of the zero-padded
                         feature table (row + 1), in voxel order; 0 where there is none
    count       [Mp]     children per parent, 1..8
    """

    def __init__(self, parent_row: Tensor, children: Tensor, count: Tensor):
        self.parent_row = parent_row
        self.children = children
        self.count = count

    def mean(self, feats: Tensor) -> Tensor:
        """Mean over the children that exist, [M, C] -> [Mp, C].

        A gather of each parent's children followed by a sum, not an `index_add` onto
        the parents. Two reasons, both met while writing this:

          * on CUDA `index_add` accumulates duplicate rows in whatever order the
            threads arrive, so the float sum differs in its last bit from run to run,
            and the depth binning downstream turns a last bit into millimetres at
            single pixels. Here the sum runs in a fixed order: same input, same bits.
          * the other deterministic form, `index_copy` into a dense [Mp * 8, C] table,
            is miscompiled by Inductor (torch 2.15) at this size: the compiled package
            aborts with `index out of bounds` on indices that are in bounds, and are
            correct when returned as an output instead.
        """
        table = torch.cat([feats.new_zeros((1, feats.shape[1])), feats])
        return table[self.children].sum(dim=1) / self.count.to(feats.dtype)[:, None]


def _pool_level(level: _Level) -> tuple[_Level, _Pooling]:
    """The 2x2x2 parents of a level, and the mapping onto them."""
    batch, height, width = level.batch, level.height, level.width
    parent_height, parent_width = (height + 1) // 2, (width + 1) // 2
    parent_cells = batch * parent_height * parent_width
    pixel = level.pixel
    image = pixel // (height * width)
    i = (pixel // width) % height
    j = pixel % width
    parent_pixel = (image * parent_height + i // 2) * parent_width + j // 2
    # The large factor multiplies z, never the pixel index: see the module docstring.
    parent_key = (level.z // 2) * parent_cells + parent_pixel

    # Stable, so that siblings keep their voxel order and the mean is reproducible.
    ordered, order = torch.sort(parent_key, stable=True)
    is_first = torch.cat([ordered.new_ones((1,), dtype=torch.bool), ordered[1:] != ordered[:-1]])
    # Data-dependent length: the number of distinct parents.
    first = torch.nonzero(is_first).squeeze(1)
    parent_keys = ordered.index_select(0, first)
    parent_row = torch.searchsorted(parent_keys, parent_key)

    # The children of parent p are ordered[first[p] : first[p] + count[p]].
    count = torch.searchsorted(ordered, parent_keys, right=True) - first
    sibling = torch.arange(8, device=ordered.device)
    order_padded = torch.cat([order, order.new_zeros((7,))])       # first[p] + 7 stays in range
    children = torch.where(sibling < count[:, None], order_padded[first[:, None] + sibling] + 1, 0)

    parent = _Level(parent_keys % parent_cells, parent_keys // parent_cells, parent_keys,
                    batch, parent_height, parent_width)
    return parent, _Pooling(parent_row, children, count)


def _conv(feats: Tensor, level: _Level, conv: nn.Module) -> Tensor:
    """Submanifold 3x3x3 convolution: gather the neighbours and multiply, the nine
    in-plane taps for every voxel, the eighteen off-plane taps for the voxels that
    have one."""
    weight, bias = conv.weight, conv.bias
    out_channels, in_channels = weight.shape[0], weight.shape[-1]
    kernel = weight.reshape(out_channels, 27, in_channels)
    plane, off_rows, off = level.neighbors()
    table = torch.cat([feats.new_zeros((1, in_channels)), feats])  # row 0: "no neighbour"

    # addmm, not `x @ w + bias`: under autocast it computes and returns the autocast
    # dtype, as FlexGEMM's convolution does; the sum would promote to fp32.
    out = torch.addmm(bias, table[plane].flatten(1),
                      kernel[:, _PLANE_TAPS].reshape(out_channels, -1).t())
    extra = table[off].flatten(1) @ kernel[:, _OFF_TAPS].reshape(out_channels, -1).t()
    return out.index_add(0, off_rows, extra.to(out.dtype))


def _res_block(feats: Tensor, level: _Level, block: SparseResBlock3d) -> Tensor:
    h = block.activation_fn(block.norm1(feats).type_as(feats))
    h = _conv(h, level, block.conv1)
    h = block.activation_fn(h)
    h = _conv(h, level, block.conv2)
    return h + block.skip_connection(feats)


class TorchSparseRefiner(nn.Module):
    """`MoGeModel._refine_logz` on plain PyTorch operators.

    Wraps a trained `Sparse3DUNet` and reads its parameters in place, so there is no
    second copy of the weights and no state to convert.

        refined_logz = refiner(point_coord, encoder_feature)

        point_coord      [B, H, W, 3]  (x/z, y/z, logz), any float dtype
        encoder_feature  [B, C, H/16, W/16]
        -> refined_logz  [B, H, W] float32
    """

    def __init__(self, unet: Sparse3DUNet, depth_resolution: float):
        super().__init__()
        if any(factor != 2 for factor in unet.downsample_factors):
            raise NotImplementedError(f"only 2x pooling is implemented, got {unet.downsample_factors}")
        for module in unet.modules():
            if isinstance(module, SparseResBlock3d):
                for conv in (module.conv1, module.conv2):
                    if tuple(conv.kernel_size) != (3, 3, 3) or tuple(conv.dilation) != (1, 1, 1):
                        raise NotImplementedError("only 3x3x3 undilated convolutions are implemented")
        self.unet = unet
        self.depth_resolution = float(depth_resolution)

    def forward(self, point_coord: Tensor, encoder_feature: Tensor) -> Tensor:
        unet = self.unet
        point_coord = point_coord.float()
        batch, height, width, _ = point_coord.shape
        stride = unet.encoder_downsample
        if (height, width) != (encoder_feature.shape[2] * stride, encoder_feature.shape[3] * stride):
            raise ValueError(f"point map {height}x{width} is not {stride}x the encoder feature "
                             f"{tuple(encoder_feature.shape[2:])}")

        # Voxelize exactly as MoGeModel._voxelize does (fp32, per-image z origin).
        logz = point_coord[..., 2]
        zq = torch.round(logz * self.depth_resolution).long()
        z = (zq - zq.amin(dim=(1, 2), keepdim=True)).clamp(0, Z_LIMIT - 1).reshape(-1)
        pixel = torch.arange(batch * height * width, device=z.device)
        level = _Level(pixel, z, None, batch, height, width)

        feats = unet.input_proj(point_coord.reshape(-1, 3))

        num_levels = len(unet.down_stages)
        levels: list[_Level] = [level]
        poolings: list[_Pooling] = []
        skips: list[Tensor] = []
        for index, stage in enumerate(unet.down_stages):
            for block in stage:
                feats = _res_block(feats, level, block)
            if index < num_levels - 1:
                skips.append(feats)
                level, pooling = _pool_level(level)
                levels.append(level)
                poolings.append(pooling)
                feats = unet.downsample_blocks[index].linear(pooling.mean(feats))

        # Condition on the dense encoder feature at the bottleneck: the deepest level's
        # (batch, i, j) is one cell of the encoder grid.
        dense = encoder_feature.permute(0, 2, 3, 1).reshape(-1, encoder_feature.shape[1])
        sampled = unet.encoder_fuse(dense.index_select(0, level.pixel))
        feats = unet.fuse_proj(torch.cat([feats, sampled], dim=-1))

        for block in unet.bottleneck_stage:
            feats = _res_block(feats, level, block)

        for index, (upsample, stage) in enumerate(zip(unet.upsample_blocks, unet.up_stages)):
            target = num_levels - 2 - index
            level = levels[target]
            feats = upsample.linear(feats).index_select(0, poolings[target].parent_row) + skips[target]
            for block in stage:
                feats = _res_block(feats, level, block)

        delta = unet.out_proj(feats).float().reshape(batch, height, width)
        return logz + delta
