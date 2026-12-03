# AOTInductor export of the MoGe-3 depth pipeline

Compiles the depth path of `MoGeModel.infer(image, fov_x=...)` into one self-contained
`.pt2` package that runs without the Python model code, from Python
(`torch._inductor.aoti_load_package`) or C++ (`torch::inductor::AOTIModelPackageLoader`).
Same layout and conventions as the export pipelines in the depthsplat and WAFT
repositories.

Only depth is exported. The normal head, the point map, the per-step outputs and
field-of-view estimation are other workflows of the same model and are left out.

## Quick start

Inside the devcontainer:

```bash
bash scripts/run_aot_export_chain.sh                    # ViT-G, fp16, 640x480, 3 refine steps
bash scripts/run_aot_export_chain.sh --precision fp32

CHECKPOINT=pretrained/moge-3-vitl.pt RESOLUTION=960x540 REFINE_STEPS=1 RESOLUTION_LEVEL=5 \
    bash scripts/run_aot_export_chain.sh
```

The chain runs four steps; each is a script that can be run on its own (`--help` on any
of them):

| step | script | does |
|---|---|---|
| 1 | `scripts/export_dataset.py` | writes a snapshot: input tensors + the eager model's depth for them |
| 2 | `scripts/aot_compile_depth.py` | exports and compiles the package, checks it against eager |
| 3 | `scripts/run_depth_aoti.py` | runs the package; `--compare-eager`, `--benchmark`, `--output-dir` |
| 4 | `scripts/evaluate_depth_aoti.py` | diffs the package against the snapshot; needs no model code |

A build lands in `outputs/aoti/<checkpoint>/<precision>_<width>x<height>_r<refine steps>/`
(`_l<level>` appended for a non-default resolution level) as `moge_depth.pt2` plus
`build_info.json`. The package alone is enough to run; copy it anywhere.

## The package

```
depth, mask = package(image, fov_x)

image  [1, 3, H, W]  float32, RGB, 0..1 (not normalised), contiguous NCHW
fov_x  [1]           float32, horizontal field of view in degrees = 2*atan(width / (2*fx))
depth  [1, H, W]     float32, metres; +inf where mask is False
mask   [1, H, W]     bool
```

This is what `MoGeModel.infer` returns as `depth` and `mask`. `fov_x` does not change
when the image is resized.

Things a consumer has to get right, none of which the package checks:

- **Memory layout.** The generated code reads its inputs with the strides of the tracing
  example. Pass plain contiguous NCHW tensors. A permuted HWC view of the right shape
  is read as a scrambled image.
- **Image size.** H and W are baked in; one package per resolution.
- **torch version.** A package is locked to the torch that built it
  (`build_info.json` records it; the scripts warn on a mismatch).
- **float32 mode**, for fp32/tf32/default builds: see Precision.

## Build parameters

All of these are baked into the graph. `build_info.json` records them.

| parameter | flag | chain variable | default | notes |
|---|---|---|---|---|
| precision | `--precision fp32\|tf32\|default\|fp16` | `--precision` | scripts: `fp32`, chain: `fp16` | see below |
| refinement iterations | `--refine-steps N` | `REFINE_STEPS` | 3 | `MoGeModel.infer`'s default; 0 leaves the refiner out |
| image resolution | `--resolution WxH` | `RESOLUTION` | scripts: as stored, chain: `640x480` | images are resized to it |
| internal resolution | `--resolution-level 0..9` (or `--num-tokens`) | `RESOLUTION_LEVEL` | 9 | 1200..3600 ViT tokens; independent of the image size, decides most of the run time |
| weights | `--checkpoint` | `CHECKPOINT` | `pretrained/moge-3-vitg.pt` | as `scripts/depth_inference.py` |

The refiner always works on a point map of 16x the token grid (832x1104 for a 4:3 image
at level 9), whatever the image size.

### Precision

Same four modes as WAFT's `utils/precision.py` (`moge/export/precision.py`):

- `fp32`, `tf32`, `default` are float32 modes of the **running process**, not of the
  package. Verified on ViT-L: an fp32 build and a tf32 build of the same model contain
  a byte-identical `.so` and identical kernels. `--precision` at compile time only sets
  the mode of the build's own check. A C++ consumer picks the mode itself:

  ```cpp
  at::globalContext().setAllowTF32CuDNN(false);
  at::globalContext().setAllowTF32CuBLAS(false);
  at::globalContext().setFloat32MatmulPrecision("highest");
  ```

- `fp16` is **compiled in**: the network is exported under float16 autocast, as
  `MoGeModel.infer(use_fp16=True)` runs it (which is what `scripts/depth_inference.py`
  does on CUDA). Post-processing stays float32. Run such a package with
  `--precision fp16`.

## What is substituted, and why

`DepthExport` (`moge/export/depth_pipeline.py`) is the export-safe model. Four parts of
`MoGeModel.infer` cannot be compiled as they are:

| original | problem | substitute | how close |
|---|---|---|---|
| FlexGEMM sparse refiner (Triton kernels launched from Python) | not ATen operators; hash maps sized with `.item()` | `moge/export/sparse_unet_torch.py`: same weights, plain PyTorch operators, data-dependent voxel counts as unbacked symbolic sizes | float32 rounding on identical inputs (below) |
| shift recovery (`scipy.optimize.least_squares` on the CPU) | leaves torch | `moge/export/focal_shift.py`: same objective, damped Gauss-Newton in tensor arithmetic | depth offset of at most 1e-5 m on the REALM frames; converges to an equal or lower cost than scipy, which stops at `ftol=1e-3` |
| `F.interpolate(antialias=True)` of the image | no c-shim, would go through the proxy executor | `moge/export/image_resize.py`: the same filter as an explicit weighted sum | 1.2e-7 from torch's CPU kernel, 3e-5 from its CUDA kernel, which is how far those two are from each other |
| xformers SwiGLU (ViT-G only) | opaque custom op | the `SwiGLUFFN` fallback already in the repository, via `XFORMERS_DISABLED` | included in the ViT-G figure below |

The scripts therefore distinguish two comparisons:

- **package vs eager**: the compiled package against the eager `DepthExport` it was
  compiled from. Measures the compile.
- **export-safe vs `MoGeModel.infer`**: `scripts/check_depth_export.py`. Measures the
  substitutions. The reference runs in a child process with xformers enabled, FlexGEMM
  and scipy, as the ordinary pipeline does.

## Measured

torch 2.15.0+cu134, RTX 4070 Ti SUPER, 2026-12-03. Three 640x480 frames of
`custom/realm_2_100m_w_tandem` (depth 56 to 69 m) unless stated. "meanrel" is the mean
relative depth difference over the valid pixels. Masks were identical in every row
unless noted.

### Speed (ms per call, 640x480, level 9)

| model | precision | refine steps | package | `MoGeModel.infer` | eager `DepthExport` |
|---|---|---|---|---|---|
| ViT-L | fp16 | 0 | 89 - 93 | 110 | 132 |
| ViT-L | fp16 | 1 | 132 - 137 | 139 - 143 | 205 - 207 |
| ViT-L | fp16 | 3 | 199 - 210 | 207 | 310 - 326 |
| ViT-L | fp32 | 0 | 275 - 287 | 302 - 309 | 299 - 307 |
| ViT-L | fp32 | 3 | 518 - 549 | 449 - 466 | 606 - 638 |
| ViT-G | fp16 | 3 | 347 - 359 | 412 - 417 | 495 - 511 |

`MoGeModel.infer` was timed the same way (two warm-up calls, mean of eight); in its two
ViT-L rows with three refine steps the first frame is left out, because FlexGEMM was
still compiling kernels during it (1.8 s and 2.4 s per call). In the fp32 row with
refinement it is faster because its refiner is not fp32: FlexGEMM's
convolutions use TF32 unless `flex_gemm.config.SPCONV_ALLOW_TF32` is turned off, whatever
torch's flags say. The package follows the flags. ViT-L, fp16, 960x540, level 5, one
refine step: 85 - 90 ms.

Package sizes: 1.4 GiB for ViT-L, 4.6 GiB for ViT-G (the weights, in float32). Compile
times were 2 to 6 minutes.

### Package vs eager

| model | precision | refine steps | meanrel | max difference |
|---|---|---|---|---|
| ViT-L | fp32 | 0 | 9.8e-7 | 0.12 mm |
| ViT-L | fp32 | 3 | 5.3e-6 | 8.7 cm |
| ViT-L | fp16 | 0 | 1.5e-4 | 5.9 cm |
| ViT-L | fp16 | 1 | 1.6e-4 | 51 cm |
| ViT-L | fp16 | 3 | 1.7e-4 | 97 cm |
| ViT-G | fp16 | 3 | 1.4e-4 | 1.03 m |
| ViT-L | fp16, 960x540, level 5 | 1 | 6.7e-4 | 69 cm |

On the eleven `example_images` (640x480, fov 60, three refine steps, ViT-L), which
include sky and depth ranges up to kilometres: fp16 meanrel 5.5e-4 over all, with the
masks differing on 5 of 3.4 million pixels. In fp32, measured on a build from earlier
the same day (before the pooling was made deterministic; same function): 6.7e-5 over
all, 4.3e-4 for the worst image, masks identical.

Two things to read out of this:

- In fp16 the difference is there before any refinement (1.5e-4 at zero steps): fused
  and unfused kernels do not round alike in half precision. Same as WAFT.
- With refinement the **maximum** is large even in fp32, and that is the model, not the
  compile. The refiner quantises log-depth into bins of 1/256 before it convolves, so a
  change of one float32 rounding step in its input can move a pixel into another bin.
  Measured on the eager refiner alone: perturbing its input by 1e-7 relative changes
  its output by up to 1e-2 in log-depth at single pixels (mean 5e-8 to 7e-6).

So an end-to-end figure after refinement cannot tell a sound refiner from a subtly
wrong one. `scripts/check_export_refiner.py` can: it compares on identical inputs.

### The refiner on identical inputs (`scripts/check_export_refiner.py`)

Largest difference in log-depth, full fp32, FlexGEMM's TF32 switched off:

| inputs | refiner calls | `TorchSparseRefiner` vs FlexGEMM | compiled vs eager |
|---|---|---|---|
| 2 REALM frames, 3 steps | 6 | 6.0e-8 | 3.0e-8 |
| 11 example images, 2 steps | 22 | 3.7e-6 | 9.5e-7 |

Means are around 1e-9. The script exits non-zero above 1e-5.

### Export-safe model vs `MoGeModel.infer` (`scripts/check_depth_export.py`)

| model | precision | refine steps | meanrel | max | `infer` vs its own second run |
|---|---|---|---|---|---|
| ViT-L | fp32 | 0 | 1.2e-6 | 0.29 mm | bit-identical |
| ViT-L | fp32, FlexGEMM TF32 off | 3 | 1.0e-5 | 13 cm | 1.5e-9 |
| ViT-L | fp32 | 3 | 2.3e-5 | 37 cm | 7.0e-6 |
| ViT-L | fp16 | 0 | 6.0e-5 | 3.6 cm | bit-identical |
| ViT-L | fp16 | 3 | 9.5e-5 | 96 cm | bit-identical |
| ViT-G | fp16 | 3 | 6.6e-5 | 60 cm | bit-identical |

The shift solver alone accounts for at most 1e-5 m in every row.

### Reproducibility

The packages give bit-identical output for the same input, run after run, in fp32 and
fp16 (checked: four runs each on two frames, ViT-L, three refine steps), and so does the
eager export-safe model (checked in fp32). That took one deliberate choice, described in
`_Pooling.mean`. `MoGeModel.infer` in fp32 is not
bit-reproducible (last column above).

## Two Inductor bugs worked around (torch 2.15)

Both are in `moge/export/sparse_unet_torch.py`, both pass eager **and**
`ExportedProgram.module()` and fail only in the compiled package. Recheck on a torch
upgrade; neither workaround costs anything.

1. **int32 index arithmetic.** `arange(n) * 2**20`, fused into a kernel, is emitted as
   `(1048576 * x0).to(int64)` with `x0` the kernel's int32 loop index: it wraps from the
   2048th element on, silently. The voxel keys are therefore `z * cells + pixel`, so
   that the large factor multiplies a value loaded from memory.
2. **`index_copy` into a large table.** A deterministic pooling written as `index_copy`
   into an `[Mp * 8, C]` table aborts at run time with `index out of bounds` on indices
   that are in bounds (918k voxels; fine at 57k). The pooling is a gather instead.

## Checking a build

```bash
# 1. the compile, end to end (also runs inside the chain)
python scripts/run_depth_aoti.py --package <pkg> --precision fp32 --compare-eager

# 2. the refiner, on identical inputs, eager and compiled, against FlexGEMM
python scripts/check_export_refiner.py --checkpoint <ckpt> --count 3

# 3. the substitutions, against MoGeModel.infer
python scripts/check_depth_export.py --checkpoint <ckpt> --precision fp16 --count 3
```

`aot_compile_depth.py` warns when its own package-vs-eager figure exceeds a few times
the largest value in the tables above (1e-5 for fp32 without refinement, 2e-3 with,
5e-3 for fp16).
