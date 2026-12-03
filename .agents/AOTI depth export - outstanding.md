# AOTI depth export: state and outstanding tasks

Written 2026-12-03, when work was stopped on request after the documentation.
User-facing description and all measured numbers: `docs/aoti_export.md`.

## What exists

- `moge/export/` (new subpackage, no upstream file touched)
  - `depth_pipeline.py`: `DepthExport`, the depth path of `MoGeModel.infer` as one
    exportable module. Signature `depth, mask = model(image, fov_x)`.
  - `sparse_unet_torch.py`: the FlexGEMM refiner on plain PyTorch operators.
  - `focal_shift.py`: shift recovery without scipy.
  - `image_resize.py`: antialiased bilinear resize without `_upsample_bilinear2d_aa`.
  - `precision.py`: the four precision modes (same as WAFT).
- `scripts/`: `depth_export_common.py`, `export_dataset.py`, `aot_compile_depth.py`,
  `run_depth_aoti.py`, `evaluate_depth_aoti.py`, `run_aot_export_chain.sh`,
  `check_export_refiner.py`, `check_depth_export.py`.
- `docs/aoti_export.md`.
- Nothing is committed. `.gitignore` already ignores `outputs/*` (added outside this
  work, together with `outputs/.gitkeep`).

## Verified (see the tables in the doc)

- Full chain, all four steps, exit 0: ViT-L fp16 and fp32 (640x480, 3 steps); ViT-G
  fp16 (the chain's defaults); ViT-L fp16 at 960x540 / level 5 / 1 step; ViT-L with 0
  steps in fp32 and fp16; ViT-L fp16 with 1 step.
- `check_export_refiner.py` passes on 2 REALM frames x 3 steps and 11 example images x
  2 steps.
- Packages are bit-reproducible run to run (ViT-L, fp32 and fp16).
- fp32 and tf32 builds hold a byte-identical `.so` and kernels.
- No proxy-executor fallback in the compile log.

## Outstanding

### Not re-run after the last edits

The last two edits were made after the final validation runs and were only
byte-compiled, not executed:

1. `scripts/aot_compile_depth.py`: the warning thresholds
   (`FP32_MEAN_REL_LIMIT_UNREFINED`, `FP32_MEAN_REL_LIMIT`, `FP16_MEAN_REL_LIMIT`) and
   the extra hint line printed when `--refine-steps > 0`.
2. `scripts/depth_export_common.py`: `build_info.json` keys renamed from `token_grid` /
   `refiner_point_map` to `token_grid_hw` / `refiner_point_map_hw`. Nothing reads these
   keys back.

One run of `bash scripts/run_aot_export_chain.sh` (about 8 minutes for ViT-L) covers
both. The builds currently under `outputs/aoti/` carry the old key names.

### Never tested

- **C++ loading.** Everything was driven through `torch._inductor.aoti_load_package`.
  `AOTIModelPackageLoader` on the same `.pt2` is expected to work (no proxy executor,
  plain tensor signature, bool output) but was not tried. depthsplat's
  `.github/agents/cpp-inference.md` is the template.
- **Peak GPU memory of a package.** Not measured. A compiled refiner on its own peaked
  at about 3.3 GiB in fp32 at level 9 (one call); the whole ViT-G fp16 pipeline ran
  on the 16 GiB card next to other processes. Unknown for the RTX 3060 and for the
  Jetson Orin; lower `--resolution-level` if it does not fit.
- **Other hardware.** Only the RTX 4070 Ti SUPER. Timings and the fp16 rounding figures
  will differ elsewhere.
- **tf32 / default against eager, as a table.** One number exists (ViT-L, tf32, one
  frame: meanrel 2.7e-4). The doc gives no row for these modes.
- **ViT-G in fp32.** Only fp16 was built for ViT-G.
- **Batch size above 1.** The code is written for a batch (per-image z origin, keys
  include the image index) but every run used batch 1.
- **Snapshot readability from C++** (`torch::pickle_load`). The snapshot holds only
  tensors, str, int; the Python loader runs with `weights_only=True` and an empty
  allowlist, as in the other repos, but no C++ reader was run.

### Known limits, by design

- Depth only. No normals, no point map, no per-step outputs.
- `fov_x` is a required input. Estimating it (the `fov_x=None` path of `infer`) is not
  implemented; it would need the focal-and-shift variant of the solver.
- The warning thresholds in `aot_compile_depth.py` are loose (a few times the largest
  sound value). With refinement the end-to-end figure is mostly amplified rounding;
  `check_export_refiner.py` is the test that can actually fail a broken refiner.
- A depth map that does not pool (noise) makes the coarse levels as large as the fine
  one, and memory grows accordingly. A pure-noise image ran fine at 640x480; no limit
  was looked for. FlexGEMM scales the same way.

### Recheck on a torch upgrade

Both are worked around in `moge/export/sparse_unet_torch.py` and described in the doc.
Neither was reported upstream.

1. Inductor computes arithmetic on a kernel's loop index in int32 before widening
   (`arange(n) * 2**20` wraps). Workaround: z-major voxel keys.
2. Inductor miscompiles a large `index_copy` (out-of-bounds abort on in-bounds
   indices). Workaround: pooling as a gather.

Also `aten._upsample_bilinear2d_aa` still has no c-shim in 2.15; if it gets one,
`image_resize.py` can go.

### Housekeeping

- **Stale build:** `outputs/aoti/moge-3-vitl/fp32_640x480_r1/` is from the very first
  test compile (resolution level 3, before several fixes). Its directory name does not
  say level 3. Delete it or rebuild it.
- `outputs/` holds about 15 GiB of packages and snapshots from the validation runs.
- **Dev container** `moge3-aoti-dev` (image `moge3-aoti-dev-base`) is still running; it
  was used for all runs because the real devcontainer has not been rebuilt since the
  move to Ubuntu 24.04 / CUDA 13.4 / torch 2.15. Remove with
  `docker rm -f moge3-aoti-dev && docker rmi moge3-aoti-dev-base`.
- The session scratch directory holds about 3 GiB of test packages and logs; it is
  session-scoped and can be deleted.
- `scripts/depth_inference.py` still defaults to
  `/workspaces/custom/realm_1_100m_w_tandem`, which does not exist on this machine.
  The export scripts default to `custom/realm_2_100m_w_tandem`, as depthsplat and WAFT.
