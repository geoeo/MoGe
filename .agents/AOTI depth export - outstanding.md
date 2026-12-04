# AOTI depth export: state and outstanding tasks

First written 2026-12-03 on the RTX 4070 Ti SUPER machine. Updated 2026-12-04 after the
work was finished on a second machine (RTX 3060, 12 GiB), inside the rebuilt
devcontainer (Ubuntu 24.04 / CUDA 13.4 / torch 2.15.0+cu134 / Python 3.12).
User-facing description and all measured numbers: `docs/aoti_export.md`.

## What exists

- `moge/export/` (subpackage, no upstream file touched)
  - `depth_pipeline.py`: `DepthExport`, the depth path of `MoGeModel.infer` as one
    exportable module. Signature `depth, mask = model(image, fov_x)`.
  - `sparse_unet_torch.py`: the FlexGEMM refiner on plain PyTorch operators.
  - `focal_shift.py`: shift recovery without scipy.
  - `image_resize.py`: antialiased bilinear resize without `_upsample_bilinear2d_aa`.
  - `precision.py`: the four precision modes (same as WAFT).
- `scripts/`: `depth_export_common.py`, `export_dataset.py`, `aot_compile_depth.py`,
  `run_depth_aoti.py`, `evaluate_depth_aoti.py`, `run_aot_export_chain.sh`,
  `check_export_refiner.py`, `check_depth_export.py`.
- `scripts/cpp/` (new 2026-12-04): `depth_aoti.cpp`, the C++ loader and snapshot
  reader, with `build.sh` (plain g++, C++20, against the wheel's libtorch) and a
  `CMakeLists.txt` for the same program.
- `docs/aoti_export.md`.
- Commit `6fa86fa` holds the state of 2026-12-03. The changes of 2026-12-04 are
  **not committed**: `scripts/cpp/`, `scripts/aot_compile_depth.py`,
  `scripts/depth_export_common.py`, `scripts/run_depth_aoti.py`,
  `scripts/depth_inference.py`, `docs/aoti_export.md`, this file.

## Done on 2026-12-04 (RTX 3060)

Everything was rebuilt from the checkpoints. `pretrained/` did not exist on this
machine; `moge-3-vitl.pt` and `moge-3-vitg.pt` were downloaded from the Hugging Face
hub (`Ruicheng/moge-3-vitl`, `Ruicheng/moge-3-vitg`, file `model.pt`).

- **Validation uses the REALM frames only** (`custom/realm_2_100m_w_tandem`), by
  decision of 2026-12-04. `example_images` and other data are not to be used; the
  figures for them in the doc are from the first machine, the day before.
- **The two edits that had only been byte-compiled are validated.** The chain runs all
  four steps, exit 0, for ViT-L in fp16 with 0, 1 and 3 refine steps and at 960x540 /
  level 5 / 1 step, ViT-L in fp32 with 0 and 3 steps, ViT-G fp16 (the defaults) and
  ViT-G fp32. `build_info.json` carries `token_grid_hw` / `refiner_point_map_hw`; the hint
  line prints; no warning threshold was hit.
- **ViT-G did not fit the 12 GiB card, fixed.** The compile succeeded but the build's
  own check ran out of memory, because the eager model and the package each hold the
  4.6 GiB of weights. `aot_compile_depth.py` and `run_depth_aoti.py --compare-eager`
  now take the eager model off the GPU before the package is loaded
  (`release_gpu_memory` in `depth_export_common.py`). It has to be moved to the CPU:
  deleting it frees nothing, Inductor keeps a graph module that shares its parameters.
  `run_depth_aoti.py --compare-eager` therefore runs the eager model over all images
  first and keeps the references on the CPU.
- **C++ loading: works.** `AOTIModelPackageLoader` output is bit-identical to the
  Python loader's (ViT-L and ViT-G, fp32 and fp16). Built with g++ directly and with
  cmake 4.5; the devcontainer has no cmake, it was installed into a scratch folder for
  the test.
- **Snapshot readable from C++: yes.** `torch::pickle_load` reads the `.pt2` snapshot as
  written.
- **Peak GPU memory: measured**, table in the doc (5.1 to 10.2 GiB for the whole
  process). `run_depth_aoti.py` prints it. torch's own counters miss the package's
  weights, which the runtime allocates with `cudaMalloc`.
- **Other hardware: the RTX 3060**, own section in the doc. Accuracy figures reproduce;
  it is 2.5 to 3 times slower.
- **tf32 / default against eager: table rows added** (fp32 package, ViT-L).
- **ViT-G in fp32: built and checked** (meanrel 2.0e-6 against eager).
- **Batch size 2: works**, eager and compiled, fp32 and fp16 (ad hoc test, not a
  script in the repository).
- **Found on the way:** in fp16 the log of the metric scale is a float16, so the depth
  map moves in steps of 0.2 % (0.4 %). `MoGeModel.infer(use_fp16=True)` has the same
  property. It shows between a package and its eager model on one frame of the
  960x540 / level 5 build, which is why that row is at 7e-4 on both machines.
  Described in the doc.
- `scripts/depth_inference.py` now defaults to `custom/realm_2_100m_w_tandem`, as the
  export scripts (the former `realm_1_100m_w_tandem` exists on neither machine).

## Outstanding

### Never tested

- **Jetson Orin**, or any card below 12 GiB with ViT-G. ViT-G fp32 needs 10.2 GiB for
  the package alone, which leaves little on a 12 GiB card that also drives a display.
- **Batch size above 1 through the scripts.** `iter_frames` yields one image at a time;
  there is no `--batch-size`. Decided 2026-12-04: not to be added for now. The model
  code supports a batch (see the doc), so it is a change to the scripts only if it is
  ever wanted.

### Known limits, by design

- Depth only. No normals, no point map, no per-step outputs.
- `fov_x` is a required input. Estimating it (the `fov_x=None` path of `infer`) is not
  implemented; it would need the focal-and-shift variant of the solver.
- The warning thresholds in `aot_compile_depth.py` are loose (a few times the largest
  sound value). With refinement the end-to-end figure is mostly amplified rounding;
  `check_export_refiner.py` is the test that can actually fail a broken refiner.
- In fp16 a one-step flip of the metric scale gives a meanrel near 2e-3 on that frame,
  below the fp16 threshold of 5e-3, so it does not warn.
- A depth map that does not pool (noise) makes the coarse levels as large as the fine
  one, and memory grows accordingly. A pure-noise image ran fine at 640x480; no limit
  was looked for. FlexGEMM scales the same way.

### Recheck on a torch upgrade

The first two are worked around in `moge/export/sparse_unet_torch.py`, the third in
`scripts/depth_export_common.py`; all are described in the doc. None was reported
upstream.

1. Inductor computes arithmetic on a kernel's loop index in int32 before widening
   (`arange(n) * 2**20` wraps). Workaround: z-major voxel keys.
2. Inductor miscompiles a large `index_copy` (out-of-bounds abort on in-bounds
   indices). Workaround: pooling as a gather.
3. After `aoti_compile_and_package`, something in Inductor keeps a graph module alive
   that shares the model's parameters, so `del model` does not free GPU memory.
   Workaround: `model.to("cpu")` first.

Also `aten._upsample_bilinear2d_aa` still has no c-shim in 2.15; if it gets one,
`image_resize.py` can go. And torch 2.15 headers need C++20 (`scripts/cpp/build.sh`).

### Housekeeping

- **This machine (RTX 3060):** `outputs/` was emptied on 2026-12-04 after the
  validation (packages, snapshots and the C++ binary are gone; rebuild with the chain
  and `scripts/cpp/build.sh`). `pretrained/` holds the two checkpoints, 6 GiB, ignored
  by git.
- **First machine (RTX 4070 Ti SUPER), not reachable from here:**
  - the stale build `outputs/aoti/moge-3-vitl/fp32_640x480_r1/` (first test compile,
    resolution level 3). Delete it.
  - the builds under `outputs/aoti/` there carry the old `build_info.json` key names;
    rebuild or delete.
  - the dev container `moge3-aoti-dev` (image `moge3-aoti-dev-base`) may still be
    running: `docker rm -f moge3-aoti-dev && docker rmi moge3-aoti-dev-base`.
- `.devcontainer/compose.yaml` and `.devcontainer/host_groups` have uncommitted,
  machine-specific changes (the data mount path and the host's groups). They predate
  this work and were left alone.
