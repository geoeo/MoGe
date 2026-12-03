# FlexGEMM Support for Torch 2.6

> **Superseded 2026-12-03.** The devcontainer moved to Ubuntu 24.04 / CUDA 13.4.3 /
> torch `2.15.0+cu134` / Triton `3.9.0` / Python 3.12 (same as WAFT and depthsplat).
> The Triton 3.2 recipe below no longer applies and must not be run on that stack.
> Triton 3.9 needs a different, much smaller patch (const pointer cast in
> `hashmap.py`, `0xffffffff` -> `-1` sentinels), which
> `.devcontainer/post-create-command.sh` now applies automatically. Checked on the
> RTX 4070 Ti SUPER: MoGe-3 ViT-L/ViT-G run with `refine_steps=3`, and the patched
> kernels on Triton 3.9 match unpatched FlexGEMM on Triton 3.7.1 (upstream's
> locked version) to within the refiner's own run-to-run jitter.

## Environment

- PyTorch: `2.6.0+cu126`
- Triton: `3.2.0`, installed as PyTorch 2.6's matching dependency
- MoGe: `3.0.0`, using MoGe v3 with the ViT-G checkpoint
- FlexGEMM commit: `b2fadb29d41846c7981ade6801ffc689fae119cf`
- GPU tested: NVIDIA RTX 4070 Ti SUPER

## Findings

MoGe issue [#156](https://github.com/microsoft/MoGe/issues/156) recommends FlexGEMM's `dev/all_triton` branch to avoid compiling its CUDA extension. MoGe already pins the exact head of that branch, so changing branches does not resolve the runtime failures seen with Triton 3.2.

The branch's pure-Triton kernels contain several constructs that are incompatible with Triton 3.2:

- JIT-side `dtype.itemsize` is unavailable.
- Pointer `element_ty.primitive_bitwidth` resolves to `NotImplementedType`.
- `tl.pointer_type` parameter annotations are parsed incorrectly as `ier_type`.
- Optional annotations such as `tl.tensor | None` fail during JIT compilation.
- Chained Boolean expressions such as `A or B or C` are unsupported.
- `tl.reduce_or` is unavailable; the equivalent is `tl.reduce` with a JIT-decorated bitwise-OR combine function.

## Required Compatibility Patch

Apply these changes to the installed FlexGEMM package after dependency installation:

- Removes incompatible pointer and optional tensor annotations from Triton kernels.
- Replaces unsupported key/query dtype introspection with the literal width `4`, because FlexGEMM packs both into `int32` views before launching the affected hashmap kernels.
- Rewrites the chained Boolean expression into a Triton 3.2-compatible form.
- Replaces `tl.reduce_or` with `tl.reduce(..., combine_fn=_bitwise_or)`.
- Checks that incompatible source forms no longer remain.
- Applies idempotently on repeated post-create runs.

The following is the complete patch recipe that was tested. It discovers the active FlexGEMM installation instead of assuming a `site-packages` path:

```sh
FLEX_GEMM_HASHMAP=$(python -c 'import importlib.util; from pathlib import Path; spec = importlib.util.find_spec("flex_gemm"); assert spec and spec.submodule_search_locations; print(Path(next(iter(spec.submodule_search_locations))) / "kernels/triton/hashmap.py")')
FLEX_GEMM_TRITON_DIR=$(dirname "$FLEX_GEMM_HASHMAP")
FLEX_GEMM_POST_PROCESS="$FLEX_GEMM_TRITON_DIR/neighbor_cache/post_process.py"

find "$FLEX_GEMM_TRITON_DIR" -type f -name '*.py' -exec sed -i \
	-e 's/: tl\.pointer_type | None//g' \
	-e 's/: tl\.pointer_type//g' \
	-e 's/: tl\.tensor | None//g' \
	{} +

sed -i \
	-e 's/query_(vec\.dtype\.primitive_bitwidth \/\/ 8)/(query_vec.dtype.primitive_bitwidth \/\/ 8)/g' \
	-e 's/(keys_ptr\.dtype\.element_ty\.primitive_bitwidth \/\/ 8)/4/g' \
	-e 's/(vec\.dtype\.primitive_bitwidth \/\/ 8) == 1 or (vec\.dtype\.primitive_bitwidth \/\/ 8) == 2 or (vec\.dtype\.primitive_bitwidth \/\/ 8) == 4/((vec.dtype.primitive_bitwidth \/\/ 8) == 1 or (vec.dtype.primitive_bitwidth \/\/ 8) == 2) or (vec.dtype.primitive_bitwidth \/\/ 8) == 4/g' \
	-e 's/(query_vec\.dtype\.primitive_bitwidth \/\/ 8)/4/g' \
	-e 's/(vec\.dtype\.primitive_bitwidth \/\/ 8)/4/g' \
	-e 's/query_vec\.dtype\.itemsize/4/g' \
	-e 's/vec\.dtype\.itemsize/4/g' \
	-e 's/keys_ptr\.dtype\.element_ty\.itemsize/4/g' \
	"$FLEX_GEMM_HASHMAP"

if grep -q 'tl\.reduce_or(gray_code, axis=0)' "$FLEX_GEMM_POST_PROCESS"; then
	sed -i \
		-e '/^def _reduce_gray_code_triton_kernel(/i\def _bitwise_or(left: tl.tensor, right: tl.tensor) -> tl.tensor:\
		return left | right\
\
\
@triton.jit' \
		-e 's/tl\.reduce_or(gray_code, axis=0)/tl.reduce(gray_code, axis=0, combine_fn=_bitwise_or)/g' \
		"$FLEX_GEMM_POST_PROCESS"
fi

if grep -R -Eq ': tl\.pointer_type|: tl\.tensor \| None|tl\.reduce_or\(' "$FLEX_GEMM_TRITON_DIR" || \
	 grep -Eq '(vec\.dtype|keys_ptr\.dtype\.element_ty|query_vec\.dtype)\.(itemsize|primitive_bitwidth)|query_\(vec\.dtype|== 1 or .*== 2 or' "$FLEX_GEMM_HASHMAP"; then
	echo "Failed to patch Triton 3.2 incompatibilities in $FLEX_GEMM_TRITON_DIR" >&2
	exit 1
fi
```

The reduction-specific source change produced by this recipe is:

```python
@triton.jit
def _bitwise_or(left: tl.tensor, right: tl.tensor) -> tl.tensor:
		return left | right


@triton.jit
def _reduce_gray_code_triton_kernel(...):
		# Existing loads omitted.
		reduced_code = tl.reduce(gray_code, axis=0, combine_fn=_bitwise_or)
```

Keeping Torch `2.6.0+cu126` and Triton `3.2.0` is preferable to changing versions because those versions are paired by the PyTorch distribution. The required adaptation belongs at the FlexGEMM kernel boundary.

## Validation

The patched implementation passed these CUDA checks:

- `hashmap_build`, `hashmap_lookup`, and `hashmap_unique`, including duplicate-key reconstruction.
- 4D neighbor-map construction for a `3 x 3 x 3` kernel.
- Gray-code post-processing using the replacement bitwise-OR reduction.
- A full MoGe v3 ViT-G inference on `1782216236446771000.png` with `refine_steps=3` and `resolution_level=9`.

The end-to-end test produced depth and mask arrays matching the resized `630 x 476` image. Both the finite-depth fraction and valid-mask fraction were `1.0`; valid metric depth ranged from approximately `26.17` to `42.87`.