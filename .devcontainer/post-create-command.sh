#!/usr/bin/env sh

set -eu

CONDA_NUMBER_CHANNEL_NOTICES=0
CONDA_TOS_ACCEPTED=yes
export CONDA_NUMBER_CHANNEL_NOTICES CONDA_TOS_ACCEPTED

conda config --set remote_read_timeout_secs 120

conda run -n moge3 pip install -r requirements.txt

# Guard the torch build. torch/torchvision are installed in the Dockerfile from
# the cu134 index. pyproject.toml only asks for torch>=2.4, so a future pin could
# quietly pull PyPI's torch over it -- the same version string but built for
# CUDA 13.2. Fail here rather than later (same guard as depthsplat).
conda run -n moge3 python -c "\
import torch, sys; \
print(f'torch {torch.__version__} cuda={torch.version.cuda}'); \
sys.exit(0 if torch.version.cuda == '13.4' and torch.__version__.endswith('+cu134') else 1)"

# FlexGEMM (pinned in pyproject.toml, used by MoGe-3's sparse refinement, i.e.
# refine_steps > 0) was written against Triton 3.7. torch 2.15 pairs with
# Triton 3.9, which rejects two constructs in its kernels:
#   - casting a `tl.const` pointer to a non-const pointer type
#     ("Cannot bitcast pointer between different address spaces");
#   - comparing/filling int32 tensors with the unsigned literal 0xffffffff
#     ("Scalar 4294967295 is out of range for type int32"); -1 is the same bits.
# Patch the installed package in place rather than fork it. Idempotent.
FLEX_GEMM_TRITON_DIR=$(conda run -n moge3 python -c "\
import importlib.util, pathlib; \
spec = importlib.util.find_spec('flex_gemm'); \
print(pathlib.Path(next(iter(spec.submodule_search_locations))) / 'kernels' / 'triton')")
sed -i \
	-e 's/tl\.cast(keys_ptr, tl\.pointer_type(tl\.int32))/tl.cast(keys_ptr, tl.pointer_type(tl.int32, const=True))/' \
	"$FLEX_GEMM_TRITON_DIR/hashmap.py"
find "$FLEX_GEMM_TRITON_DIR" -type f -name '*.py' -exec sed -i -E \
	-e 's/(!= |other=)0xffffffff/\1-1/g' {} +
if grep -R -Eq 'tl\.cast\(keys_ptr, tl\.pointer_type\(tl\.int32\)\)|(!= |other=)0xffffffff' "$FLEX_GEMM_TRITON_DIR"; then
	echo "Failed to patch Triton 3.9 incompatibilities in $FLEX_GEMM_TRITON_DIR" >&2
	exit 1
fi

# Make conda activation available in future bash shells and avoid duplicate lines.
conda --no-plugins init bash
if ! grep -qxF "conda activate moge3" /home/ubuntu/.bashrc; then
	echo "conda activate moge3" >> /home/ubuntu/.bashrc
fi
