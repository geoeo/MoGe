"""Single definition of the arithmetic mode used by the export scripts.

Same modes, and the same meaning, as utils/precision.py in the WAFT repository:

  * "fp32":    full fp32 everywhere.
  * "tf32":    TF32 in cuDNN convolutions and in cuBLAS matmul.
  * "default": what torch does when nothing is set -- TF32 in cuDNN convolutions, fp32
               matmul.
  * "fp16":    the network under `torch.autocast(dtype=float16)`, as
               `MoGeModel.infer(use_fp16=True)` runs it, with TF32 allowed for what
               autocast keeps in float32. Inputs, outputs and the post-processing
               (shift recovery, metric scale, mask) stay float32.

scripts/depth_inference.py sets no flags and passes `use_fp16=True` on CUDA, so it runs
float16 autocast over torch's defaults. That is "fp16" here except for the matmul
flag, which only reaches the few operations autocast leaves in float32.

The three float32 modes are a property of the *process that runs the model*: cuDNN and
cuBLAS read the flags at call time, for an eager model and for a compiled package alike.
A C++ consumer has to pick its mode itself:

    at::globalContext().setAllowTF32CuDNN(false);
    at::globalContext().setAllowTF32CuBLAS(false);
    at::globalContext().setFloat32MatmulPrecision("highest");

fp16 is different: it is compiled into a package that was exported under it, and such a
package computes in float16 whatever the loading process sets.

`set_float32_matmul_precision` alone does not cover cuDNN, whose `allow_tf32` defaults
to True, so every flag is set explicitly here and neither explicit mode depends on a
torch default.

One thing these flags do not reach is the *original* refiner: FlexGEMM's Triton
convolutions have their own switch, `flex_gemm.config.SPCONV_ALLOW_TF32`, which defaults
to True. So `MoGeModel.infer` refines in TF32 even in a process that is otherwise full
fp32. The exported refiner (moge/export/sparse_unet_torch.py) uses cuBLAS and follows
the flags above. scripts/check_export_refiner.py sets both sides to match.
"""

import torch

MODES = ("fp32", "tf32", "default", "fp16")


def set_precision(mode: str) -> None:
    """Put this process into one of MODES. "default" leaves torch's flags untouched."""
    if mode == "fp32":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif mode in ("tf32", "fp16"):
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif mode != "default":
        raise ValueError(f"unknown precision mode {mode!r}, expected one of {MODES}")


def is_half(mode: str | None) -> bool:
    """Whether `mode` computes the network in float16."""
    return mode == "fp16"


def describe_precision() -> str:
    return (
        f"matmul={torch.get_float32_matmul_precision()} "
        f"cuda.matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
        f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}"
    )
