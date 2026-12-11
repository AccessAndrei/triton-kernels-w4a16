"""Shared input constraints for INT4 packing and matrix multiplication."""

import torch
from torch import Tensor


def validate_group_size(k: int, group_size: int) -> None:
    """Each group must contain whole INT4 words and fit the unmasked K axis."""
    if group_size < 8 or group_size & (group_size - 1) or k % group_size:
        raise ValueError(f"group_size={group_size} must be a power of two >= 8 that divides K={k}")


def weight_shape(weight: Tensor, group_size: int) -> tuple[int, int]:
    """Check the input shared by the symmetric and asymmetric packing kernels."""
    if weight.dim() != 2 or not weight.is_cuda or weight.dtype not in (torch.float16, torch.float32):
        raise ValueError(
            f"expected a CUDA FP16/FP32 weight [N, K], got {weight.dtype} {tuple(weight.shape)} on {weight.device}"
        )
    n, k = weight.shape
    validate_group_size(k, group_size)
    if n and k and (n - 1) * weight.stride(0) + (k - 1) * weight.stride(1) >= 2**31:
        raise ValueError(f"weight {tuple(weight.shape)} with strides {weight.stride()} needs 64-bit offsets")
    return n, k
