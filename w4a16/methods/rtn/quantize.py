"""Quantize Llama projection weights in groups along the input dimension K."""

import torch
import triton
import triton.language as tl
from torch import Tensor, nn, no_grad
from triton.language.extra import libdevice

from w4a16.kernels import weight_shape
from w4a16.linear import W4Linear
from w4a16.llama import llama_projection_paths
from w4a16.methods.awq.quantize import replace_projections_asymmetric


@triton.jit
def quantize_pack_symmetric_kernel(
    w_ptr, qw_ptr, s_ptr,
    N, stride_wn, stride_wk,
    GROUP: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Quantize one group of input channels for up to BLOCK_N output rows."""
    pid_n = tl.program_id(0)
    g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    row_ptr = w_ptr + offs_n[:, None] * stride_wn

    offs_k = g * GROUP + tl.arange(0, GROUP)
    w = tl.load(row_ptr + offs_k[None, :] * stride_wk, mask=mask_n[:, None], other=0.0).to(tl.float32)
    absmax = tl.max(tl.abs(w), axis=1)
    scale = tl.div_rn(absmax, 7.0)
    scale = tl.minimum(tl.maximum(scale, 5.9604644775390625e-08), 9352.0)  # [2**-24, 9352]
    scale = tl.where(absmax == 0.0, 1.0, scale).to(tl.float16)  # Use scale 1 for all-zero groups.
    tl.store(s_ptr + g * N + offs_n, scale, mask=mask_n)
    # Quantize against the stored FP16 scale, including its rounding error.
    scale = scale.to(tl.float32)

    # Pack the first code of each word into its least significant four bits.
    offs_j = tl.arange(0, GROUP // 8)
    packed = tl.zeros((BLOCK_N, GROUP // 8), dtype=tl.int32)
    for i in tl.static_range(8):
        kk = g * GROUP + offs_j * 8 + i
        wi = tl.load(row_ptr + kk[None, :] * stride_wk, mask=mask_n[:, None], other=0.0).to(tl.float32)
        qf = tl.div_rn(wi, scale[:, None])
        # Round ties to even, then shift the signed range [-7, 7] to codes [1, 15].
        q = tl.minimum(tl.maximum(libdevice.nearbyint(qf), -7.0), 7.0) + 8.0
        packed = packed | (q.to(tl.int32) << (4 * i))
    rows = g * (GROUP // 8) + offs_j
    tl.store(qw_ptr + rows[None, :] * N + offs_n[:, None], packed, mask=mask_n[:, None])


def quantize_pack_symmetric(weight: Tensor, group_size: int) -> tuple[Tensor, Tensor, int]:
    """Quantize CUDA FP16 or FP32 weights [N, K] in symmetric groups along K.

    G must be a power of two >= 8 that divides K. Store absmax / 7 in FP16,
    clamped to [2**-24, 9352], with scale 1 for all-zero groups. Divide by the
    stored scale in FP32, round ties to even and clamp to [-7, 7].

    Return packed int32 codes [K/8, N], FP16 scales [K/G, N] and zero point 8.
    """
    n, k = weight_shape(weight, group_size)
    packed = torch.empty((k // 8, n), dtype=torch.int32, device=weight.device)
    scales = torch.empty((k // group_size, n), dtype=torch.float16, device=weight.device)
    if n and k:
        block_n = 32
        grid = (triton.cdiv(n, block_n), k // group_size)
        quantize_pack_symmetric_kernel[grid](
            weight, packed, scales, n, weight.stride(0), weight.stride(1),
            GROUP=group_size, BLOCK_N=block_n, num_warps=4,
        )
    return packed, scales, 8


@no_grad()
def quantize_model(model: nn.Module, *, group_size: int) -> None:
    """Pack all symmetric RTN weights before replacing any Llama projection."""
    replacements: dict[str, W4Linear] = {}
    for path in llama_projection_paths(model):
        linear = model.get_submodule(path)
        packed, scales, zeros = quantize_pack_symmetric(linear.weight, group_size)
        replacements[path] = W4Linear(
            packed, scales, zeros, group_size, bias=linear.bias
        ).train(linear.training)

    for path, replacement in replacements.items():
        model.set_submodule(path, replacement)


def quantize_model_asymmetric(model: nn.Module, *, group_size: int) -> None:
    """Replace Llama projections using asymmetric RTN on their original weights."""
    replace_projections_asymmetric(model, group_size)
