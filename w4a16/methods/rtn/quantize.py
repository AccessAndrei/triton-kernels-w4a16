"""Round-to-nearest quantization for the shared INT4 layout.

Symmetric RTN (method "rtn"): the Triton kernel follows quantize_pack_w4_kernel from awq_w4a16_llama1b_t4.ipynb (one
program = BLOCK_N rows x one group, IEEE division, packing loop over the eight nibbles) but uses the symmetric grid of
this repository instead of the notebook's asymmetric min/max grid: scale = absmax / 7, signed codes in [-7, 7] rounded
half to even, offset 8.

Asymmetric RTN (method "rtn_asym"): min/max groups with a uint8 zero point, i.e. AWQ's fused quantize+pack kernel
applied to the original weights, without activation-aware scaling and without clipping.
"""

import torch
from torch import Tensor, nn, no_grad

from w4a16.linear import W4Linear
from w4a16.llama import llama_projection_paths

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only checkout: the package still imports, quantization raises
    triton = tl = None
else:
    try:
        from triton.language.extra import libdevice
    except ImportError:  # Triton builds without the backend-dispatching module
        from triton.language.extra.cuda import libdevice


if triton is not None:

    @triton.jit
    def quantize_pack_symmetric_kernel(
        w_ptr, qw_ptr, s_ptr,
        N, stride_wn, stride_wk,
        GROUP: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """One program = BLOCK_N rows of W x one quantization group (GROUP consecutive input channels).
        W[N, K] -> qweight[K//8, N] int32 (signed code + 8), scales[K//G, N] fp16."""
        pid_n = tl.program_id(0)
        g = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ptr = w_ptr + offs_n[:, None] * stride_wn

        # --- group statistics -> scale ---
        offs_k = g * GROUP + tl.arange(0, GROUP)
        w = tl.load(row_ptr + offs_k[None, :] * stride_wk, mask=mask_n[:, None], other=0.0).to(tl.float32)
        absmax = tl.max(tl.abs(w), axis=1)
        scale = tl.div_rn(absmax, tl.zeros_like(absmax) + 7.0)  # IEEE division, as in torch
        scale = tl.minimum(tl.maximum(scale, 5.9604644775390625e-08), 9352.0)  # [2**-24, 9352]
        scale = tl.where(absmax == 0.0, 1.0, scale).to(tl.float16)  # all-zero group -> scale 1
        tl.store(s_ptr + g * N + offs_n, scale, mask=mask_n)
        scale = scale.to(tl.float32)  # exactly the value that is stored

        # --- quantize + pack: word j of the group holds k = 8j..8j+7, nibble i at bits 4i..4i+3 ---
        offs_j = tl.arange(0, GROUP // 8)
        packed = tl.zeros((BLOCK_N, GROUP // 8), dtype=tl.int32)
        for i in tl.static_range(8):
            kk = g * GROUP + offs_j * 8 + i
            wi = tl.load(row_ptr + kk[None, :] * stride_wk, mask=mask_n[:, None], other=0.0).to(tl.float32)
            qf = tl.div_rn(wi, scale[:, None] + tl.zeros_like(wi))
            # round half to even (as torch.round), clamp to [-7, 7], then the offset 8 -> codes 1..15
            q = tl.minimum(tl.maximum(libdevice.nearbyint(qf), -7.0), 7.0) + 8.0
            packed = packed | (q.to(tl.int32) << (4 * i))
        rows = g * (GROUP // 8) + offs_j
        tl.store(qw_ptr + rows[None, :] * N + offs_n[:, None], packed, mask=mask_n[:, None])


def quantize_pack_symmetric(
    weight: Tensor, group_size: int
) -> tuple[Tensor, Tensor, int]:
    """Quantize a contiguous CUDA FP16 weight [N, K] in symmetric groups along K.

    G divides K, and K must be divisible by 8. For each nonzero group,
    store absmax/7 as an FP16 scale, bounded to [2**-24, 9352] so both the
    scale and the reconstructed weights fit in FP16. Divide by the stored
    scale in FP32, round ties to even, and clamp signed codes to [-7, 7].
    Use scale 1 and signed code 0 for an all-zero group.

    Add 8 to the signed codes and use the layout in kernels/quantize_pack.py.
    Return contiguous packed int32 [K/8, N], contiguous FP16 scales [K/G, N],
    and the Python scalar offset 8.
    """
    if triton is None:
        raise RuntimeError("quantize_pack_symmetric needs Triton and a CUDA GPU")
    if weight.dim() != 2 or not weight.is_cuda or weight.dtype not in (torch.float16, torch.float32):
        raise ValueError(
            f"expected a CUDA FP16 weight [N, K], got {weight.dtype} {tuple(weight.shape)} on {weight.device}"
        )
    n, k = weight.shape
    if group_size < 8 or group_size & (group_size - 1) or k % group_size:
        raise ValueError(f"group_size={group_size} must be a power of two >= 8 that divides K={k}")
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
    """Prepare symmetric RTN weights and replace the Llama projections in place."""
    replacements: dict[str, W4Linear] = {}
    for path in llama_projection_paths(model):
        linear = model.get_submodule(path)
        packed, scales, zeros = quantize_pack_symmetric(linear.weight, group_size)
        replacements[path] = W4Linear(
            packed, scales, zeros, group_size, bias=linear.bias
        ).train(linear.training)

    for path, replacement in replacements.items():
        model.set_submodule(path, replacement)


@no_grad()
def quantize_model_asymmetric(model: nn.Module, *, group_size: int) -> None:
    """Prepare asymmetric RTN weights and replace the Llama projections in place.

    Reuses AWQ's quantize_pack_asymmetric kernel (scale = (max - min) / 15 over a range that contains 0, zero point
    uint8 [K/G, N]), so the stored buffers are exactly what AWQ would store with all scales 1 and no clipping."""
    from w4a16.methods.awq.quantize import replace_projections_asymmetric  # imports Triton unconditionally

    replace_projections_asymmetric(model, group_size)
