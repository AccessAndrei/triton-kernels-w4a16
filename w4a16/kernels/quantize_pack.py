"""Shared packing for methods that have already selected INT4 codes.

The packing loop is the one from quantize_pack_w4_kernel in awq_w4a16_llama1b_t4.ipynb, split out so that every
method can pack codes it selected itself.
"""

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only checkout: the package still imports, packing raises
    triton = tl = None


if triton is not None:

    @triton.jit
    def pack_codes_kernel(
        codes_ptr, packed_ptr, N, K,
        BLOCK_N: tl.constexpr, BLOCK_J: tl.constexpr,
    ):
        """codes[N, K] uint8 -> packed[K//8, N] int32.
        Word j of column n holds codes[n, 8j..8j+7], code i in bits 4i..4i+3."""
        pid_n = tl.program_id(0)
        pid_j = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
        mask = (offs_n[:, None] < N) & (offs_j[None, :] < K // 8)
        row_ptr = codes_ptr + offs_n[:, None] * K

        packed = tl.zeros((BLOCK_N, BLOCK_J), dtype=tl.int32)
        for i in tl.static_range(8):
            q = tl.load(row_ptr + offs_j[None, :] * 8 + i, mask=mask, other=0).to(tl.int32)
            packed = packed | ((q & 0xF) << (4 * i))
        tl.store(packed_ptr + offs_j[None, :] * N + offs_n[:, None], packed, mask=mask)


def pack_codes(codes: Tensor) -> Tensor:
    """Pack contiguous CUDA uint8 [N, K] codes in 0..15 to contiguous int32 [K/8, N].

    K must be divisible by 8. Each word stores eight consecutive K codes,
    with the first code in the lowest four bits.
    """
    if triton is None:
        raise RuntimeError("pack_codes needs Triton and a CUDA GPU")
    if codes.dim() != 2 or codes.dtype != torch.uint8 or not codes.is_cuda:
        raise ValueError(
            f"pack_codes expects CUDA uint8 [N, K] codes, got {codes.dtype} {tuple(codes.shape)} on {codes.device}"
        )
    n, k = codes.shape
    if k % 8:
        raise ValueError(f"K={k} must be divisible by 8")
    codes = codes.contiguous()
    packed = torch.empty((k // 8, n), dtype=torch.int32, device=codes.device)
    if packed.numel() == 0:
        return packed
    block_n, block_j = 32, 32
    grid = (triton.cdiv(n, block_n), triton.cdiv(k // 8, block_j))
    pack_codes_kernel[grid](codes, packed, n, k, BLOCK_N=block_n, BLOCK_J=block_j, num_warps=4)
    return packed
