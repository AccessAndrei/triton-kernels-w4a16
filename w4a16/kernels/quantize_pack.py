"""Pack eight consecutive INT4 codes along K into each int32 word."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def pack_codes_kernel(
    codes_ptr, packed_ptr, N, K,
    BLOCK_N: tl.constexpr, BLOCK_J: tl.constexpr,
):
    """Write a tile of packed words with output channels contiguous in memory."""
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
    """Pack CUDA uint8 codes [N, K] in 0..15 into contiguous int32 words [K/8, N].

    K must be divisible by 8. Each word stores eight consecutive K codes,
    with the first code in the lowest four bits.
    """
    if codes.dim() != 2 or codes.dtype != torch.uint8 or not codes.is_cuda:
        raise ValueError(
            f"pack_codes expects CUDA uint8 [N, K] codes, got {codes.dtype} {tuple(codes.shape)} on {codes.device}"
        )
    n, k = codes.shape
    if k % 8:
        raise ValueError(f"K={k} must be divisible by 8")
    codes = codes.contiguous()
    packed = torch.empty((k // 8, n), dtype=torch.int32, device=codes.device)
    if n and k:
        block_n, block_j = 32, 32
        grid = (triton.cdiv(n, block_n), triton.cdiv(k // 8, block_j))
        pack_codes_kernel[grid](codes, packed, n, k, BLOCK_N=block_n, BLOCK_J=block_j, num_warps=4)
    return packed
