"""Launcher for a single Triton W4A16 matrix multiplication."""

from torch import Tensor


def linear_w4a16(
    x2d: Tensor,
    packed: Tensor,
    scales: Tensor,
    zeros: int | Tensor,
    group_size: int,
) -> Tensor:
    """Multiply x2d [M, K] by the transpose of the quantized weight [N, K].

    All tensors are contiguous on the same CUDA device. Activations and
    scales are FP16. K is divisible by 8 and group_size G. M includes 1 for
    decode and may end in a partial tile.

    Code (n, k) is (packed[k // 8, n] >> (4 * (k % 8))) & 0xF, with packed
    int32 [K/8, N]. Use scales[k // G, n] and either the scalar zero (8 for
    symmetric RTN) or zeros[k // G, n] from an integer [K/G, N] tensor (uint8
    in the team's AWQ). Widen before subtracting and round before multiplying:
    W[n, k] = fp16(fp16(code - zero) * scale).

    Accumulate the dot product in FP32 and return FP16 [M, N]. W4Linear
    handles bias.
    """
    raise NotImplementedError("The Triton W4A16 GEMM kernel is not implemented yet")
