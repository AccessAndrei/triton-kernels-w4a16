"""Shared packing for methods that have already selected INT4 codes."""

from torch import Tensor


def pack_codes(codes: Tensor) -> Tensor:
    """Pack contiguous CUDA uint8 [N, K] codes in 0..15 to contiguous int32 [K/8, N].

    K must be divisible by 8. Each word stores eight consecutive K codes,
    with the first code in the lowest four bits.
    """
    raise NotImplementedError("The Triton INT4 packing kernel is not implemented yet")
