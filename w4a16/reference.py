"""PyTorch reference for contiguous, K-packed INT4 weights."""

import torch
from torch import Tensor


def pack_reference(codes: Tensor) -> Tensor:
    """Pack uint8 codes [N, K] into int32 words [K/8, N] independently of Triton."""
    shifts = 4 * torch.arange(8, device=codes.device)
    words = (codes.unflatten(1, (-1, 8)).long() << shifts).sum(dim=-1)
    return words.to(torch.int32).T.contiguous()


def unpack_codes(packed: Tensor) -> Tensor:
    """Unpack int32 [K/8, N] to contiguous uint8 codes [N, K].

    Each int32 contains eight consecutive K codes, with the first in the
    least significant four bits. The output stays on the input device.
    """
    # Each step of four bits selects the next INT4 code. 0xF keeps just that code.
    shifts = 4 * torch.arange(8, dtype=torch.int32, device=packed.device)
    codes = (packed[:, None, :] >> shifts[None, :, None]) & 0xF
    return codes.to(torch.uint8).flatten(0, 1).T.contiguous()


def dequantize_weight(
    packed: Tensor, scales: Tensor, zeros: int | Tensor, group_size: int
) -> Tensor:
    """Dequantize to contiguous weights [N, K] in scales.dtype.

    Scales and tensor zero points are [K/G, N]. Round code minus zero point
    to scales.dtype before multiplying by the scale.
    """
    codes = unpack_codes(packed).unflatten(1, (-1, group_size))
    if isinstance(zeros, Tensor):
        zeros = zeros if zeros.dtype == torch.float64 else zeros.float()
        difference = codes - zeros.T.unsqueeze(-1)
    else:
        difference = codes.long() - zeros

    # Widen reduced-precision multiplication while keeping float64 precise.
    work_scales = scales if scales.dtype == torch.float64 else scales.float()
    rounded = difference.to(scales.dtype).to(work_scales.dtype)
    weights = rounded * work_scales.T.unsqueeze(-1)
    return weights.flatten(1).to(scales.dtype).contiguous()
