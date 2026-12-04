"""Time prepared projections on one CUDA FP16 input and check W4A16 against F.linear."""

from collections.abc import Callable, Mapping
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .timing import CudaLatency, time_cuda, time_host


class GemmTiming(NamedTuple):
    latency: CudaLatency  # GPU time from do_bench, L2 flushed before every run
    host_us: float  # wall clock per call of back-to-back calls, launch overhead included


@torch.inference_mode()
def kernel_error(operation: Callable[[Tensor], Tensor], x: Tensor, weight: Tensor) -> tuple[float, float]:
    """Max abs and relative L2 error of operation(x) against F.linear with [N, K] weight.

    Supply independently dequantized FP16 weights for W4A16. A first call also
    compiles and autotunes the kernel, so run this before timing.
    """
    with torch.cuda.device_of(x):
        expected = F.linear(x, weight).float()
        error = operation(x).float() - expected
        return error.abs().max().item(), (error.norm() / expected.norm().clamp_min(1e-12)).item()


def time_interleaved(
    operations: Mapping[str, Callable[[], object]], *, device: torch.device, repeats: int
) -> dict[str, list[GemmTiming]]:
    """Time every prepared operation once per repeat, alternating them.

    Drifts of clocks and temperature then hit all operations alike. The
    operations must leave their inputs intact.
    """
    timings: dict[str, list[GemmTiming]] = {name: [] for name in operations}
    for _ in range(repeats):
        for name, operation in operations.items():
            latency = time_cuda(operation, device=device)
            timings[name].append(GemmTiming(latency, time_host(operation, device=device)))
    return timings
