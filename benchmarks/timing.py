"""Time a single CUDA operation with Triton."""

from collections.abc import Callable
from typing import NamedTuple

import torch


class CudaLatency(NamedTuple):
    p50_us: float
    p90_us: float


@torch.inference_mode()
def time_cuda(operation: Callable[[], object], *, device: torch.device) -> CudaLatency:
    """Time a prepared eager call with Triton 3.2.0's cache eviction policy.

    The operation must leave its input intact and run on or join the current
    CUDA stream. Triton takes warmup and repetition budgets in milliseconds.
    """
    with torch.cuda.device(device):
        from triton.testing import do_bench

        p50_ms, p90_ms = do_bench(operation, warmup=25, rep=100, quantiles=[0.5, 0.9])
    return CudaLatency(p50_us=p50_ms * 1000, p90_us=p90_ms * 1000)
