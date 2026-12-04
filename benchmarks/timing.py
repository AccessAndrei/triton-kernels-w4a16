"""Time a single CUDA operation: GPU time with Triton, host-inclusive wall clock."""

import statistics
import time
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


@torch.inference_mode()
def time_host(
    operation: Callable[[], object], *, device: torch.device, budget_ms: float = 100.0, rounds: int = 5
) -> float:
    """Wall-clock µs per call of back-to-back calls, median over rounds.

    Each round issues the calls with no events and no L2 flush and synchronizes
    once at the end, so a call costs max(host launch overhead, GPU time with a
    warm L2). do_bench hides the launch overhead: while the GPU clears L2
    before a run, the CPU has already queued the call.
    """
    with torch.cuda.device(device):
        operation()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            operation()
        torch.cuda.synchronize()
        per_call = (time.perf_counter() - start) / 10
        iters = max(10, min(10_000, round(budget_ms / 1000 / rounds / max(per_call, 1e-7))))
        per_round = []
        for _ in range(rounds):
            start = time.perf_counter()
            for _ in range(iters):
                operation()
            torch.cuda.synchronize()
            per_round.append((time.perf_counter() - start) / iters)
    return statistics.median(per_round) * 1e6
