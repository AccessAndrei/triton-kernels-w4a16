"""Benchmark a prepared projection on one CUDA FP16 input."""

from collections.abc import Callable, Mapping
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .timing import CudaLatency, time_cuda


class Fp16Benchmark(NamedTuple):
    latency: CudaLatency
    max_abs_error: float
    relative_l2_error: float


@torch.inference_mode()
def benchmark_gemm(
    operation: Callable[[Tensor], Tensor], x: Tensor, weight: Tensor
) -> Fp16Benchmark:
    """Measure a bias-free call on x against F.linear with [N, K] weight.

    Supply independently dequantized FP16 weights for W4A16. Prepare all
    backend state before calling. The operation must leave x unchanged.
    """
    with torch.cuda.device_of(x):
        expected = F.linear(x, weight).float()
        error = operation(x).float() - expected
        max_abs = error.abs().max().item()
        relative_l2 = (error.norm() / expected.norm().clamp_min(1e-12)).item()
        del expected, error
    latency = time_cuda(lambda: operation(x), device=x.device)
    return Fp16Benchmark(latency, max_abs, relative_l2)


def compare_gemm(
    x: Tensor,
    dense_weight: Tensor,
    dequantized_weight: Tensor,
    w4_layers: Mapping[str, Callable[[Tensor], Tensor]],
) -> tuple[Fp16Benchmark, dict[str, Fp16Benchmark]]:
    """Time dense F.linear on W16 and report each W4 callable's error against W_hat."""
    dense_latency = time_cuda(lambda: F.linear(x, dense_weight), device=x.device)
    dense = Fp16Benchmark(dense_latency, 0.0, 0.0)
    w4 = {
        name: benchmark_gemm(layer, x, dequantized_weight)
        for name, layer in w4_layers.items()
    }
    return dense, w4
