"""Measure generation speed and perplexity of an already loaded causal LM."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Perplexity(NamedTuple):
    sum_nll: float
    n_targets: int
    ppl: float


def _time_generation(
    model: nn.Module, prompt_ids: Tensor, new_tokens: int
) -> tuple[float, float, float]:
    """Time one greedy request from a ready CUDA prompt to the last token."""
    from transformers import DynamicCache

    with torch.cuda.device(prompt_ids.device):
        cache = DynamicCache(config=model.config)
        input_ids = prompt_ids
        start, first, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        for step in range(new_tokens):
            output = model(
                input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            input_ids = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            cache = output.past_key_values
            if step == 0:
                first.record()
        end.record()
        end.synchronize()
        return start.elapsed_time(first), first.elapsed_time(end), start.elapsed_time(end)


@torch.inference_mode()
def benchmark_generation(
    model: nn.Module,
    prompt_ids: Tensor,
    *,
    new_tokens: int = 128,
    warmup: int = 5,
    repeats: int = 20,
) -> dict[str, float]:
    """Measure an eval-mode HF Llama on one unpadded CUDA prompt [1, P].

    The prefill emits the first token. The remaining tokens reuse the KV cache.
    All rates are medians of per-request tokens/second. Use at least two
    new tokens and one timed request.
    """
    for _ in range(warmup):
        _time_generation(model, prompt_ids, new_tokens)
    samples = [_time_generation(model, prompt_ids, new_tokens) for _ in range(repeats)]
    ttft, decode, e2e = torch.tensor(samples, device="cpu", dtype=torch.float64).T
    tpot = decode / (new_tokens - 1)

    metrics = {}
    for name, times in (("ttft", ttft), ("tpot", tpot), ("e2e", e2e)):
        metrics[f"{name}_ms_p50"] = torch.quantile(times, 0.5).item()
        metrics[f"{name}_ms_p90"] = torch.quantile(times, 0.9).item()
    metrics["prefill_tokens_per_s"] = torch.quantile(1000 * prompt_ids.size(1) / ttft, 0.5).item()
    metrics["decode_tokens_per_s"] = torch.quantile(1000 / tpot, 0.5).item()
    metrics["output_tokens_per_s"] = torch.quantile(1000 * new_tokens / e2e, 0.5).item()
    return metrics


@torch.inference_mode()
def evaluate_perplexity(model: nn.Module, input_ids: Tensor) -> Perplexity:
    """Score each causal target once with a 2048-token window and stride 512.

    Supply one torch.long sequence [1, T] with T >= 2 on the model's input
    device. Set the causal LM to eval mode and use its full per-token logits.
    """
    window_size = 2048
    stride = 512
    overlap = window_size - stride
    n_input_tokens = input_ids.size(1)
    sum_nll = 0.0
    for start in range(0, n_input_tokens, stride):
        end = min(start + window_size, n_input_tokens)
        window_ids = input_ids[:, start:end]
        logits = model(input_ids=window_ids, use_cache=False).logits

        # The first window has no prediction for token 0. Later windows skip
        # the overlap, whose targets have already been scored.
        first_target = overlap if start else 1
        target_ids = window_ids[0, first_target:]
        prediction_logits = logits[0, first_target - 1 : -1].float()
        sum_nll += F.cross_entropy(prediction_logits, target_ids, reduction="sum").item()
        # Release the vocab-sized tensors before the next forward pass.
        del logits, prediction_logits

        if end == n_input_tokens:
            break

    n_targets = n_input_tokens - 1
    return Perplexity(sum_nll, n_targets, math.exp(sum_nll / n_targets))
