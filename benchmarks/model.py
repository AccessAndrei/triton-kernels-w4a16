"""Load Llama and WikiText-2, measure generation speed and perplexity."""

import gc
import math
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"
MODEL_REVISION = "0430e7102ae7f4fad2b056a4d5064abd985588fc"
WIKITEXT_ID = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
PROMPT_TOKENS = 128
PERPLEXITY_WINDOW = 2048
CALIBRATION = {
    "dataset": WIKITEXT_ID,
    "config": WIKITEXT_CONFIG,
    "split": "train",
    "samples": 128,
    "tokens": 512,
    "seed": 0,
}


def load_llama() -> tuple[nn.Module, "PreTrainedTokenizerBase"]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).cuda().eval()
    model.tie_weights()
    return model, tokenizer


def wikitext_ids(tokenizer: "PreTrainedTokenizerBase", split: str) -> Tensor:
    from datasets import load_dataset

    data = load_dataset(WIKITEXT_ID, WIKITEXT_CONFIG, split=split, revision=WIKITEXT_REVISION)
    return tokenizer(
        "\n\n".join(data["text"]), add_special_tokens=False, return_tensors="pt", verbose=False
    ).input_ids


def calibration_ids(tokenizer: "PreTrainedTokenizerBase") -> Tensor:
    """Sample WikiText-2 train windows with replacement using a local RNG."""
    tokens = wikitext_ids(tokenizer, CALIBRATION["split"])[0]
    windows = tokens.unfold(0, CALIBRATION["tokens"], 1)
    rng = torch.Generator().manual_seed(CALIBRATION["seed"])
    starts = torch.randint(windows.size(0), (CALIBRATION["samples"],), generator=rng)
    return windows[starts]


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
) -> dict[str, float | int]:
    """Measure an eval-mode HF Llama on one unpadded CUDA prompt [1, P].

    The prefill emits the first token. The remaining tokens reuse the KV cache.
    All rates are medians of per-request tokens/second. Use at least two
    new tokens and one timed request.

    The *_bytes keys cover the timed requests only: the warmup, which also
    runs kernel autotuning and tuning, ends with an emptied allocator cache
    and reset peak statistics.
    """
    for _ in range(warmup):
        _time_generation(model, prompt_ids, new_tokens)
    device = prompt_ids.device
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before = torch.cuda.memory_allocated(device)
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
    metrics["allocated_before_bytes"] = allocated_before
    metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    metrics["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    return metrics


@torch.inference_mode()
def evaluate_perplexity(model: nn.Module, input_ids: Tensor) -> Perplexity:
    """Score each causal target once with a 2048-token window and stride 512.

    Supply one torch.long sequence [1, T] with T >= 2 on the model's input
    device. Set the causal LM to eval mode and use its full per-token logits.
    """
    stride = 512
    overlap = PERPLEXITY_WINDOW - stride
    n_input_tokens = input_ids.size(1)
    sum_nll = 0.0
    for start in range(0, n_input_tokens, stride):
        end = min(start + PERPLEXITY_WINDOW, n_input_tokens)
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
