"""Check packed weights and compare FP16 with W4A16 on CUDA."""

import argparse
import json
import sys
from importlib.metadata import version
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from benchmarks.gemm import compare_gemm
from w4a16.linear import W4Linear
from w4a16.reference import dequantize_weight

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"
MODEL_REVISION = "0430e7102ae7f4fad2b056a4d5064abd985588fc"
WIKITEXT_ID = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
MODES = ("course", "gemm")
GROUP_SIZE = 128
PROMPT_TOKENS = 128
GEMM_ROWS = (128, 512, 2048)
# One first-block projection per distinct [N, K] in Llama-3.2-1B.
PROJECTIONS = {
    "self_attn.q_proj": (2048, 2048),
    "self_attn.k_proj": (512, 2048),
    "mlp.gate_proj": (8192, 2048),
    "mlp.down_proj": (2048, 8192),
}


def _wikitext_ids(tokenizer: "PreTrainedTokenizerBase", split: str) -> Tensor:
    from datasets import load_dataset

    data = load_dataset(WIKITEXT_ID, WIKITEXT_CONFIG, split=split, revision=WIKITEXT_REVISION)
    return tokenizer(
        "\n\n".join(data["text"]), add_special_tokens=False, return_tensors="pt", verbose=False
    ).input_ids


def _calibration_ids(train_ids: Tensor) -> Tensor:
    tokens = train_ids[0]
    length = 512
    rng = torch.Generator().manual_seed(0)
    starts = torch.randint(tokens.numel() - length + 1, (128,), generator=rng)
    return torch.stack([tokens[start : start + length] for start in starts.tolist()])


def _weight_bytes(module: nn.Module) -> int:
    """Count persistent tensor storage, including a tied embedding only once."""
    storages: dict[tuple[torch.device, int], int] = {}
    for value in module.state_dict().values():
        if isinstance(value, Tensor):
            storage = value.untyped_storage()
            storages[value.device, storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def _projection_storage(weight: Tensor, layer: W4Linear) -> dict[str, int | float]:
    dense_bytes = weight.nbytes
    packed_bytes = layer.packed.nbytes
    w4_bytes = _weight_bytes(layer)
    return {
        "dense_weight_bytes": dense_bytes,
        "packed_weight_bytes": packed_bytes,
        "scales_bytes": layer.scales.nbytes,
        "zero_points_bytes": layer.zeros.nbytes if isinstance(layer.zeros, Tensor) else 0,
        "w4a16_weight_bytes": w4_bytes,
        "packed_compression_vs_fp16": dense_bytes / packed_bytes,
        "w4a16_compression_vs_fp16": dense_bytes / w4_bytes,
    }


@torch.inference_mode()
def _measure_projection(
    name: str, weight: Tensor, layer: W4Linear, *, w_hat: Tensor
) -> dict[str, object]:
    n, k = weight.shape
    rng = torch.Generator(device=weight.device).manual_seed(0)
    cases = []
    for m in GEMM_ROWS:
        x = torch.randn((m, k), device=weight.device, dtype=torch.float16, generator=rng)
        dense, candidates = compare_gemm(x, weight, w_hat, {"w4a16": layer})
        w4 = candidates["w4a16"]
        cases.append({
            "m": m,
            "dense_latency": dense.latency._asdict(),
            "w4a16_latency": w4.latency._asdict(),
            "speedup_vs_dense": dense.latency.p50_us / w4.latency.p50_us,
            "w4a16_max_abs_error": w4.max_abs_error,
            "w4a16_relative_l2_error": w4.relative_l2_error,
        })
    return {
        "projection": name,
        "n": n,
        "k": k,
        **_projection_storage(weight, layer),
        "cases": cases,
    }


def _measure_model(model: nn.Module, test_ids: Tensor) -> dict[str, object]:
    from benchmarks.model import benchmark_generation, evaluate_perplexity

    return {
        "weight_bytes": _weight_bytes(model),
        "generation": benchmark_generation(model, test_ids[:, :PROMPT_TOKENS]),
        "wikitext2_perplexity": evaluate_perplexity(model, test_ids)._asdict(),
    }


def _runtime_metadata() -> dict[str, object]:
    return {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "triton": version("triton"),
    }


@torch.inference_mode()
def run_gemm() -> dict[str, object]:
    print("Measuring synthetic projection GEMMs", file=sys.stderr, flush=True)
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(0)
    gemm = []
    for name, (n, k) in PROJECTIONS.items():
        # Every int32 bit pattern represents eight valid INT4 codes.
        packed = torch.randint(
            -(1 << 31), 1 << 31, (k // 8, n), dtype=torch.int32, device=device, generator=rng
        )
        scales = torch.empty((k // GROUP_SIZE, n), dtype=torch.float16, device=device)
        scales.uniform_(0.005, 0.02, generator=rng)
        layer = W4Linear(packed, scales, 8, GROUP_SIZE)
        weight = dequantize_weight(packed, scales, layer.zeros, GROUP_SIZE)
        gemm.append(_measure_projection(name, weight, layer, w_hat=weight))
    return {
        "mode": "gemm",
        "weight_source": "synthetic",
        "group_size": GROUP_SIZE,
        "activation_dtype": "float16",
        **_runtime_metadata(),
        "gemm": gemm,
    }


def run(method: str) -> dict[str, object]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from w4a16.methods import quantize_model

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).cuda().eval()
    model.tie_weights()

    test_ids = _wikitext_ids(tokenizer, "test").cuda()
    print("Measuring dense FP16 model", file=sys.stderr, flush=True)
    model_metrics = {"dense": _measure_model(model, test_ids)}

    # Calibrated methods can modify the original weights in place.
    dense_weights = {
        name: model.get_submodule(f"model.layers.0.{name}").weight.detach().clone()
        for name in PROJECTIONS
    }

    print(f"Preparing {method.upper()} weights", file=sys.stderr, flush=True)
    calibration_ids = None if method == "rtn" else _calibration_ids(_wikitext_ids(tokenizer, "train"))
    quantize_model(model, method=method, group_size=GROUP_SIZE, calibration_ids=calibration_ids)
    model.eval()

    print("Measuring projection GEMMs", file=sys.stderr, flush=True)
    gemm = []
    with torch.inference_mode():
        for name in PROJECTIONS:
            layer = model.get_submodule(f"model.layers.0.{name}")
            gemm.append(_measure_projection(
                name,
                dense_weights.pop(name),
                layer,
                w_hat=dequantize_weight(layer.packed, layer.scales, layer.zeros, layer.group_size),
            ))

    print("Measuring W4A16 model", file=sys.stderr, flush=True)
    model_metrics["w4a16"] = _measure_model(model, test_ids)
    return {
        "mode": "course",
        "method": method,
        "group_size": GROUP_SIZE,
        "activation_dtype": "float16",
        "quantized_projections": sum(isinstance(layer, W4Linear) for layer in model.modules()),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "wikitext_revision": WIKITEXT_REVISION,
        **_runtime_metadata(),
        "transformers": version("transformers"),
        "gemm": gemm,
        "model": model_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=MODES, default="course",
        help="Full Llama benchmark (default) or GEMM with synthetic weights.",
    )
    parser.add_argument(
        "--method", help="Quantization method for the full Llama benchmark (rtn, awq)."
    )
    args = parser.parse_args()
    if args.mode == "course":
        if args.method is None:
            parser.error("--method is required in course mode")

        from w4a16.methods import METHODS

        if args.method not in METHODS:
            parser.error(f"invalid --method {args.method!r}, choose from {', '.join(METHODS)}")
    elif args.method is not None:
        parser.error("--method is only valid in course mode")
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA is required. In Colab, select a T4 GPU runtime.\n")
    result = run(args.method) if args.mode == "course" else run_gemm()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
