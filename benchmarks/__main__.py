"""Check packed weights and compare FP16 with W4A16 on CUDA."""

import argparse
import gc
import json
import statistics
import sys
import time
from collections.abc import Callable
from importlib.metadata import version
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from benchmarks.environment import GpuStateLog, collect_environment, utc_now
from benchmarks.gemm import GemmTiming, kernel_error, time_interleaved
from benchmarks.summary import report_summary, sanitize, size_class, spread
try:
    from w4a16.kernels.gemm import tuning_report
except ImportError:  # older kernels (A/B runs against a base commit) have no report
    def tuning_report() -> dict:
        return {"available": False}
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
DENSE = "dense"  # course-mode method without quantization
DENSE_LABEL = "Dense FP16"
ZERO_POINTS = ("scalar", "grouped")
GROUP_SIZE = 128
PROMPT_TOKENS = 128
PERPLEXITY_WINDOW = 2048  # evaluate_perplexity's window: its M bucket is autotuned before measuring
ACTIVATION_TOKENS = 512  # WikiText-2 test tokens whose layer-0 inputs measure the quantization error
CALIBRATION = {"split": "train", "samples": 128, "tokens": 512, "seed": 0}
# 128, 512 and 2048 are the assignment sizes. M = 1 is decode (GEMV).
GEMM_ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 512, 2048)
KERNEL_REFERENCE = "F.linear on the dequantized FP16 weights of the same INT4 buffers"
# One first-block projection per distinct [N, K] in Llama-3.2-1B.
PROJECTIONS = {
    "self_attn.q_proj": (2048, 2048),
    "self_attn.k_proj": (512, 2048),
    "mlp.gate_proj": (8192, 2048),
    "mlp.down_proj": (2048, 8192),
}

Snapshot = Callable[[str], None]


def _no_snapshot(_label: str) -> None:
    """Default snapshot callback: record nothing."""


def _wikitext_ids(tokenizer: "PreTrainedTokenizerBase", split: str) -> Tensor:
    from datasets import load_dataset

    data = load_dataset(WIKITEXT_ID, WIKITEXT_CONFIG, split=split, revision=WIKITEXT_REVISION)
    return tokenizer(
        "\n\n".join(data["text"]), add_special_tokens=False, return_tensors="pt", verbose=False
    ).input_ids


def _calibration_ids(train_ids: Tensor) -> Tensor:
    tokens = train_ids[0]
    length = CALIBRATION["tokens"]
    rng = torch.Generator().manual_seed(CALIBRATION["seed"])
    starts = torch.randint(tokens.numel() - length + 1, (CALIBRATION["samples"],), generator=rng)
    return torch.stack([tokens[start : start + length] for start in starts.tolist()])


def _release_cuda_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _weight_breakdown(module: nn.Module) -> dict[str, int]:
    """Bytes of unique persistent tensor storages by role. A tied embedding counts once."""
    w4_prefixes = {name for name, child in module.named_modules() if isinstance(child, W4Linear)}
    w4_roles = {"packed": "packed", "scales": "scales", "zeros": "zero_points"}
    storages: dict[tuple[torch.device, int], tuple[str, int]] = {}
    for key, value in module.state_dict().items():
        if not isinstance(value, Tensor):
            continue
        prefix, _, leaf = key.rpartition(".")
        role = (w4_roles.get(leaf) if prefix in w4_prefixes else None) or ("bias" if leaf == "bias" else "other")
        storage = value.untyped_storage()
        storages.setdefault((value.device, storage.data_ptr()), (role, storage.nbytes()))
    breakdown = {f"{role}_bytes": 0 for role in ("packed", "scales", "zero_points", "bias", "other")}
    for role, nbytes in storages.values():
        breakdown[f"{role}_bytes"] += nbytes
    breakdown["total_bytes"] = sum(breakdown.values())
    return breakdown


def _weight_bytes(module: nn.Module) -> int:
    """Count persistent tensor storage, including a tied embedding only once."""
    return _weight_breakdown(module)["total_bytes"]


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


def _gemm_case(
    m: int, timings: dict[str, list[GemmTiming]], error: tuple[float, float] | None
) -> dict[str, object]:
    """One M: medians over repeats in the legacy keys, per-repeat values and their spread."""
    repeats: dict[str, list[float]] = {}
    for name, samples in timings.items():
        repeats[f"{name}_p50_us"] = [sample.latency.p50_us for sample in samples]
        repeats[f"{name}_p90_us"] = [sample.latency.p90_us for sample in samples]
        repeats[f"{name}_host_us"] = [sample.host_us for sample in samples]
    case: dict[str, object] = {"m": m, "regime": "gemv" if m == 1 else "gemm", "size_class": size_class(m)}
    for name in timings:
        case[f"{name}_latency"] = {
            "p50_us": statistics.median(repeats[f"{name}_p50_us"]),
            "p90_us": statistics.median(repeats[f"{name}_p90_us"]),
        }
    if "w4a16" in timings:
        case["speedup_vs_dense"] = case["dense_latency"]["p50_us"] / case["w4a16_latency"]["p50_us"]
        repeats["speedup_vs_dense"] = [
            dense / w4 for dense, w4 in zip(repeats["dense_p50_us"], repeats["w4a16_p50_us"])
        ]
    if error is not None:
        max_abs, relative_l2 = error
        case.update(
            w4a16_max_abs_error=max_abs,
            w4a16_relative_l2_error=relative_l2,
            kernel_error={"max_abs": max_abs, "relative_l2": relative_l2, "reference": KERNEL_REFERENCE},
        )
    for name in timings:
        case[f"{name}_host_us"] = statistics.median(repeats[f"{name}_host_us"])
    case["repeats"] = repeats
    case["stats"] = {key: spread(values) for key, values in repeats.items()}
    return case


@torch.inference_mode()
def _measure_projection(
    name: str, weight: Tensor, layer: W4Linear | None, *, w_hat: Tensor | None,
    rows: tuple[int, ...], repeats: int,
) -> dict[str, object]:
    """Time F.linear with weight and, given a W4Linear, the layer, checked against w_hat."""
    n, k = weight.shape
    entry: dict[str, object] = {"projection": name, "n": n, "k": k}
    if layer is None:
        entry["dense_weight_bytes"] = weight.nbytes
    else:
        entry["zero_point"] = "grouped" if isinstance(layer.zeros, Tensor) else "scalar"
        entry.update(_projection_storage(weight, layer))
    cases = []
    for m in rows:
        rng = torch.Generator(device=weight.device).manual_seed(m)
        x = torch.randn((m, k), device=weight.device, dtype=torch.float16, generator=rng)
        operations = {"dense": lambda: F.linear(x, weight)}
        error = None
        if layer is not None:
            error = kernel_error(layer, x, w_hat)  # also compiles and autotunes, before any timing
            operations["w4a16"] = lambda: layer(x)
        cases.append(_gemm_case(m, time_interleaved(operations, device=x.device, repeats=repeats), error))
    entry["cases"] = cases
    return entry


@torch.inference_mode()
def _layer0_inputs(model: nn.Module, input_ids: Tensor) -> dict[str, Tensor]:
    """Inputs [tokens, K] of the measured layer-0 projections, captured with forward pre-hooks."""
    inputs: dict[str, Tensor] = {}

    def capture(name: str) -> Callable[[nn.Module, tuple[Tensor, ...]], None]:
        def hook(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
            inputs[name] = args[0].reshape(-1, args[0].size(-1))
        return hook

    hooks = [
        model.get_submodule(f"model.layers.0.{name}").register_forward_pre_hook(capture(name))
        for name in PROJECTIONS
    ]
    try:
        model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    return inputs


@torch.inference_mode()
def _quantization_error(
    weight: Tensor, w_hat: Tensor, x: Tensor, input_scale: Tensor | None, output_scale: Tensor | None
) -> dict[str, float | int]:
    """Error of the quantization itself against the original FP16 weights W.

    W_eff = diag(output_scale) @ w_hat @ diag(1 / input_scale) is the FP16
    equivalent of the quantized projection (scales are 1 when absent).
    """
    w = weight.float()
    w_eff = w_hat.float()
    if output_scale is not None:
        w_eff = w_eff * output_scale.to(w_eff.device, torch.float32)[:, None]
    if input_scale is not None:
        w_eff = w_eff / input_scale.to(w_eff.device, torch.float32)[None, :]
    x = x.float()
    expected = F.linear(x, w)
    output_error = F.linear(x, w_eff) - expected
    return {
        "weight_relative_l2": ((w_eff - w).norm() / w.norm().clamp_min(1e-12)).item(),
        "output_relative_l2": (output_error.norm() / expected.norm().clamp_min(1e-12)).item(),
        "output_max_abs": output_error.abs().max().item(),
        "tokens": x.size(0),
    }


def _measure_projections(
    model: nn.Module, *, rows: tuple[int, ...], repeats: int, snapshot: Snapshot,
    dense_weights: dict[str, Tensor] | None = None, activations: dict[str, Tensor] | None = None,
    info: dict | None = None,
) -> list[dict[str, object]]:
    """GEMMs of the layer-0 projections. Without dense_weights the model is FP16 and only F.linear runs.

    Pops dense_weights and activations, so none of them stays resident afterwards.
    """
    gemm = []
    for name in PROJECTIONS:
        path = f"model.layers.0.{name}"
        module = model.get_submodule(path)
        if dense_weights is None:
            weight, layer, w_hat, quantization_error = module.weight, None, None, None
        else:
            weight, layer = dense_weights.pop(name), module
            w_hat = dequantize_weight(layer.packed, layer.scales, layer.zeros, layer.group_size)
            quantization_error = _quantization_error(
                weight, w_hat, activations.pop(name),
                (info.get("input_scales") or {}).get(path), (info.get("output_scales") or {}).get(path),
            )
        snapshot(f"gemm {name}: before")
        entry = _measure_projection(name, weight, layer, w_hat=w_hat, rows=rows, repeats=repeats)
        snapshot(f"gemm {name}: after")
        if quantization_error is not None:
            entry["quantization_error"] = quantization_error
        gemm.append(entry)
    return gemm


def _combine_rounds(rounds: list[dict[str, float]]) -> dict[str, object]:
    """Merge benchmark_generation rounds: median of timings, maximum of *_bytes, per-round values."""
    repeats = {key: [metrics[key] for metrics in rounds] for key in rounds[0]}
    combined: dict[str, object] = {
        key: max(values) if key.endswith("_bytes") else statistics.median(values)
        for key, values in repeats.items()
    }
    combined["repeats"] = repeats
    combined["stats"] = {key: spread(values) for key, values in repeats.items() if not key.endswith("_bytes")}
    return combined


def _measure_model(
    model: nn.Module, test_ids: Tensor, *, repeats: int, variant: str, snapshot: Snapshot
) -> dict[str, object]:
    from benchmarks.model import benchmark_generation, evaluate_perplexity

    device = test_ids.device
    breakdown = _weight_breakdown(model)
    _release_cuda_memory()
    resident = torch.cuda.memory_allocated(device)
    memory = {"resident_allocated_bytes": resident, "resident_reserved_bytes": torch.cuda.memory_reserved(device)}

    snapshot(f"{variant} generation: before")
    generation = _combine_rounds(
        [benchmark_generation(model, test_ids[:, :PROMPT_TOKENS]) for _ in range(repeats)]
    )
    snapshot(f"{variant} generation: after")
    memory.update(
        generation_peak_allocated_bytes=generation["peak_allocated_bytes"],
        generation_peak_reserved_bytes=generation["peak_reserved_bytes"],
        generation_peak_minus_resident_bytes=generation["peak_allocated_bytes"] - resident,
    )

    # Autotune the perplexity window's M bucket outside the measured region.
    with torch.inference_mode():
        model(input_ids=test_ids[:, :PERPLEXITY_WINDOW], use_cache=False, logits_to_keep=1)
    _release_cuda_memory()
    torch.cuda.reset_peak_memory_stats(device)
    memory["perplexity_allocated_before_bytes"] = torch.cuda.memory_allocated(device)
    snapshot(f"{variant} perplexity: before")
    perplexity = evaluate_perplexity(model, test_ids)._asdict()
    snapshot(f"{variant} perplexity: after")
    peak = torch.cuda.max_memory_allocated(device)
    memory.update(
        perplexity_peak_allocated_bytes=peak,
        perplexity_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        perplexity_peak_minus_resident_bytes=peak - resident,
    )
    return {
        "weight_bytes": breakdown["total_bytes"],
        "weight_breakdown": breakdown,
        "memory": memory,
        "generation": generation,
        "wikitext2_perplexity": perplexity,
    }


def _runtime_metadata() -> dict[str, object]:
    return {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "triton": version("triton"),
    }


@torch.inference_mode()
def run_gemm(
    *, rows: tuple[int, ...] = GEMM_ROWS, repeats: int = 1, zero_points: tuple[str, ...] = ZERO_POINTS,
    snapshot: Snapshot = _no_snapshot,
) -> dict[str, object]:
    print("Measuring synthetic projection GEMMs", file=sys.stderr, flush=True)
    device = torch.device("cuda")
    gemm = []
    for zero_point in zero_points:
        # Every format gets the same codes and scales; only the zero points differ.
        rng = torch.Generator(device=device).manual_seed(0)
        zero_rng = torch.Generator(device=device).manual_seed(1)
        for name, (n, k) in PROJECTIONS.items():
            # Every int32 bit pattern represents eight valid INT4 codes.
            packed = torch.randint(
                -(1 << 31), 1 << 31, (k // 8, n), dtype=torch.int32, device=device, generator=rng
            )
            scales = torch.empty((k // GROUP_SIZE, n), dtype=torch.float16, device=device)
            scales.uniform_(0.005, 0.02, generator=rng)
            zeros = 8 if zero_point == "scalar" else torch.randint(
                16, (k // GROUP_SIZE, n), dtype=torch.uint8, device=device, generator=zero_rng
            )
            layer = W4Linear(packed, scales, zeros, GROUP_SIZE)
            weight = dequantize_weight(packed, scales, layer.zeros, GROUP_SIZE)
            snapshot(f"gemm {zero_point} {name}: before")
            gemm.append(_measure_projection(name, weight, layer, w_hat=weight, rows=rows, repeats=repeats))
            snapshot(f"gemm {zero_point} {name}: after")
    return {
        "mode": "gemm",
        "weight_source": "synthetic",
        "group_size": GROUP_SIZE,
        "activation_dtype": "float16",
        **_runtime_metadata(),
        "gemm": gemm,
    }


def run(
    method: str, *, rows: tuple[int, ...] = GEMM_ROWS, repeats: int = 1, snapshot: Snapshot = _no_snapshot
) -> dict[str, object]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from w4a16.methods import METHOD_LABELS, quantize_model

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).cuda().eval()
    model.tie_weights()

    test_ids = _wikitext_ids(tokenizer, "test").cuda()
    print("Measuring dense FP16 model", file=sys.stderr, flush=True)
    model_metrics = {"dense": _measure_model(model, test_ids, repeats=repeats, variant="dense", snapshot=snapshot)}

    if method == DENSE:
        quantization = {"method": DENSE, "label": DENSE_LABEL, "group_size": None}
        print("Measuring projection GEMMs", file=sys.stderr, flush=True)
        gemm = _measure_projections(model, rows=rows, repeats=repeats, snapshot=snapshot)
    else:
        # Calibrated methods can modify the original weights in place.
        dense_weights = {
            name: model.get_submodule(f"model.layers.0.{name}").weight.detach().clone()
            for name in PROJECTIONS
        }
        activations = _layer0_inputs(model, test_ids[:, :ACTIVATION_TOKENS])

        print(f"Preparing {method.upper()} weights", file=sys.stderr, flush=True)
        quantization = {"method": method, "label": METHOD_LABELS.get(method, method), "group_size": GROUP_SIZE}
        calibration_ids = None
        if method == "awq":
            calibration_ids = _calibration_ids(_wikitext_ids(tokenizer, "train"))
            quantization["calibration"] = {"dataset": WIKITEXT_ID, "config": WIKITEXT_CONFIG, **CALIBRATION}
        info: dict = {}
        quantize_model(model, method=method, group_size=GROUP_SIZE, calibration_ids=calibration_ids, info=info)
        model.eval()
        if "layers" in info:
            quantization["layers"] = info["layers"]

        print("Measuring projection GEMMs", file=sys.stderr, flush=True)
        gemm = _measure_projections(
            model, rows=rows, repeats=repeats, snapshot=snapshot,
            dense_weights=dense_weights, activations=activations, info=info,
        )
        del dense_weights, activations, info

        print("Measuring W4A16 model", file=sys.stderr, flush=True)
        model_metrics["w4a16"] = _measure_model(
            model, test_ids, repeats=repeats, variant="w4a16", snapshot=snapshot
        )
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
        "quantization": quantization,
        "gemm": gemm,
        "model": model_metrics,
    }


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {text!r}")
    return value


def _rows(text: str) -> tuple[int, ...]:
    try:
        rows = [int(item) for item in text.split(",")]
    except ValueError:
        rows = []
    if not rows or min(rows) < 1:
        raise argparse.ArgumentTypeError(f"expected comma-separated positive integers, got {text!r}")
    return tuple(dict.fromkeys(rows))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=MODES, default="course",
        help="Full Llama benchmark (default) or GEMM with synthetic weights.",
    )
    parser.add_argument(
        "--method",
        help="Weights for the full Llama benchmark: dense (FP16 only), rtn, rtn_asym or awq.",
    )
    parser.add_argument(
        "--repeats", type=_positive_int, default=1,
        help="In-process repetitions of every timed measurement (default 1). Latency keys hold the median.",
    )
    parser.add_argument(
        "--rows", type=_rows, default=",".join(map(str, GEMM_ROWS)),
        help="Comma-separated GEMM row counts M (default %(default)s).",
    )
    parser.add_argument(
        "--zero-point", choices=("scalar", "grouped", "both"),
        help="Zero points of the synthetic weights in gemm mode: scalar 8, grouped uint8 [K/G, N] "
             "or both (default).",
    )
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.mode == "course":
        if args.method is None:
            parser.error("--method is required in course mode")

        from w4a16.methods import METHODS

        methods = (DENSE, *METHODS)
        if args.method not in methods:
            parser.error(f"invalid --method {args.method!r}, choose from {', '.join(methods)}")
        if args.zero_point is not None:
            parser.error("--zero-point is only valid in gemm mode")
    else:
        if args.method is not None:
            parser.error("--method is only valid in course mode")
        args.zero_point = args.zero_point or "both"
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA is required. In Colab, select a T4 GPU runtime.\n")

    device = torch.device("cuda")
    started, clock = utc_now(), time.perf_counter()
    snapshot = GpuStateLog(device)
    snapshot("start")
    if args.mode == "course":
        result = run(args.method, rows=args.rows, repeats=args.repeats, snapshot=snapshot)
    else:
        zero_points = ZERO_POINTS if args.zero_point == "both" else (args.zero_point,)
        result = run_gemm(rows=args.rows, repeats=args.repeats, zero_points=zero_points, snapshot=snapshot)
    snapshot("end")
    result.update(
        summary=report_summary(result),
        run={
            "argv": sys.argv[1:],  # without the script path, which may contain a home directory
            "args": vars(args),
            "started_utc": started,
            "finished_utc": utc_now(),
            "duration_s": time.perf_counter() - clock,
        },
        environment=collect_environment(device),
        gpu_state=snapshot.records,
        kernel_tuning=tuning_report(),
    )
    print(json.dumps(sanitize(result), indent=2, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
