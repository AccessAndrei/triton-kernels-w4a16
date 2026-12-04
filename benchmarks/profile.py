"""Profile one W4A16 projection or eager Llama decoding on CUDA (target: T4).

Warm-up, autotuning, resource queries and timing run first. The measured region (--iters calls or
--decode-tokens decode steps) runs inside the NVTX range "w4a16-profile" between cudaProfilerStart and
cudaProfilerStop, so ncu --profile-from-start off and nsys --capture-range=cudaProfilerApi record only it.
Progress and profiler tables go to stderr, one JSON object to stdout.
"""

import argparse
import json
import math
import sys
import time
from collections import Counter
from contextlib import nullcontext

import torch
from torch.nn import functional as F

KERNELS = ("gemm", "gemv", "dense")
ZERO_POINTS = ("scalar", "grouped")
RANGE = "w4a16-profile"
STEP_RANGE = "w4a16-decode-step"
DECODE_WARMUP = 3  # the first decode step runs the GEMV tuner for every projection shape
# Per-SM limits of compute capability 7.5 that torch 2.6 does not report (CUDA occupancy calculator values).
SM75_LIMITS = {
    "regs_per_sm": 65536,
    "max_blocks_per_sm": 16,
    "smem_per_sm": 64 * 1024,  # largest carveout; sm_75 reserves no shared memory per block
    "reg_alloc_unit": 256,  # registers of a warp are allocated in units of 256
    "sub_partitions": 4,  # the register file is split evenly between 4 sub-partitions
    "smem_alloc_unit": 256,
}
_TORCH_LIMITS = {"regs_per_sm": "regs_per_multiprocessor", "smem_per_sm": "shared_memory_per_multiprocessor"}
_REPORT_KEYS = {"M_BUCKET", "N", "K", "arg_dtypes", "num_warps", "num_stages", "fallback"}


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _sm_limits(device: torch.device) -> dict:
    """Per-SM limits: torch device properties where available, sm_75 values otherwise."""
    props = torch.cuda.get_device_properties(device)
    limits = {
        "sm_count": props.multi_processor_count,
        "warp_size": props.warp_size,
        "max_warps_per_sm": props.max_threads_per_multi_processor // props.warp_size,
        **SM75_LIMITS,
    }
    from_torch = ["sm_count", "warp_size", "max_warps_per_sm"]
    for name, attr in _TORCH_LIMITS.items():
        if value := getattr(props, attr, None):
            limits[name] = value
            from_torch.append(name)
    if (props.major, props.minor) != (7, 5):
        _log(f"warning: occupancy uses sm_75 limits on sm_{props.major}{props.minor}")
    return {**limits, "from_torch": from_torch, "assumed_sm75": [n for n in SM75_LIMITS if n not in from_torch]}


def _occupancy(n_regs: int, shared: int, num_warps: int, blocks: int, limits: dict) -> dict:
    """Theoretical occupancy by the CUDA occupancy calculator rules, and waves of the grid over all SMs."""
    regs_per_warp = _cdiv(max(n_regs, 1) * limits["warp_size"], limits["reg_alloc_unit"]) * limits["reg_alloc_unit"]
    warps_per_sub = limits["regs_per_sm"] // limits["sub_partitions"] // regs_per_warp
    smem = _cdiv(shared, limits["smem_alloc_unit"]) * limits["smem_alloc_unit"]
    by = {
        "warps": limits["max_warps_per_sm"] // num_warps,
        "blocks": limits["max_blocks_per_sm"],
        "registers": warps_per_sub * limits["sub_partitions"] // num_warps,
    }
    if smem:
        by["shared_memory"] = limits["smem_per_sm"] // smem
    per_sm = min(by.values())
    return {
        "occupancy": per_sm * num_warps / limits["max_warps_per_sm"],
        "blocks_per_sm": per_sm,
        "warps_per_sm": per_sm * num_warps,
        "limited_by": [name for name, value in by.items() if value == per_sm],
        "blocks_per_sm_by_limit": by,
        "waves": blocks / (per_sm * limits["sm_count"]) if per_sm else None,
    }


def _compiled(name: str, ck, grid: tuple, limits: dict) -> dict:
    """Resource usage of a Triton CompiledKernel and its theoretical occupancy."""
    if getattr(ck, "n_regs", None) is None:
        ck._init_handles()
    md = ck.metadata
    return {
        "kernel": name,
        "grid": list(grid),
        "n_regs": ck.n_regs,
        "n_spills": ck.n_spills,
        "shared_bytes": md.shared,
        "num_warps": md.num_warps,
        "num_stages": md.num_stages,
        "ptx_mma_sync": "mma.sync" in ck.asm["ptx"],
        "occupancy": _occupancy(ck.n_regs, md.shared, md.num_warps, math.prod(grid), limits),
    }


def _synthetic(m: int, n: int, k: int, group_size: int, grouped: bool, device: torch.device):
    """Packed weights, scales and zero points as in benchmarks.run_gemm, and FP16 activations [M, K]."""
    rng = torch.Generator(device=device).manual_seed(0)
    # Every int32 bit pattern represents eight valid INT4 codes.
    packed = torch.randint(-(1 << 31), 1 << 31, (k // 8, n), dtype=torch.int32, device=device, generator=rng)
    scales = torch.empty((k // group_size, n), dtype=torch.float16, device=device)
    scales.uniform_(0.005, 0.02, generator=rng)
    zeros = 8
    if grouped:
        zeros = torch.randint(0, 16, (k // group_size, n), dtype=torch.uint8, device=device, generator=rng)
    x = torch.randn((m, k), dtype=torch.float16, device=device, generator=rng)
    return x, packed, scales, zeros


def _ideal_bytes(kernel: str, m: int, n: int, k: int, group_size: int, grouped: bool) -> dict[str, int]:
    """DRAM traffic if every input byte is read once and the output written once."""
    if kernel == "dense":
        weights = 2 * n * k
    else:
        weights = n * k // 2 + (k // group_size) * n * (3 if grouped else 2)  # codes, fp16 scales, uint8 zeros
    return {"read": 2 * m * k + weights, "write": 2 * m * n}


def _gemm_config(report: dict, m: int, n: int, k: int, scales, zeros) -> dict:
    """The config the GEMM launch uses: its autotune cache entry, or the fixed safe config after a fallback."""
    from w4a16.kernels import gemm

    reason = gemm.GEMM_STATE["fallback"].get(gemm._zero_key(zeros))
    if reason is not None:
        return dict(gemm._SAFE_GEMM_META, fallback=reason)
    key = (gemm._m_bucket(m), n, k)
    hits = [e for e in report["gemm"]["autotuned"] if (e["M_BUCKET"], e["N"], e["K"]) == key]
    z_dtype = str((scales if isinstance(zeros, int) else zeros).dtype)  # z_ptr is the 4th tensor argument
    hits = [e for e in hits if e["arg_dtypes"][3:4] == [z_dtype]] or hits
    if not hits:
        raise RuntimeError(f"no GEMM autotune entry for M={m}, N={n}, K={k}")
    return hits[0]


def _gemv_compiled(cfg: dict, x, packed, scales, zeros, group_size: int, limits: dict) -> list[dict]:
    """Launch the tuned GEMV config through the raw kernels, with the arguments of _gemv_launch."""
    from w4a16.kernels import gemm

    n, k = packed.shape[1], x.shape[1]
    bn, sk = cfg["BLOCK_N"], cfg["SPLIT_K"]
    reduce = cfg.get("REDUCE", gemm.REDUCE_IN_KERNEL)
    zmeta = gemm._zero_meta(zeros)
    y = torch.empty((1, n), device=x.device, dtype=torch.float16)
    if sk > 1:
        ws = torch.empty((sk, n), device=x.device, dtype=torch.float32)
        cnt = gemm._counters(x.device, _cdiv(n, bn))
    else:
        ws = cnt = y  # never read without split-K
    grid = (_cdiv(n, bn), sk, 1)
    ck = gemm.w4a16_gemv_kernel[grid](
        x, packed, scales, scales if zmeta["SCALAR_ZERO"] else zeros, y, ws, cnt, n, k // sk,
        GROUP=group_size, **zmeta, SPLIT_K=sk, REDUCE=reduce, BLOCK_N=bn, BLOCK_K=cfg["BLOCK_K"],
        num_warps=cfg["num_warps"],
    )
    out = [_compiled("w4a16_gemv_kernel", ck, grid, limits)]
    if sk > 1 and reduce == gemm.REDUCE_SEPARATE:
        grid = (_cdiv(n, gemm._REDUCE_BLOCK), 1, 1)
        ck = gemm._splitk_reduce_kernel[grid](ws, y, n, SPLIT_K=sk, BLOCK=gemm._REDUCE_BLOCK, num_warps=4)
        out.append(_compiled("_splitk_reduce_kernel", ck, grid, limits))
    return out


def _summarize(prof, iters: int) -> dict:
    """Print key_averages tables; count GPU kernels and their time per iteration (call or decode token)."""
    from torch.autograd import DeviceType

    averages = prof.key_averages()
    _log(averages.table(sort_by="self_cuda_time_total", row_limit=20))
    _log(averages.table(sort_by="count", row_limit=30))
    gpu = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    kernels = [e for e in gpu if not e.name.startswith(("Memcpy", "Memset"))]
    return {
        "kernel_launches_per_iter": len(kernels) / iters,
        "gpu_kernel_us_per_iter": sum(e.time_range.elapsed_us() for e in kernels) / iters,
        "gpu_ops_per_iter": {name: count / iters for name, count in Counter(e.name for e in gpu).most_common()},
    }


def _region(step, iters: int, torch_profiler: bool, step_range: str | None = None) -> dict | None:
    """Run step() iters times in the capture range; return the torch profiler summary if requested."""
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    torch.cuda.synchronize()
    with profile(activities=activities) if torch_profiler else nullcontext() as prof:
        torch.cuda.profiler.start()
        with torch.cuda.nvtx.range(RANGE):
            for _ in range(iters):
                with torch.cuda.nvtx.range(step_range) if step_range else nullcontext():
                    step()
            torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    return _summarize(prof, iters) if torch_profiler else None


def run_kernel(args: argparse.Namespace) -> dict[str, object]:
    from benchmarks.environment import collect_environment
    from benchmarks.timing import time_cuda, time_host
    from w4a16.kernels import gemm
    from w4a16.reference import dequantize_weight

    device = torch.device("cuda")
    m, n, k, g = args.m, args.n, args.k, args.group_size
    grouped = args.zero_point == "grouped"
    _log(f"Profiling {args.kernel}: M={m}, N={n}, K={k}, G={g}, {args.zero_point} zero point")
    limits = _sm_limits(device)
    with torch.inference_mode():
        x, packed, scales, zeros = _synthetic(m, n, k, g, grouped, device)
        if args.kernel == "dense":
            weight = dequantize_weight(packed, scales, zeros, g)
            fn = lambda: F.linear(x, weight)
        else:
            fn = lambda: gemm.linear_w4a16(x, packed, scales, zeros, g)
        for _ in range(3):  # the first call runs triton.autotune or the GEMV tuner
            fn()
        torch.cuda.synchronize(device)

        report = gemm.tuning_report()
        path, config, compiled = args.kernel, None, []
        if args.kernel != "dense":
            cfg = gemm._GEMV_CFG.get((n, k, g, gemm._zero_key(zeros))) if m == 1 else None
            if cfg is not None:
                path = "gemv"
                config = report["gemv"]["tuned"].get(f"{n}x{k}|{gemm._zero_key(zeros)}", cfg)
                compiled = _gemv_compiled(cfg, x, packed, scales, zeros, g, limits)
            else:  # M > 1, or no valid GEMV config
                path = "gemm"
                config = _gemm_config(report, m, n, k, scales, zeros)
                meta = {key: value for key, value in config.items() if key not in _REPORT_KEYS}
                launch = dict(num_warps=config.get("num_warps", 4), num_stages=config.get("num_stages", 2))
                if args.packed_load is not None:
                    path = "gemm_config"
                    meta["PACKED_LOAD"] = args.packed_load
                    config = dict(config, PACKED_LOAD=args.packed_load)
                    if args.packed_load and not gemm.GEMM_STATE["variants"].get("packed_load"):
                        _log("warning: the PACKED_LOAD=1 probe did not pass, see tuning.gemm.variants")
                    fn = lambda: gemm._launch_gemm_config(x, packed, scales, zeros, g, meta, **launch)[0]
                _, ck = gemm._launch_gemm_config(x, packed, scales, zeros, g, meta, **launch)
                grid = (_cdiv(m, meta["BLOCK_M"]) * _cdiv(n, meta["BLOCK_N"]), meta.get("SPLIT_K", 1))
                compiled = [_compiled("w4a16_gemm_kernel", ck, grid, limits)]

        latency = time_cuda(fn, device=device)
        host_us = time_host(fn, device=device)
        summary = _region(fn, args.iters, args.torch_profiler)

    _log(f"Path {path}, config {json.dumps(config)}")
    for c in compiled:
        occ = c["occupancy"]
        waves = "-" if occ["waves"] is None else f"{occ['waves']:.2f}"
        _log(f"{c['kernel']} grid {tuple(c['grid'])}: {c['n_regs']} regs, {c['n_spills']} spills, "
             f"{c['shared_bytes']} B shared, {c['num_warps']} warps, mma.sync {c['ptx_mma_sync']}, "
             f"occupancy {occ['occupancy']:.2f} ({', '.join(occ['limited_by'])}), {waves} waves")
    _log(f"GPU p50 {latency.p50_us:.1f} us, p90 {latency.p90_us:.1f} us (do_bench); "
         f"host {host_us:.1f} us/call (back-to-back)")
    if summary is not None:
        _log(f"{summary['kernel_launches_per_iter']:g} kernel launches per call")
    ideal = _ideal_bytes(args.kernel, m, n, k, g, grouped)
    return {
        "mode": "kernel",
        "kernel": args.kernel,
        "path": path,
        "m": m,
        "n": n,
        "k": k,
        "group_size": g,
        "zero_point": args.zero_point,
        "weight_source": "synthetic",
        "activation_dtype": "float16",
        "environment": collect_environment(device),
        "iters": args.iters,
        "selected_config": config,
        "compiled": compiled,
        "sm_limits": limits,
        "latency": latency._asdict(),
        "host_us_per_call": host_us,
        "ideal_dram_bytes": ideal,
        "effective_gbps": (ideal["read"] + ideal["write"]) / (latency.p50_us * 1e3),
        "torch_profiler": summary,
        "tuning": report,
    }


def _greedy_decoder(model, prompt_ids):
    """Prefill the prompt into a fresh KV cache; return a function that decodes one greedy token."""
    from transformers import DynamicCache

    cache = DynamicCache(config=model.config)
    output = model(input_ids=prompt_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    ids = output.logits[:, -1].argmax(dim=-1, keepdim=True)

    def step() -> None:
        nonlocal ids
        output = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        ids = output.logits[:, -1].argmax(dim=-1, keepdim=True)

    return step


def run_decode(args: argparse.Namespace) -> dict[str, object]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks.__main__ import MODEL_ID, MODEL_REVISION, PROMPT_TOKENS, _calibration_ids, _wikitext_ids
    from benchmarks.environment import collect_environment
    from w4a16.kernels.gemm import tuning_report
    from w4a16.linear import W4Linear

    tokens = args.decode_tokens
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).cuda().eval()
    model.tie_weights()
    if args.method != "dense":
        from w4a16.methods import quantize_model

        _log(f"Preparing {args.method.upper()} weights")
        calibration_ids = _calibration_ids(_wikitext_ids(tokenizer, "train")) if args.method == "awq" else None
        quantize_model(model, method=args.method, group_size=args.group_size, calibration_ids=calibration_ids)
        model.eval()
    prompt_ids = _wikitext_ids(tokenizer, "test")[:, :PROMPT_TOKENS].cuda()

    _log(f"Decoding {tokens} tokens after a {prompt_ids.size(1)}-token prompt")
    with torch.inference_mode():
        # Each pass starts from a fresh cache, so both see the same context lengths.
        step = _greedy_decoder(model, prompt_ids)
        for _ in range(DECODE_WARMUP):
            step()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(tokens):
            step()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - start) * 1e3 / tokens

        step = _greedy_decoder(model, prompt_ids)
        for _ in range(DECODE_WARMUP):
            step()
        summary = _region(step, tokens, args.torch_profiler, STEP_RANGE)

    _log(f"{wall_ms:.2f} ms per token (wall clock)")
    if summary is not None:
        _log(f"{summary['kernel_launches_per_iter']:g} kernel launches, "
             f"{summary['gpu_kernel_us_per_iter'] / 1e3:.2f} ms GPU kernel time per token")
    return {
        "mode": "decode",
        "method": args.method,
        "group_size": args.group_size,
        "activation_dtype": "float16",
        "quantized_projections": sum(isinstance(layer, W4Linear) for layer in model.modules()),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "environment": collect_environment(prompt_ids.device),
        "prompt_tokens": prompt_ids.size(1),
        "warmup_tokens": DECODE_WARMUP,
        "decode_tokens": tokens,
        "wall_ms_per_token": wall_ms,
        "torch_profiler": summary,
        "tuning": tuning_report(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernel", choices=KERNELS,
        help="gemv: M = 1 and gemm: M > 1 through linear_w4a16, dense: F.linear on the dequantized weights.",
    )
    parser.add_argument("--n", type=int, help="Output features N.")
    parser.add_argument("--k", type=int, help="Input features K.")
    parser.add_argument("--m", type=int, help="Activation rows M (gemv: 1).")
    parser.add_argument("--group-size", type=int, default=128, help="Quantization group size G (default 128).")
    parser.add_argument(
        "--zero-point", choices=ZERO_POINTS, default="scalar",
        help="scalar: 8 as in symmetric RTN (default), grouped: random uint8 [K/G, N].",
    )
    parser.add_argument(
        "--packed-load", type=int, choices=(0, 1),
        help="gemm only: launch the autotuned tile config directly with this PACKED_LOAD.",
    )
    parser.add_argument("--iters", type=int, default=100, help="Calls in the measured region (default 100).")
    parser.add_argument(
        "--torch-profiler", action="store_true",
        help="Wrap the measured region in torch.profiler and print key_averages tables.",
    )
    parser.add_argument(
        "--decode-tokens", type=int, help="Profile N greedy decode steps of Llama-3.2-1B-Instruct instead.",
    )
    parser.add_argument("--method", help="Weights for --decode-tokens: dense, rtn, rtn_asym or awq.")
    args = parser.parse_args()
    if (args.kernel is None) == (args.decode_tokens is None):
        parser.error("choose one of --kernel and --decode-tokens")
    if args.iters < 1:
        parser.error("--iters must be positive")
    if args.decode_tokens is not None:
        if args.decode_tokens < 1:
            parser.error("--decode-tokens must be positive")
        if any(v is not None for v in (args.n, args.k, args.m, args.packed_load)):
            parser.error("--n, --k, --m and --packed-load are only valid with --kernel")
        if args.method is None:
            parser.error("--method is required with --decode-tokens")
        if args.method != "dense":
            from w4a16.methods import METHODS

            if args.method not in METHODS:
                parser.error(f"invalid --method {args.method!r}, choose from dense, {', '.join(METHODS)}")
    else:
        if args.method is not None:
            parser.error("--method is only valid with --decode-tokens")
        if args.n is None or args.k is None:
            parser.error("--kernel needs --n and --k")
        if args.kernel == "gemv":
            if args.m not in (None, 1):
                parser.error("--kernel gemv runs M = 1")
            args.m = 1
        elif args.m is None:
            parser.error(f"--kernel {args.kernel} needs --m")
        if args.kernel == "gemm" and args.m < 2:
            parser.error("--kernel gemm needs --m > 1 (M = 1 goes to the GEMV)")
        if min(args.m, args.n, args.k, args.group_size) < 1 or args.k % 8 or args.k % args.group_size:
            parser.error("--m, --n, --k must be positive, K divisible by 8 and by --group-size")
        if args.packed_load is not None and args.kernel != "gemm":
            parser.error("--packed-load is only valid with --kernel gemm")
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA is required. In Colab, select a T4 GPU runtime.\n")
    result = run_decode(args) if args.decode_tokens is not None else run_kernel(args)

    from benchmarks.summary import sanitize

    print(json.dumps(sanitize(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
