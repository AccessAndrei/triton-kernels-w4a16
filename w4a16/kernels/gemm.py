"""Launcher for a single Triton W4A16 matrix multiplication.

The kernels and the dispatch come from awq_w4a16_llama1b_t4.ipynb (w4a16_lib.py):

* M > 1: fused GEMM. Every K-step loads an X tile [BLOCK_M, BLOCK_K] and a packed tile [BLOCK_K/8, BLOCK_N],
  unpacks the nibbles, turns int4 into fp16 without I2F (0x6400 | q is the fp16 number 1024 + q), subtracts
  1024 + zero, multiplies by the scale in fp16 and feeds tl.dot with an fp32 accumulator. Tiles are chosen by
  triton.autotune per (M bucket, N, K). With Triton 3.2 tl.dot uses the Turing tensor cores (mma.sync); Triton
  3.3+ lowers it to fp32 FMA on sm_75 (triton PR #5066).
* M == 1 (decode): split-K GEMV without tl.dot, every packed word is loaded once. Its own tuner checks each
  candidate against the PyTorch reference and times it. After tuning, the compiled kernel is launched directly,
  which skips Triton's Python launch path (validated bit-for-bit once per specialization).

Changes for this repository: FP16 activations only (no bf16 branches), no bias inside the kernels (W4Linear adds
it), and the zero point is an integer tensor [K/G, N] or a Python int (SCALAR_ZERO, 8 for symmetric RTN).
"""

import re
import statistics
import sys
from functools import cache

import torch
from torch import Tensor
from torch.nn import functional as F

from w4a16.reference import dequantize_weight

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only checkout: the package still imports, the launcher raises
    triton = tl = None


if triton is not None:

    @triton.jit
    def w4a16_gemm_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, y_ptr,
        M, N, K, M_BUCKET,
        stride_xm, stride_xk, stride_ym, stride_yn,
        GROUP: tl.constexpr, SCALAR_ZERO: tl.constexpr, ZERO: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    ):
        """Y[M, N] = X[M, K] @ W^T with int4 W (qweight[K//8, N], scales/zeros[K//G, N]).
        Unpack + dequantize in registers right before tl.dot; fp32 accumulation.
        Requires K % BLOCK_K == 0 (configs that do not divide K are pruned).
        SCALAR_ZERO: every weight uses the zero point ZERO and z_ptr is never read.
        M_BUCKET (next pow2 of M) is only an autotune key."""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        qw_ptrs = qw_ptr + (offs_k[:, None] // 8) * N + offs_n[None, :]
        shifts = (offs_k[:, None] % 8) * 4

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
            q = tl.load(qw_ptrs, mask=mask_n[None, :], other=0)
            q = (q >> shifts) & 0xF
            # int4 -> fp16 without I2F: bit pattern 0x6400 | q is the fp16 number 1024 + q (exact)
            qf = (q | 0x6400).to(tl.int16).to(tl.float16, bitcast=True)
            if BLOCK_K <= GROUP:  # the whole K-tile lies inside one quantization group
                gi = k0 // GROUP
                s = tl.load(s_ptr + gi * N + offs_n, mask=mask_n, other=0.0)
                if SCALAR_ZERO:
                    z = tl.full((BLOCK_N,), ZERO + 1024, tl.float16)
                else:
                    z = (tl.load(z_ptr + gi * N + offs_n, mask=mask_n, other=0).to(tl.float32) + 1024.0).to(tl.float16)
                w = (qf - z[None, :]) * s[None, :]
            else:
                gi = (k0 + offs_k[:, None]) // GROUP
                s = tl.load(s_ptr + gi * N + offs_n[None, :], mask=mask_n[None, :], other=0.0)
                if SCALAR_ZERO:
                    z = tl.full((BLOCK_K, BLOCK_N), ZERO + 1024, tl.float16)
                else:
                    z = (tl.load(z_ptr + gi * N + offs_n[None, :], mask=mask_n[None, :], other=0).to(tl.float32)
                         + 1024.0).to(tl.float16)
                w = (qf - z) * s
            acc += tl.dot(a, w.to(a.dtype))
            x_ptrs += BLOCK_K * stride_xk
            qw_ptrs += (BLOCK_K // 8) * N
        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    def _gemm_configs():
        cfgs = []
        for bm, bn, bk, nw in [
            (16, 32, 128, 4), (16, 64, 128, 4),
            (32, 64, 128, 4), (32, 128, 64, 4), (32, 64, 64, 4),
            (64, 64, 64, 4), (64, 128, 32, 4), (64, 128, 64, 4), (64, 256, 32, 8),
            (128, 64, 64, 4), (128, 128, 32, 4), (128, 128, 32, 8), (128, 128, 64, 8), (128, 256, 32, 8),
            (256, 128, 32, 8),
        ]:
            cfgs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8}, num_warps=nw, num_stages=2))
        return cfgs

    def _prune_gemm_configs(configs, named_args, **kwargs):
        # K-tiles must not cross the end of K (the kernel has no K mask)
        valid = [c for c in configs if named_args["K"] % c.kwargs["BLOCK_K"] == 0]
        mb = named_args["M_BUCKET"]  # prune by the cache key, so the candidate set never depends on call order
        keep = [c for c in valid if c.kwargs["BLOCK_M"] <= mb]  # no tiles much taller than M
        if mb >= 512 and _dot_uses_tensor_cores():
            # big M with tensor-core MMA: small tiles are never best. Without tensor cores (fp32 FMA dot) big tiles
            # spill registers, so all tiles stay candidates there.
            keep = [c for c in keep if c.kwargs["BLOCK_M"] >= 64]
        return keep or valid

    w4a16_gemm_autotuned = triton.autotune(
        configs=_gemm_configs(),
        key=["M_BUCKET", "N", "K"],
        prune_configs_by={"early_config_prune": _prune_gemm_configs},
    )(w4a16_gemm_kernel)

    @triton.jit
    def w4a16_gemv_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, y_ptr, ws_ptr,
        N, K_PER_SPLIT,
        GROUP: tl.constexpr, SCALAR_ZERO: tl.constexpr, ZERO: tl.constexpr, USE_WS: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """M == 1 (decode): y[N] = x[K] @ W^T. No tl.dot (pure FMA; this regime is memory-bound), every packed
        int32 word is loaded exactly once, split-K over grid axis 1: program (n, k) handles K-range
        [k*K_PER_SPLIT, (k+1)*K_PER_SPLIT). USE_WS: partial sums -> ws[split, N] fp32 (reduced by the wrapper),
        else y is written directly. Requires BLOCK_K <= GROUP (one scale/zero vector per K-chunk).
        The dequantized weight (q - z) * s stays in fp32 here (exact product, not rounded to fp16)."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_j = tl.arange(0, BLOCK_K // 8)  # packed rows of the K-chunk
        k_begin = pid_k * K_PER_SPLIT
        acc = tl.zeros((BLOCK_K // 8, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_begin, k_begin + K_PER_SPLIT, BLOCK_K):
            qp = tl.load(qw_ptr + (k0 // 8 + offs_j)[:, None] * N + offs_n[None, :], mask=mask_n[None, :], other=0)
            gi = k0 // GROUP
            s = tl.load(s_ptr + gi * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            if SCALAR_ZERO:
                zb = tl.full((BLOCK_N,), ZERO + 8388608, tl.float32)  # z + 2^23
            else:
                zb = tl.load(z_ptr + gi * N + offs_n, mask=mask_n, other=0).to(tl.float32) + 8388608.0  # z + 2^23
            for i in tl.static_range(8):  # nibble i of word j <-> k = k0 + 8j + i
                xi = tl.load(x_ptr + k0 + offs_j * 8 + i).to(tl.float32)
                # int4 -> fp32 without I2F: bits 0x4B000000 | q == fp32(2^23 + q)
                qi = (((qp >> (4 * i)) & 0xF) | 0x4B000000).to(tl.float32, bitcast=True)
                acc += xi[:, None] * ((qi - zb[None, :]) * s[None, :])
        y = tl.sum(acc, axis=0)
        if USE_WS:
            tl.store(ws_ptr + pid_k * N + offs_n, y, mask=mask_n)
        else:
            tl.store(y_ptr + offs_n, y.to(y_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _dot_probe_kernel(a_ptr, b_ptr, c_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        a = tl.load(a_ptr + offs[:, None] * BLOCK + offs[None, :])
        b = tl.load(b_ptr + offs[:, None] * BLOCK + offs[None, :])
        tl.store(c_ptr + offs[:, None] * BLOCK + offs[None, :], tl.dot(a, b))


def _triton_release() -> tuple[int, int]:
    nums = re.findall(r"\d+", getattr(triton, "__version__", "") or "")
    return (int(nums[0]), int(nums[1])) if len(nums) >= 2 else (0, 0)


@cache
def _dot_uses_tensor_cores() -> bool:
    """Does this Triton lower an fp16 tl.dot to tensor-core MMA on this GPU? (inspects the compiled PTX)."""
    try:
        a = torch.randn(32, 32, device="cuda", dtype=torch.float16)
        b = torch.randn(32, 32, device="cuda", dtype=torch.float16)
        c = torch.empty(32, 32, device="cuda", dtype=torch.float32)
        ptx = _dot_probe_kernel[(1,)](a, b, c, BLOCK=32).asm["ptx"]
        return ("mma.sync" in ptx) or ("wgmma" in ptx)
    except Exception:  # fall back to the known version rule (triton PR #5066)
        return torch.cuda.get_device_capability() >= (8, 0) or _triton_release() < (3, 3)


def _m_bucket(M: int) -> int:
    return max(16, min(4096, 1 << max(0, M - 1).bit_length()))


def _zero_meta(zeros: int | Tensor) -> dict[str, object]:
    scalar = not isinstance(zeros, Tensor)
    return {"SCALAR_ZERO": scalar, "ZERO": int(zeros) if scalar else 0}


def _zero_key(zeros: int | Tensor) -> str:
    return f"zero={int(zeros)}" if not isinstance(zeros, Tensor) else f"zeros={str(zeros.dtype).replace('torch.', '')}"


GEMM_STATE = {"fallback": {}}  # zero-point kind -> reason, if the autotuned launch failed for that kind of call
_SAFE_GEMM_META = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8)

# ----------------------------- GEMV (M == 1) -----------------------------
# Own autotuner: every candidate is first checked against the torch reference, then timed (GPU time incl. the split-K
# reduction). After tuning, launches go through the already compiled kernel (CompiledKernel[grid](*args)), which skips
# Triton's Python launch path (binder, cache key, backend construction) — that path costs ~100+ us per call on Colab's CPU,
# which would dominate eager decoding. The fast path is validated once (bit-exact vs the normal launch) before use.
GEMV_STATE = {"enabled": True, "fast_launch": True, "tuned": {}, "errors": [], "fast_ok": 0, "fast_failed": 0}
_GEMV_CFG = {}  # (N, K, group, zero kind) -> cfg dict | None (no valid config -> GEMM path)
_GEMV_FAST = {}  # specialization key -> CompiledKernel | None
_BENCH_BUFFERS: dict[str, Tensor] = {}
_MISSING = object()


def _gemv_candidates(N: int, K: int, group_size: int) -> list[dict[str, int]]:
    bk = min(128, group_size)
    out = []
    for bn in (32, 64, 128):
        tiles = -(-N // bn)
        for sk in (1, 2, 4, 8, 16):
            if K % (bk * sk):
                continue
            g = tiles * sk
            if sk > 1 and (g < 32 or g > 2048):
                continue
            out.append(dict(BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk, num_warps=4))
    return out


def _is_capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def _bench_cuda(fn, device: torch.device, warmup: int = 10, iters: int = 50, flush_l2: bool = True) -> float:
    """Median time (ms) of fn() with CUDA events. L2 (4 MB on T4) is flushed before every run:
    in a real forward pass the weights of a layer are not L2-resident."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    if flush_l2 and "l2" not in _BENCH_BUFFERS:
        _BENCH_BUFFERS["l2"] = torch.empty(64 * 2**20, dtype=torch.int8, device=device)
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if flush_l2:
            _BENCH_BUFFERS["l2"].zero_()
        start[i].record()
        fn()
        end[i].record()
    torch.cuda.synchronize(device)
    return statistics.median(a.elapsed_time(b) for a, b in zip(start, end))


def _gemv_launch(cfg, x2, packed, scales, zeros, group_size, fast=True) -> Tensor:
    N, K = packed.shape[1], x2.shape[1]
    bn, sk = cfg["BLOCK_N"], cfg["SPLIT_K"]
    zmeta = _zero_meta(zeros)
    z_arg = scales if zmeta["SCALAR_ZERO"] else zeros  # never read with a scalar zero point
    y = torch.empty((1, N), device=x2.device, dtype=torch.float16)
    ws = torch.empty((sk, N), device=x2.device, dtype=torch.float32) if sk > 1 else y
    grid = (triton.cdiv(N, bn), sk, 1)  # 3-D: CompiledKernel[grid] (fast path) reads grid[2]
    args = (x2, packed, scales, z_arg, y, ws, N, K // sk)
    # Everything Triton specializes on: constexprs, dtypes, 16-byte alignment of pointers, divisibility of ints.
    # y and ws are fresh allocations, hence always aligned.
    fkey = (bn, cfg["BLOCK_K"], sk > 1, group_size, zmeta["SCALAR_ZERO"], zmeta["ZERO"], z_arg.dtype,
            cfg["num_warps"], N % 16 == 0, (K // sk) % 16 == 0,
            *(t.data_ptr() % 16 == 0 for t in (x2, packed, scales, z_arg)))
    ck = _GEMV_FAST.get(fkey) if (fast and GEMV_STATE["fast_launch"]) else None
    if ck is not None:
        ck[grid](*args)
    else:
        ck = w4a16_gemv_kernel[grid](*args, GROUP=group_size, **zmeta, USE_WS=sk > 1,
                                     BLOCK_N=bn, BLOCK_K=cfg["BLOCK_K"], num_warps=cfg["num_warps"])
        if fast and GEMV_STATE["fast_launch"] and fkey not in _GEMV_FAST and not _is_capturing():
            _validate_fast_gemv(fkey, ck, grid, args, y, ws, sk)
    if sk > 1:
        y = ws.sum(0, keepdim=True).to(torch.float16)
    return y


def _validate_fast_gemv(fkey, ck, grid, args, y, ws, sk) -> None:
    """Re-launch the compiled kernel directly into fresh buffers; enable the fast path only if bit-identical."""
    try:
        out_ref = (ws if sk > 1 else y).clone()
        y2, ws2 = torch.empty_like(y), torch.empty_like(ws)
        args2 = list(args)
        args2[4] = y2
        args2[5] = ws2 if sk > 1 else y2
        ck[grid](*args2)
        if torch.equal(out_ref, ws2 if sk > 1 else y2):
            _GEMV_FAST[fkey] = ck
            GEMV_STATE["fast_ok"] += 1
        else:
            _GEMV_FAST[fkey] = None  # remembered: this key always uses the normal Triton launch, no re-validation
            GEMV_STATE["fast_failed"] += 1
            _gemv_error("fast launch: result differs from the normal launch")
    except Exception as e:
        _GEMV_FAST[fkey] = None
        GEMV_STATE["fast_failed"] += 1
        _gemv_error(f"fast launch: {type(e).__name__}: {str(e)[:200]}")


def _gemv_error(msg: str) -> None:
    if msg not in GEMV_STATE["errors"] and len(GEMV_STATE["errors"]) < 20:
        GEMV_STATE["errors"].append(msg)


@torch.no_grad()
def _gemv_tune(x2, packed, scales, zeros, group_size):
    N, K = packed.shape[1], x2.shape[1]
    y_ref = F.linear(x2.float(), dequantize_weight(packed, scales, zeros, group_size).float())
    tol = 2e-3
    had_flush = "l2" in _BENCH_BUFFERS
    best, best_score, tried = None, float("inf"), []
    for cfg in _gemv_candidates(N, K, group_size):
        try:
            y = _gemv_launch(cfg, x2, packed, scales, zeros, group_size, fast=False)
            rel = float((y.float() - y_ref).norm() / y_ref.norm().clamp(min=1e-12))
            if not rel < tol:
                tried.append((cfg, "wrong", rel))
                continue
            t = _bench_cuda(lambda: _gemv_launch(cfg, x2, packed, scales, zeros, group_size, fast=False),
                            x2.device, 3, 15)
            score = t * (1.1 if cfg["SPLIT_K"] > 1 else 1.0)  # split-K costs 2 extra small launches on the CPU side
            tried.append((cfg, t, rel))
            if score < best_score:
                best, best_score = dict(cfg, t_ms=t, rel_err=rel), score
        except Exception as e:
            tried.append((cfg, f"{type(e).__name__}: {str(e)[:120]}", None))
    if not had_flush:
        _BENCH_BUFFERS.pop("l2", None)
    name = f"{N}x{K}|{_zero_key(zeros)}"
    GEMV_STATE["tuned"][name] = best if best else {"error": str(tried[:3])[:300]}
    if best is None:
        _gemv_error(f"{name}: no valid GEMV config -> GEMM path")
    return best


def w4a16_gemv(x2, packed, scales, zeros, group_size):
    """x2[1, K] contiguous -> y[1, N]. Returns None if no valid GEMV config (caller falls back to the GEMM)."""
    key = (packed.shape[1], x2.shape[1], group_size, _zero_key(zeros))
    cfg = _GEMV_CFG.get(key, _MISSING)
    if cfg is _MISSING:
        if _is_capturing():  # cannot benchmark inside a CUDA-graph capture -> untuned but valid config
            cfg = dict(BLOCK_N=64, BLOCK_K=min(128, group_size), SPLIT_K=1, num_warps=4)
        else:
            cfg = _gemv_tune(x2, packed, scales, zeros, group_size)
            _GEMV_CFG[key] = cfg
    if cfg is None:
        return None
    return _gemv_launch(cfg, x2, packed, scales, zeros, group_size)


def linear_w4a16(
    x2d: Tensor,
    packed: Tensor,
    scales: Tensor,
    zeros: int | Tensor,
    group_size: int,
) -> Tensor:
    """Multiply x2d [M, K] by the transpose of the quantized weight [N, K].

    All tensors are contiguous on the same CUDA device. Activations and
    scales are FP16. K is divisible by 8 and group_size G. M includes 1 for
    decode and may end in a partial tile.

    Code (n, k) is (packed[k // 8, n] >> (4 * (k % 8))) & 0xF, with packed
    int32 [K/8, N]. Use scales[k // G, n] and either the scalar zero (8 for
    symmetric RTN) or zeros[k // G, n] from an integer [K/G, N] tensor (uint8
    in the team's AWQ). Widen before subtracting and round before multiplying:
    W[n, k] = fp16(fp16(code - zero) * scale).

    Accumulate the dot product in FP32 and return FP16 [M, N]. W4Linear
    handles bias.

    M == 1 goes to the split-K GEMV, everything else to the autotuned fused
    GEMM. This implementation also needs G to be a power of two and, for the
    GEMM, K divisible by 32 (the smallest K-tile).
    """
    if triton is None:
        raise RuntimeError("linear_w4a16 needs Triton and a CUDA GPU")
    M, K = x2d.shape
    N = packed.shape[1]
    if x2d.dtype != torch.float16 or scales.dtype != torch.float16:
        raise ValueError(f"FP16 activations and scales expected, got {x2d.dtype} and {scales.dtype}")
    if group_size < 8 or group_size & (group_size - 1) or K % group_size:
        raise ValueError(f"group_size={group_size} must be a power of two >= 8 that divides K={K}")
    if packed.shape[0] * 8 != K or scales.shape != (K // group_size, N):
        raise ValueError(
            f"shapes do not match: x {tuple(x2d.shape)}, packed {tuple(packed.shape)}, scales {tuple(scales.shape)}"
        )
    if isinstance(zeros, Tensor) and (zeros.is_floating_point() or zeros.shape != scales.shape):
        raise ValueError(f"zero points must be an int or an integer [K/G, N] tensor, got {zeros.dtype} {tuple(zeros.shape)}")
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()

    if M == 1 and GEMV_STATE["enabled"]:
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        y = w4a16_gemv(x2d, packed, scales, zeros, group_size)
        if y is not None:
            return y

    y = torch.empty((M, N), device=x2d.device, dtype=torch.float16)
    if M == 0:
        return y
    if K % 32:
        raise ValueError(f"the fused GEMM needs K divisible by 32, got K={K}")
    zmeta = _zero_meta(zeros)
    z_arg = scales if zmeta["SCALAR_ZERO"] else zeros  # never read with a scalar zero point
    args = (x2d, packed, scales, z_arg, y,
            M, N, K, _m_bucket(M), x2d.stride(0), x2d.stride(1), y.stride(0), y.stride(1))
    const = dict(GROUP=group_size, **zmeta)
    fkey = _zero_key(zeros)
    if fkey not in GEMM_STATE["fallback"]:
        try:
            grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
            w4a16_gemm_autotuned[grid](*args, **const)
            return y
        except Exception as e:  # e.g. a config that does not compile on this Triton/GPU
            GEMM_STATE["fallback"][fkey] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[w4a16] autotuned launch failed for {fkey} -> fixed safe config. Reason:",
                  GEMM_STATE["fallback"][fkey], file=sys.stderr, flush=True)
    m = _SAFE_GEMM_META
    grid = (triton.cdiv(M, m["BLOCK_M"]) * triton.cdiv(N, m["BLOCK_N"]),)
    w4a16_gemm_kernel[grid](*args, **const, **m, num_warps=4, num_stages=2)
    return y
