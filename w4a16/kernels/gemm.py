"""Launcher for a single Triton W4A16 matrix multiplication.

The kernels and the dispatch come from awq_w4a16_llama1b_t4.ipynb (w4a16_lib.py):

* M > 1: fused GEMM. Every K-step loads an X tile [BLOCK_M, BLOCK_K] and the packed weights of the K-tile, unpacks the
  nibbles, turns int4 into fp16 without I2F (0x6400 | q is the fp16 number 1024 + q), subtracts 1024 + zero,
  multiplies by the scale in fp16 and feeds tl.dot, which accumulates into the fp32 accumulator passed to it.
  Tiles are chosen by triton.autotune per (M bucket, N, K). Two ways to read the weights compete in the autotuner:
  PACKED_LOAD=0 loads an int32 [BLOCK_K, BLOCK_N] tile in which every word is repeated for its 8 K-rows (8x the load
  instructions, absorbed by L1), PACKED_LOAD=1 loads the compact [BLOCK_K/8, BLOCK_N] tile once and unpacks it in
  registers (3-D broadcast + tl.reshape). For M <= 64 the K loop can also be split over SPLIT_K programs (with N=512
  there are only 16 tiles of 32 columns for 40 SMs); the partial tiles are reduced inside the same launch
  (_splitk_epilogue). Optional variants are compiled and checked on a small problem first (_probe_gemm_variants) and
  pruned from the autotune space if they fail. With Triton 3.2 tl.dot uses the Turing tensor cores (mma.sync); Triton
  3.3+ lowers it to fp32 FMA on sm_75 (triton PR #5066). Triton 3.2 software-pipelines loads (num_stages) only on
  sm_80+, so num_stages has no effect on T4.
* M == 1 (decode): split-K GEMV without tl.dot, every packed word is loaded once. Its own tuner checks each
  candidate against the PyTorch reference and scores it by the larger of GPU time (L2 flushed) and host time per call
  (back-to-back launches, which is what eager decoding pays for every extra launch). Split-K partials are reduced
  either inside the GEMV launch (last program of a tile) or by one small kernel that also converts to fp16.
  After tuning, the compiled kernels are launched directly, which skips Triton's Python launch path (validated
  bit-for-bit once per specialization).

Math contract, shared by reference.dequantize_weight, the AWQ search, the GEMM and the GEMV:
W[n, k] = fp16(fp16(code - zero) * scale), products and sums in fp32, fp16 output. (The GEMV used to keep
(code - zero) * scale exact in fp32, so decode and prefill multiplied by slightly different weights.)

Changes for this repository: FP16 activations only (no bf16 branches), no bias inside the kernels (W4Linear adds
it), and the zero point is an integer tensor [K/G, N] or a Python int (SCALAR_ZERO, 8 for symmetric RTN).
"""

import re
import statistics
import sys
import time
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

REDUCE_IN_KERNEL = 0  # split-K: the last program of each tile sums the partials (one launch)
REDUCE_SEPARATE = 1  # split-K: _splitk_reduce_kernel sums the partials and converts to fp16 (two launches)
SPLIT_K_MAX = 8  # largest GEMM split; the GEMM workspace is [SPLIT_K_MAX, M, N] fp32
SPLIT_K_MAX_M_BUCKET = 64  # GEMM split-K only for M <= 64 (memory-bound, too few tiles)


if triton is not None:

    @triton.jit
    def _splitk_epilogue(
        acc, y_ptrs, ws_ptrs, ws_stride, cnt_ptr, mask, pid_k,
        SPLIT_K: tl.constexpr, REDUCE: tl.constexpr,
    ):
        """Store the fp32 tile `acc` as fp16, reducing the SPLIT_K partial tiles first when SPLIT_K > 1.

        Every split stores its partial tile to its slice of the fp32 workspace (ws_ptrs + pid_k * ws_stride).
        REDUCE == 0: the split then takes a ticket from the tile's counter; the program with the last ticket sums the
        partials in split order (so the result does not depend on which program finishes last), stores fp16 and resets
        the counter to 0 for the next launch. The barrier makes every thread's partial store precede the ticket (a
        scalar atomic is executed by one thread, acq_rel at GPU scope), and the reads bypass L1 (.cg).
        REDUCE == 1: only the partials are stored; _splitk_reduce_kernel finishes the job."""
        if SPLIT_K == 1:
            tl.store(y_ptrs, acc.to(y_ptrs.dtype.element_ty), mask=mask)
        else:
            tl.store(ws_ptrs + pid_k * ws_stride, acc, mask=mask)
            if REDUCE == 0:
                tl.debug_barrier()
                ticket = tl.atomic_add(cnt_ptr, 1, sem="acq_rel", scope="gpu")
                if ticket == SPLIT_K - 1:
                    total = tl.load(ws_ptrs, mask=mask, other=0.0, cache_modifier=".cg")
                    for k in tl.static_range(1, SPLIT_K):
                        total += tl.load(ws_ptrs + k * ws_stride, mask=mask, other=0.0, cache_modifier=".cg")
                    tl.store(y_ptrs, total.to(y_ptrs.dtype.element_ty), mask=mask)
                    tl.store(cnt_ptr, 0)

    @triton.jit
    def _splitk_reduce_kernel(ws_ptr, y_ptr, NUMEL, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
        """y[i] = fp16(sum_k ws[k, i]), summed in split order: the reduction and the fp16 conversion in one launch."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NUMEL
        total = tl.load(ws_ptr + offs, mask=mask, other=0.0)
        for k in tl.static_range(1, SPLIT_K):
            total += tl.load(ws_ptr + k * NUMEL + offs, mask=mask, other=0.0)
        tl.store(y_ptr + offs, total.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def w4a16_gemm_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, y_ptr, ws_ptr, cnt_ptr,
        M, N, K, M_BUCKET,
        stride_xm, stride_xk, stride_ym, stride_yn,
        GROUP: tl.constexpr, SCALAR_ZERO: tl.constexpr, ZERO: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
        SPLIT_K: tl.constexpr, PACKED_LOAD: tl.constexpr,
    ):
        """Y[M, N] = X[M, K] @ W^T with int4 W (qweight[K//8, N], scales/zeros[K//G, N]).
        Unpack + dequantize in registers right before tl.dot; fp32 accumulation.
        Requires K % (BLOCK_K * SPLIT_K) == 0 (configs that do not divide K are pruned).
        SCALAR_ZERO: every weight uses the zero point ZERO and z_ptr is never read.
        SPLIT_K > 1: program (tile, k) handles K-range [k*K/SPLIT_K, (k+1)*K/SPLIT_K); ws is [SPLIT_K, M, N] fp32 and
        cnt holds one zeroed int32 counter per tile. M_BUCKET (next pow2 of M) is only an autotune key."""
        pid = tl.program_id(0)
        pid_k = tl.program_id(1)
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

        k_per_split = K // SPLIT_K
        k_begin = pid_k * k_per_split
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k_begin + offs_k)[None, :] * stride_xk
        if PACKED_LOAD:
            offs_j = tl.arange(0, BLOCK_K // 8)  # packed rows of the K-tile
            qw_ptrs = qw_ptr + (k_begin // 8 + offs_j)[:, None] * N + offs_n[None, :]
            nibble_shifts = tl.arange(0, 8) * 4
        else:
            qw_ptrs = qw_ptr + ((k_begin + offs_k) // 8)[:, None] * N + offs_n[None, :]
            shifts = (offs_k[:, None] % 8) * 4

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_begin, k_begin + k_per_split, BLOCK_K):
            a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
            if PACKED_LOAD:
                qp = tl.load(qw_ptrs, mask=mask_n[None, :], other=0)  # [BLOCK_K/8, BLOCK_N], each word once
                q = (qp[:, None, :] >> nibble_shifts[None, :, None]) & 0xF  # [BLOCK_K/8, 8, BLOCK_N]: k = k0 + 8j + i
                # int4 -> fp16 without I2F: bit pattern 0x6400 | q is the fp16 number 1024 + q (exact)
                qf = (q | 0x6400).to(tl.int16).to(tl.float16, bitcast=True)
                if BLOCK_K <= GROUP:  # the whole K-tile lies inside one quantization group
                    gi = k0 // GROUP
                    s = tl.load(s_ptr + gi * N + offs_n, mask=mask_n, other=0.0)
                    if SCALAR_ZERO:
                        z = tl.full((BLOCK_N,), ZERO + 1024, tl.float16)
                    else:
                        z = (tl.load(z_ptr + gi * N + offs_n, mask=mask_n, other=0).to(tl.float32) + 1024.0).to(tl.float16)
                    w = (qf - z[None, None, :]) * s[None, None, :]
                else:  # one group per packed word (G >= 8 and both are powers of two, so no word straddles groups)
                    gi = (k0 + offs_j * 8) // GROUP
                    s = tl.load(s_ptr + gi[:, None] * N + offs_n[None, :], mask=mask_n[None, :], other=0.0)
                    if SCALAR_ZERO:
                        z = tl.full((BLOCK_K // 8, BLOCK_N), ZERO + 1024, tl.float16)
                    else:
                        z = (tl.load(z_ptr + gi[:, None] * N + offs_n[None, :], mask=mask_n[None, :], other=0)
                             .to(tl.float32) + 1024.0).to(tl.float16)
                    w = (qf - z[:, None, :]) * s[:, None, :]
                w = tl.reshape(w, (BLOCK_K, BLOCK_N))  # row-major: row 8j + i, as the X tile columns
            else:
                q = tl.load(qw_ptrs, mask=mask_n[None, :], other=0)
                q = (q >> shifts) & 0xF
                qf = (q | 0x6400).to(tl.int16).to(tl.float16, bitcast=True)
                if BLOCK_K <= GROUP:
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
            acc = tl.dot(a, w, acc)
            x_ptrs += BLOCK_K * stride_xk
            qw_ptrs += (BLOCK_K // 8) * N
        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
        ws_ptrs = ws_ptr + offs_m[:, None] * N + offs_n[None, :]
        _splitk_epilogue(acc, y_ptrs, ws_ptrs, M * N, cnt_ptr + pid, mask_m[:, None] & mask_n[None, :], pid_k,
                         SPLIT_K, 0)

    _GEMM_TILES = (  # BLOCK_M, BLOCK_N, BLOCK_K, num_warps
        (16, 32, 128, 4), (16, 64, 128, 4), (16, 64, 64, 4), (16, 128, 64, 4),
        (32, 32, 128, 4), (32, 64, 128, 4), (32, 64, 64, 4), (32, 128, 64, 4),
        (64, 64, 64, 4), (64, 64, 128, 4), (64, 128, 32, 4), (64, 128, 64, 4), (64, 128, 64, 8), (64, 256, 32, 8),
        (128, 64, 64, 4), (128, 128, 32, 4), (128, 128, 32, 8), (128, 128, 64, 8), (128, 256, 32, 8),
        (256, 128, 32, 8),
    )

    def _gemm_configs():
        cfgs = []
        for bm, bn, bk, nw in _GEMM_TILES:
            for packed in (0, 1):
                for sk in (1, 2, 4, SPLIT_K_MAX):
                    cfgs.append(triton.Config(
                        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8, "SPLIT_K": sk, "PACKED_LOAD": packed},
                        num_warps=nw, num_stages=2,
                    ))
        return cfgs

    def _prune_gemm_configs(configs, named_args, **kwargs):
        # Prune by the cache key (M_BUCKET, N, K) and by the probe results only, so the candidate set never depends on
        # call order.
        K, N, mb = named_args["K"], named_args["N"], named_args["M_BUCKET"]
        variants = GEMM_STATE["variants"]
        sms = GEMM_STATE["sm_count"] or 40
        big_tc = mb >= 512 and _dot_uses_tensor_cores()
        keep = []
        for c in configs:
            kw = c.kwargs
            bm, bn, bk, sk = kw["BLOCK_M"], kw["BLOCK_N"], kw["BLOCK_K"], kw["SPLIT_K"]
            if K % (bk * sk) or bm > mb:  # K-tiles must not cross the end of K (no K mask); no tiles taller than M
                continue
            if kw["PACKED_LOAD"] and not variants.get("packed_load"):
                continue
            if sk > 1:
                if mb > SPLIT_K_MAX_M_BUCKET or not variants.get("split_k"):
                    continue
                tiles = triton.cdiv(mb, bm) * triton.cdiv(N, bn)
                if tiles >= 2 * sms or tiles * sk > 8 * sms:  # split only grids that leave SMs idle
                    continue
            if big_tc and bm < 64:
                # big M with tensor-core MMA: small tiles are never best. Without tensor cores (fp32 FMA dot) big tiles
                # spill registers, so all tiles stay candidates there.
                continue
            keep.append(c)
        if keep:
            return keep
        return [c for c in configs
                if K % c.kwargs["BLOCK_K"] == 0 and c.kwargs["SPLIT_K"] == 1 and not c.kwargs["PACKED_LOAD"]]

    w4a16_gemm_autotuned = triton.autotune(
        configs=_gemm_configs(),
        key=["M_BUCKET", "N", "K"],
        prune_configs_by={"early_config_prune": _prune_gemm_configs},
    )(w4a16_gemm_kernel)

    @triton.jit
    def w4a16_gemv_kernel(
        x_ptr, qw_ptr, s_ptr, z_ptr, y_ptr, ws_ptr, cnt_ptr,
        N, K_PER_SPLIT,
        GROUP: tl.constexpr, SCALAR_ZERO: tl.constexpr, ZERO: tl.constexpr,
        SPLIT_K: tl.constexpr, REDUCE: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """M == 1 (decode): y[N] = x[K] @ W^T. No tl.dot (pure FMA; this regime is memory-bound), every packed
        int32 word is loaded exactly once, split-K over grid axis 1: program (n, k) handles K-range
        [k*K_PER_SPLIT, (k+1)*K_PER_SPLIT). Requires BLOCK_K <= GROUP (one scale/zero vector per K-chunk).
        The weight is dequantized in fp16 exactly like in the GEMM (w = fp16(fp16(q - z) * s)); x * w is accumulated in
        fp32. SPLIT_K > 1: ws is [SPLIT_K, N] fp32, cnt one zeroed int32 counter per BLOCK_N tile (REDUCE, see
        _splitk_epilogue)."""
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
            s = tl.load(s_ptr + gi * N + offs_n, mask=mask_n, other=0.0)
            if SCALAR_ZERO:
                z = tl.full((BLOCK_N,), ZERO + 1024, tl.float16)
            else:
                z = (tl.load(z_ptr + gi * N + offs_n, mask=mask_n, other=0).to(tl.float32) + 1024.0).to(tl.float16)
            for i in tl.static_range(8):  # nibble i of word j <-> k = k0 + 8j + i
                xi = tl.load(x_ptr + k0 + offs_j * 8 + i).to(tl.float32)
                # int4 -> fp16 without I2F: bits 0x6400 | q == fp16(1024 + q)
                qi = (((qp >> (4 * i)) & 0xF) | 0x6400).to(tl.int16).to(tl.float16, bitcast=True)
                w = (qi - z[None, :]) * s[None, :]  # fp16: (q - z) is exact, the product is rounded once
                acc += xi[:, None] * w.to(tl.float32)
        y = tl.sum(acc, axis=0)
        _splitk_epilogue(y, y_ptr + offs_n, ws_ptr + offs_n, N, cnt_ptr + pid_n, mask_n, pid_k, SPLIT_K, REDUCE)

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
        result = ("mma.sync" in ptx) or ("wgmma" in ptx)
    except Exception:  # fall back to the known version rule (triton PR #5066)
        result = torch.cuda.get_device_capability() >= (8, 0) or _triton_release() < (3, 3)
    GEMM_STATE["tensor_core_dot"] = result
    return result


def _m_bucket(M: int) -> int:
    return max(16, min(4096, 1 << max(0, M - 1).bit_length()))


def _zero_meta(zeros: int | Tensor) -> dict[str, object]:
    scalar = not isinstance(zeros, Tensor)
    return {"SCALAR_ZERO": scalar, "ZERO": int(zeros) if scalar else 0}


def _zero_key(zeros: int | Tensor) -> str:
    return f"zero={int(zeros)}" if not isinstance(zeros, Tensor) else f"zeros={str(zeros.dtype).replace('torch.', '')}"


def _is_capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


# ----------------------------- split-K workspace -----------------------------
_COUNTERS: dict[torch.device, list[Tensor]] = {}


def _counters(device: torch.device, n: int) -> Tensor:
    """Zeroed int32 tile counters of the in-kernel split-K reduction, persistent per device (every launch leaves them
    at 0 again). A grown buffer never replaces the old one in memory: a captured CUDA graph may still point at it.
    Not safe for concurrent split-K launches on several streams of one device."""
    bufs = _COUNTERS.setdefault(device, [])
    if bufs and bufs[-1].numel() >= n:
        return bufs[-1]
    if _is_capturing():
        raise RuntimeError("split-K counters must be allocated before CUDA graph capture (run one eager call first)")
    bufs.append(torch.zeros(max(n, 1 << 14), dtype=torch.int32, device=device))
    return bufs[-1]


# ----------------------------- GEMM (M > 1) -----------------------------
# fallback: zero-point kind -> reason, if the autotuned launch failed for that kind of call.
# variants: probe results for the optional GEMM variants ({} until the first GEMM call).
GEMM_STATE = {"fallback": {}, "variants": {}, "sm_count": None, "tensor_core_dot": None}
_SAFE_GEMM_META = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, SPLIT_K=1, PACKED_LOAD=0)
_PROBE_TILE = dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=64, GROUP_M=8)


def _pack_words(codes: Tensor) -> Tensor:
    """uint8 codes [N, K] -> int32 [K/8, N] in the shared layout, in PyTorch (independent of the Triton packer)."""
    shifts = 4 * torch.arange(8, device=codes.device, dtype=torch.int64)
    words = (codes.unflatten(1, (-1, 8)).long() << shifts).sum(dim=-1)
    words = torch.where(words >= 2**31, words - 2**32, words)
    return words.to(torch.int32).T.contiguous()


def _gemm_workspace(device: torch.device, M: int, N: int, split: bool, like: Tensor) -> tuple[Tensor, Tensor]:
    if not split:  # never read: every candidate config of this call has SPLIT_K == 1
        return like, like
    ws = torch.empty((SPLIT_K_MAX, M, N), device=device, dtype=torch.float32)
    return ws, _counters(device, triton.cdiv(M, 16) * triton.cdiv(N, 32))


def _launch_gemm_config(x2d, packed, scales, zeros, group_size, meta, num_warps=4, num_stages=2):
    """One launch of the raw GEMM kernel with an explicit config. Returns (y, compiled kernel)."""
    M, K = x2d.shape
    N = packed.shape[1]
    y = torch.empty((M, N), device=x2d.device, dtype=torch.float16)
    ws, cnt = _gemm_workspace(x2d.device, M, N, meta["SPLIT_K"] > 1, y)
    zmeta = _zero_meta(zeros)
    z_arg = scales if zmeta["SCALAR_ZERO"] else zeros  # never read with a scalar zero point
    grid = (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), meta["SPLIT_K"])
    ck = w4a16_gemm_kernel[grid](
        x2d, packed, scales, z_arg, y, ws, cnt, M, N, K, _m_bucket(M),
        x2d.stride(0), x2d.stride(1), y.stride(0), y.stride(1),
        GROUP=group_size, **zmeta, **meta, num_warps=num_warps, num_stages=num_stages,
    )
    return y, ck


@torch.no_grad()
def _probe_gemm_variants(device: torch.device) -> dict:
    """Compile and check the optional GEMM variants once per process on a small problem before they may enter the
    autotune space. A variant that fails to compile, disagrees with the PyTorch reference or is not reproducible
    (e.g. split-K counters not reset) is pruned and the reason is recorded, so it can neither take down the autotuned
    launch nor be picked for being fast but wrong."""
    status = GEMM_STATE["variants"]
    if status or _is_capturing():
        return status
    GEMM_STATE["sm_count"] = torch.cuda.get_device_properties(device).multi_processor_count
    gen = torch.Generator(device=device).manual_seed(0)
    n, k, m = 64, 512, 16
    codes = torch.randint(0, 16, (n, k), generator=gen, device=device, dtype=torch.uint8)
    packed = _pack_words(codes)
    x = torch.randn((m, k), generator=gen, device=device, dtype=torch.float16)
    cases = {  # variant -> [(meta overrides, group size)]
        "packed_load": [(dict(PACKED_LOAD=1, SPLIT_K=1), 128), (dict(PACKED_LOAD=1, SPLIT_K=1), 32)],
        "split_k": [(dict(PACKED_LOAD=0, SPLIT_K=4), 128), (dict(PACKED_LOAD=0, SPLIT_K=2), 32)],
    }
    errors = {}
    for name, runs in cases.items():
        ok = True
        for overrides, g in runs:
            scales = (torch.rand((k // g, n), generator=gen, device=device) / 32 + 1 / 64).half()
            zeros = torch.randint(0, 16, (k // g, n), generator=gen, device=device, dtype=torch.uint8)
            ref = F.linear(x.float(), dequantize_weight(packed, scales, zeros, g).float())
            try:
                meta = dict(_PROBE_TILE, **overrides)
                y1, _ = _launch_gemm_config(x, packed, scales, zeros, g, meta)
                y2, _ = _launch_gemm_config(x, packed, scales, zeros, g, meta)
                rel = float((y1.float() - ref).norm() / ref.norm())
                if not (rel < 2e-3 and torch.equal(y1, y2)):
                    ok = False
                    errors[name] = f"G={g}: rel err {rel:.2e}, reproducible={torch.equal(y1, y2)}"
            except Exception as e:  # does not compile / launch on this Triton+GPU
                ok = False
                errors[name] = f"G={g}: {type(e).__name__}: {str(e)[:300]}"
            if not ok:
                break
        status[name] = ok
    if errors:
        status["errors"] = errors
        print(f"[w4a16] GEMM variants disabled: {errors}", file=sys.stderr, flush=True)
    return status


def _gemm(x2d: Tensor, packed: Tensor, scales: Tensor, zeros: int | Tensor, group_size: int) -> Tensor:
    M, K = x2d.shape
    N = packed.shape[1]
    y = torch.empty((M, N), device=x2d.device, dtype=torch.float16)
    if M == 0:
        return y
    if K % 32:
        raise ValueError(f"the fused GEMM needs K divisible by 32, got K={K}")
    variants = _probe_gemm_variants(x2d.device)
    mb = _m_bucket(M)
    ws, cnt = _gemm_workspace(x2d.device, M, N, mb <= SPLIT_K_MAX_M_BUCKET and bool(variants.get("split_k")), y)
    zmeta = _zero_meta(zeros)
    z_arg = scales if zmeta["SCALAR_ZERO"] else zeros  # never read with a scalar zero point
    args = (x2d, packed, scales, z_arg, y, ws, cnt,
            M, N, K, mb, x2d.stride(0), x2d.stride(1), y.stride(0), y.stride(1))
    const = dict(GROUP=group_size, **zmeta)
    fkey = _zero_key(zeros)
    if fkey not in GEMM_STATE["fallback"]:
        try:
            grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]), META["SPLIT_K"])
            w4a16_gemm_autotuned[grid](*args, **const)
            return y
        except Exception as e:  # e.g. a config that does not compile on this Triton/GPU
            GEMM_STATE["fallback"][fkey] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[w4a16] autotuned launch failed for {fkey} -> fixed safe config. Reason:",
                  GEMM_STATE["fallback"][fkey], file=sys.stderr, flush=True)
    m = _SAFE_GEMM_META
    grid = (triton.cdiv(M, m["BLOCK_M"]) * triton.cdiv(N, m["BLOCK_N"]), 1)
    w4a16_gemm_kernel[grid](*args, **const, **m, num_warps=4, num_stages=2)
    return y


# ----------------------------- GEMV (M == 1) -----------------------------
# Own autotuner: every candidate is first checked against the torch reference, then timed. After tuning, launches go
# through the already compiled kernel (CompiledKernel[grid](*args)), which skips Triton's Python launch path (binder,
# cache key, backend construction) — that path costs ~100+ us per call on Colab's CPU, which would dominate eager
# decoding. The fast path is validated once per specialization (bit-exact vs the normal launch) before use.
GEMV_STATE = {"enabled": True, "fast_launch": True, "tuned": {}, "errors": [], "fast_ok": 0, "fast_failed": 0,
              "fallback_to_gemm": 0}
_GEMV_CFG = {}  # (N, K, group, zero kind) -> cfg dict | None (no valid config -> GEMM path)
_FAST = {}  # (kernel, constexprs, num_warps, specialization) -> CompiledKernel | None
_BENCH_BUFFERS: dict[str, Tensor] = {}
_MISSING = object()
_REDUCE_BLOCK = 1024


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
            for reduce in ((REDUCE_IN_KERNEL,) if sk == 1 else (REDUCE_IN_KERNEL, REDUCE_SEPARATE)):
                out.append(dict(BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk, REDUCE=reduce, num_warps=4))
    return out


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


def _host_ms(fn, device: torch.device, iters: int = 50, rounds: int = 3) -> float:
    """Wall-clock ms per call of back-to-back calls (no L2 flush): the host launch cost when the GPU keeps up."""
    fn()
    torch.cuda.synchronize(device)
    times = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1e3 / iters)
    return statistics.median(times)


def _spec_key(args) -> tuple:
    """What Triton 3.2 specializes a launch on besides constexprs: dtype and 16-byte alignment of tensors, integers
    equal to 1 or divisible by 16."""
    return tuple((a.dtype, a.data_ptr() % 16 == 0) if isinstance(a, Tensor) else (a == 1, a % 16 == 0) for a in args)


def _launch(kernel, grid, args, consts, num_warps, out_idx, fast=True) -> None:
    """Launch kernel[grid]; once a specialization has been launched normally and the direct CompiledKernel launch
    reproduced its outputs (args[i] for i in out_idx) bit for bit, call the CompiledKernel directly."""
    use_fast = fast and GEMV_STATE["fast_launch"]
    fkey = (id(kernel), tuple(consts.items()), num_warps, _spec_key(args))
    ck = _FAST.get(fkey) if use_fast else None
    if ck is not None:
        ck[grid](*args)
        return
    ck = kernel[grid](*args, **consts, num_warps=num_warps)
    if use_fast and fkey not in _FAST and not _is_capturing():
        _validate_fast(fkey, ck, grid, args, out_idx)


def _validate_fast(fkey, ck, grid, args, out_idx) -> None:
    """Re-launch the compiled kernel directly into fresh output buffers; enable the fast path only if bit-identical."""
    try:
        refs = [args[i].clone() for i in out_idx]
        args2 = list(args)
        for i in out_idx:
            args2[i] = torch.empty_like(args[i])
        ck[grid](*args2)
        if all(torch.equal(ref, args2[i]) for ref, i in zip(refs, out_idx)):
            _FAST[fkey] = ck
            GEMV_STATE["fast_ok"] += 1
        else:
            _FAST[fkey] = None  # remembered: this key always uses the normal Triton launch, no re-validation
            GEMV_STATE["fast_failed"] += 1
            _gemv_error("fast launch: result differs from the normal launch")
    except Exception as e:
        _FAST[fkey] = None
        GEMV_STATE["fast_failed"] += 1
        _gemv_error(f"fast launch: {type(e).__name__}: {str(e)[:200]}")


def _gemv_launch(cfg, x2, packed, scales, zeros, group_size, fast=True) -> Tensor:
    N, K = packed.shape[1], x2.shape[1]
    bn, sk = cfg["BLOCK_N"], cfg["SPLIT_K"]
    reduce = cfg.get("REDUCE", REDUCE_IN_KERNEL)
    zmeta = _zero_meta(zeros)
    z_arg = scales if zmeta["SCALAR_ZERO"] else zeros  # never read with a scalar zero point
    y = torch.empty((1, N), device=x2.device, dtype=torch.float16)
    if sk > 1:
        ws = torch.empty((sk, N), device=x2.device, dtype=torch.float32)
        cnt = _counters(x2.device, triton.cdiv(N, bn))
    else:
        ws = cnt = y  # never read without split-K
    grid = (triton.cdiv(N, bn), sk, 1)  # 3-D: CompiledKernel[grid] (fast path) reads grid[2]
    consts = dict(GROUP=group_size, **zmeta, SPLIT_K=sk, REDUCE=reduce, BLOCK_N=bn, BLOCK_K=cfg["BLOCK_K"])
    separate = sk > 1 and reduce == REDUCE_SEPARATE
    _launch(w4a16_gemv_kernel, grid, (x2, packed, scales, z_arg, y, ws, cnt, N, K // sk), consts,
            cfg["num_warps"], (5,) if separate else (4,), fast)
    if separate:
        _launch(_splitk_reduce_kernel, (triton.cdiv(N, _REDUCE_BLOCK), 1, 1), (ws, y, N),
                dict(SPLIT_K=sk, BLOCK=_REDUCE_BLOCK), 4, (1,), fast)
    return y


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
            run = lambda cfg=cfg: _gemv_launch(cfg, x2, packed, scales, zeros, group_size)
            y = run()  # compiles and validates the direct launch, so the timings below use the path decoding uses
            rel = float((y.float() - y_ref).norm() / y_ref.norm().clamp(min=1e-12))
            if not rel < tol:
                tried.append((cfg, "wrong", rel))
                continue
            t_gpu = _bench_cuda(run, x2.device, 3, 15)
            t_host = _host_ms(run, x2.device, 20, 3)
            if not torch.equal(run(), y):  # e.g. split-K counters that were not reset
                tried.append((cfg, "not reproducible", rel))
                continue
            score = max(t_gpu, t_host)
            tried.append((cfg, score, rel))
            if score < best_score:
                best = dict(cfg, t_gpu_ms=t_gpu, t_host_ms=t_host, score_ms=score, rel_err=rel)
                best_score = score
        except Exception as e:
            tried.append((cfg, f"{type(e).__name__}: {str(e)[:120]}", None))
    if not had_flush:
        _BENCH_BUFFERS.pop("l2", None)
    name = f"{N}x{K}|{_zero_key(zeros)}"
    rejected = [(c, r) for c, r, _ in tried if isinstance(r, str)]
    GEMV_STATE["tuned"][name] = (
        dict(best, candidates=len(tried), rejected=len(rejected)) if best else {"error": str(tried[:3])[:300]}
    )
    if rejected:
        _gemv_error(f"{name}: rejected {len(rejected)}/{len(tried)} candidates, first: {str(rejected[0])[:200]}")
    if best is None:
        _gemv_error(f"{name}: no valid GEMV config -> GEMM path")
    return best


def w4a16_gemv(x2, packed, scales, zeros, group_size):
    """x2[1, K] contiguous -> y[1, N]. Returns None if no valid GEMV config (caller falls back to the GEMM)."""
    key = (packed.shape[1], x2.shape[1], group_size, _zero_key(zeros))
    cfg = _GEMV_CFG.get(key, _MISSING)
    if cfg is _MISSING:
        if _is_capturing():  # cannot benchmark inside a CUDA-graph capture -> untuned but valid config
            cfg = dict(BLOCK_N=64, BLOCK_K=min(128, group_size), SPLIT_K=1, REDUCE=REDUCE_IN_KERNEL, num_warps=4)
        else:
            cfg = _gemv_tune(x2, packed, scales, zeros, group_size)
            _GEMV_CFG[key] = cfg
    if cfg is None:
        return None
    return _gemv_launch(cfg, x2, packed, scales, zeros, group_size)


def tuning_report() -> dict:
    """JSON-ready record of what this process chose: GEMM autotune configs per key, GEMV configs per shape, probe
    results, fallbacks and fast-launch counters."""
    if triton is None:
        return {"triton": None}
    gemm = []
    for key, cfg in sorted(getattr(w4a16_gemm_autotuned, "cache", {}).items(), key=lambda kv: str(kv[0])):
        key = list(key)
        gemm.append({
            "M_BUCKET": key[0], "N": key[1], "K": key[2], "arg_dtypes": [str(d) for d in key[3:]],
            **cfg.kwargs, "num_warps": cfg.num_warps, "num_stages": cfg.num_stages,
        })
    return {
        "triton": triton.__version__,
        "dot_uses_tensor_cores": GEMM_STATE["tensor_core_dot"],
        "gemm": {
            "autotuned": gemm,
            "fallback": dict(GEMM_STATE["fallback"]),
            "variants": dict(GEMM_STATE["variants"]),
            "sm_count": GEMM_STATE["sm_count"],
        },
        "gemv": {
            "enabled": GEMV_STATE["enabled"],
            "fast_launch": GEMV_STATE["fast_launch"],
            "tuned": dict(GEMV_STATE["tuned"]),
            "errors": list(GEMV_STATE["errors"]),
            "fast_ok": GEMV_STATE["fast_ok"],
            "fast_failed": GEMV_STATE["fast_failed"],
            "fallback_to_gemm": GEMV_STATE["fallback_to_gemm"],
        },
    }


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
    GEMM; both follow the formula above. This implementation also needs G to
    be a power of two and, for the GEMM, K divisible by 32 (the smallest K-tile).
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
        GEMV_STATE["fallback_to_gemm"] += 1
    return _gemm(x2d, packed, scales, zeros, group_size)
