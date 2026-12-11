"""Triton W4A16 matrix multiplication for Llama projections.

GEMM uses tl.dot for batches. GEMV reduces one activation row for decode.
Both unpack INT4 weights in registers, dequantize in FP16 and accumulate
in FP32. Split-K partitions the reduction across thread blocks.
"""

import statistics
import time
from collections.abc import Callable
from functools import cache
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from w4a16.kernels import validate_group_size
from w4a16.reference import dequantize_weight, pack_reference

# CPU tests use the layer's buffers and reference operations without launching Triton.
try:
    import triton
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None

REDUCE_IN_KERNEL = 0
REDUCE_SEPARATE = 1
SPLIT_K_MAX = 8  # largest GEMM split; the GEMM workspace is [SPLIT_K_MAX, M, N] fp32
SPLIT_K_MAX_M_BUCKET = 64  # GEMM split-K only for M <= 64 (memory-bound, too few tiles)


if triton is not None:
    import triton.language as tl
    from triton.runtime.errors import OutOfResources

    @triton.jit
    def _splitk_epilogue(
        acc, y_ptrs, ws_ptrs, ws_stride, cnt_ptr, mask, pid_k,
        SPLIT_K: tl.constexpr, REDUCE: tl.constexpr,
    ):
        """Write an FP16 output tile or store FP32 partial sums for split-K.

        For in-kernel reduction, the barrier publishes the entire tile before
        the atomic increment. The last block reads partials in split order
        with L1 bypassed and resets the counter for the next launch.
        """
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
        """Sum FP32 partials in split order and store the result in FP16."""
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
        """Compute one tile of X @ W.T, optionally over a slice of K.

        Each word holds eight consecutive weights along K. PACKED_LOAD
        selects a single load per word or one address per code. The tuner
        only selects tiles where BLOCK_K * SPLIT_K divides K.
        """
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

    def _gemm_configs() -> list[triton.Config]:
        cfgs = []
        for bm, bn, bk, nw in _GEMM_TILES:
            for packed in (0, 1):
                for sk in (1, 2, 4, SPLIT_K_MAX):
                    cfgs.append(triton.Config(
                        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8, "SPLIT_K": sk, "PACKED_LOAD": packed},
                        num_warps=nw, num_stages=2,
                    ))
        return cfgs

    def _prune_gemm_configs(
        configs: list[triton.Config], named_args: dict, **kwargs: Any
    ) -> list[triton.Config]:
        """Keep valid K tiles and split small grids across idle SMs."""
        K, N, mb = named_args["K"], named_args["N"], named_args["M_BUCKET"]
        # The smallest tile with BLOCK_K=32 has BLOCK_M=64, even for shorter inputs.
        if mb < 64 and K % 64:
            return [
                c for c in configs
                if c.kwargs["BLOCK_K"] == 32 and c.kwargs["SPLIT_K"] == 1 and not c.kwargs["PACKED_LOAD"]
            ]
        sms = GEMM_STATE["sm_count"]
        big_tc = mb >= 512 and _dot_uses_tensor_cores()
        keep = []
        for c in configs:
            kw = c.kwargs
            bm, bn, bk, sk = kw["BLOCK_M"], kw["BLOCK_N"], kw["BLOCK_K"], kw["SPLIT_K"]
            if K % (bk * sk) or bm > mb:
                continue
            if sk > 1:
                if mb > SPLIT_K_MAX_M_BUCKET:
                    continue
                tiles = triton.cdiv(mb, bm) * triton.cdiv(N, bn)
                if tiles >= 2 * sms or tiles * sk > 8 * sms:  # split only grids that leave SMs idle
                    continue
            if big_tc and bm < 64:
                # Larger tiles improve tensor core utilization for long sequences.
                continue
            keep.append(c)
        return keep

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
        """Compute one block of the decode output using FP32 reductions.

        Each K chunk shares a scale and zero point per output channel.
        BLOCK_K divides the group size, so a chunk never crosses a group.
        """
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


@cache
def _dot_uses_tensor_cores() -> bool:
    """Check the compiled dot instruction on the active GPU."""
    a = torch.randn(32, 32, device="cuda", dtype=torch.float16)
    b = torch.randn(32, 32, device="cuda", dtype=torch.float16)
    c = torch.empty(32, 32, device="cuda", dtype=torch.float32)
    ptx = _dot_probe_kernel[(1,)](a, b, c, BLOCK=32).asm["ptx"]
    result = "mma.sync" in ptx or "wgmma" in ptx
    GEMM_STATE["tensor_core_dot"] = result
    return result


def _m_bucket(M: int) -> int:
    return max(16, min(4096, 1 << max(0, M - 1).bit_length()))


def _zero_meta(zeros: int | Tensor) -> dict[str, object]:
    scalar = not isinstance(zeros, Tensor)
    return {"SCALAR_ZERO": scalar, "ZERO": int(zeros) if scalar else 0}


def _zero_key(zeros: int | Tensor) -> str:
    return f"zero={int(zeros)}" if not isinstance(zeros, Tensor) else f"zeros={str(zeros.dtype).replace('torch.', '')}"


_COUNTERS: dict[torch.device, list[Tensor]] = {}


def _counters(device: torch.device, n: int) -> Tensor:
    """Reuse zeroed counters on one stream per device.

    Keep each allocation alive while captured graphs can reference it.
    """
    bufs = _COUNTERS.setdefault(device, [])
    if bufs and bufs[-1].numel() >= n:
        return bufs[-1]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("split-K counters must be allocated before CUDA graph capture (run one eager call first)")
    bufs.append(torch.zeros(max(n, 1 << 14), dtype=torch.int32, device=device))
    return bufs[-1]


GEMM_STATE = {"variants": {}, "sm_count": None, "tensor_core_dot": None}
_PROBE_TILE = dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=64, GROUP_M=8)


def _gemm_workspace(device: torch.device, M: int, N: int, split: bool, like: Tensor) -> tuple[Tensor, Tensor]:
    if not split:  # never read: every candidate config of this call has SPLIT_K == 1
        return like, like
    ws = torch.empty((SPLIT_K_MAX, M, N), device=device, dtype=torch.float32)
    return ws, _counters(device, triton.cdiv(M, 16) * triton.cdiv(N, 32))


def _launch_gemm_config(
    x2d: Tensor, packed: Tensor, scales: Tensor, zeros: int | Tensor, group_size: int,
    meta: dict[str, int], num_warps: int = 4, num_stages: int = 2,
) -> tuple[Tensor, Any]:
    """Launch a specific GEMM tile and return its output and compiled kernel."""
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
def _probe_gemm_variants(device: torch.device) -> None:
    """Check packed loads and split-K against PyTorch before the first autotune."""
    if GEMM_STATE["variants"]:
        return
    GEMM_STATE["sm_count"] = torch.cuda.get_device_properties(device).multi_processor_count
    gen = torch.Generator(device=device).manual_seed(0)
    n, k, m = 64, 512, 16
    codes = torch.randint(0, 16, (n, k), generator=gen, device=device, dtype=torch.uint8)
    packed = pack_reference(codes)
    x = torch.randn((m, k), generator=gen, device=device, dtype=torch.float16)
    cases = {  # variant -> [(meta overrides, group size)]
        "packed_load": [(dict(PACKED_LOAD=1, SPLIT_K=1), 128), (dict(PACKED_LOAD=1, SPLIT_K=1), 32)],
        "split_k": [(dict(PACKED_LOAD=0, SPLIT_K=4), 128), (dict(PACKED_LOAD=0, SPLIT_K=2), 32)],
    }
    for name, runs in cases.items():
        for overrides, g in runs:
            scales = (torch.rand((k // g, n), generator=gen, device=device) / 32 + 1 / 64).half()
            zeros = torch.randint(0, 16, (k // g, n), generator=gen, device=device, dtype=torch.uint8)
            ref = F.linear(x.float(), dequantize_weight(packed, scales, zeros, g).float())
            meta = dict(_PROBE_TILE, **overrides)
            y1, _ = _launch_gemm_config(x, packed, scales, zeros, g, meta)
            y2, _ = _launch_gemm_config(x, packed, scales, zeros, g, meta)
            rel = float((y1.float() - ref).norm() / ref.norm())
            if not (rel < 2e-3 and torch.equal(y1, y2)):
                raise RuntimeError(f"GEMM probe failed for {name}, group size {g}, relative error {rel:.2e}")
    GEMM_STATE["variants"] = dict.fromkeys(cases, True)


def _gemm(x2d: Tensor, packed: Tensor, scales: Tensor, zeros: int | Tensor, group_size: int) -> Tensor:
    M, K = x2d.shape
    N = packed.shape[1]
    y = torch.empty((M, N), device=x2d.device, dtype=torch.float16)
    if M == 0:
        return y
    if K % 32:
        raise ValueError(f"the fused GEMM needs K divisible by 32, got K={K}")
    _probe_gemm_variants(x2d.device)
    mb = _m_bucket(M)
    ws, cnt = _gemm_workspace(x2d.device, M, N, mb <= SPLIT_K_MAX_M_BUCKET, y)
    zmeta = _zero_meta(zeros)
    z_arg = scales if zmeta["SCALAR_ZERO"] else zeros  # never read with a scalar zero point
    args = (x2d, packed, scales, z_arg, y, ws, cnt,
            M, N, K, mb, x2d.stride(0), x2d.stride(1), y.stride(0), y.stride(1))

    def grid(meta: dict[str, int]) -> tuple[int, int]:
        return triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), meta["SPLIT_K"]

    w4a16_gemm_autotuned[grid](*args, GROUP=group_size, **zmeta)
    return y


# Cache the selected tile per projection and the compiled kernel per specialization.
_GEMV_CFG: dict[tuple, dict] = {}
_FAST: dict[tuple, Any] = {}
_GEMV_ERRORS: list[str] = []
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


def _bench_cuda(fn: Callable[[], Tensor], l2: Tensor, warmup: int = 3, iters: int = 15) -> float:
    """Median GPU time in ms with a cache flush before each timed launch."""
    device = l2.device
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2.zero_()
        start[i].record()
        fn()
        end[i].record()
    torch.cuda.synchronize(device)
    return statistics.median(a.elapsed_time(b) for a, b in zip(start, end))


def _host_ms(fn: Callable[[], Tensor], device: torch.device, iters: int = 20, rounds: int = 3) -> float:
    """Median wall time in ms per call for consecutive launches with a warm cache."""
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


def _spec_key(args: tuple) -> tuple:
    """Triton 3.2 specialization keys for tensor alignment, dtype and integer arguments."""
    return tuple((a.dtype, a.data_ptr() % 16 == 0) if isinstance(a, Tensor) else (a == 1, a % 16 == 0) for a in args)


def _launch(
    kernel: Any, grid: tuple[int, int, int], args: tuple, consts: dict,
    num_warps: int, out_idx: int, fast: bool,
) -> None:
    """Validate a direct launch once before reusing the compiled specialization."""
    key = (id(kernel), tuple(consts.items()), num_warps, _spec_key(args))
    if fast and key in _FAST:
        _FAST[key][grid](*args)
        return

    compiled = kernel[grid](*args, **consts, num_warps=num_warps)
    if not fast:
        return

    direct = list(args)
    direct[out_idx] = torch.empty_like(args[out_idx])
    compiled[grid](*direct)
    if not torch.equal(args[out_idx], direct[out_idx]):
        raise RuntimeError("Direct GEMV launch disagrees with the Triton launch")
    _FAST[key] = compiled


def _gemv_launch(
    cfg: dict, x2: Tensor, packed: Tensor, scales: Tensor, zeros: int | Tensor,
    group_size: int, fast: bool = True,
) -> Tensor:
    N, K = packed.shape[1], x2.shape[1]
    bn, sk = cfg["BLOCK_N"], cfg["SPLIT_K"]
    reduce = cfg["REDUCE"]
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
            cfg["num_warps"], 5 if separate else 4, fast)
    if separate:
        _launch(_splitk_reduce_kernel, (triton.cdiv(N, _REDUCE_BLOCK), 1, 1), (ws, y, N),
                dict(SPLIT_K=sk, BLOCK=_REDUCE_BLOCK), 4, 1, fast)
    return y


@torch.no_grad()
def _gemv_tune(
    x2: Tensor, packed: Tensor, scales: Tensor, zeros: int | Tensor, group_size: int,
) -> dict:
    """Choose the fastest accurate, reproducible tile by the slower of GPU and host time."""
    N, K = packed.shape[1], x2.shape[1]
    name = f"{N}x{K}|{_zero_key(zeros)}"
    y_ref = F.linear(x2.float(), dequantize_weight(packed, scales, zeros, group_size).float())
    candidates = _gemv_candidates(N, K, group_size)
    l2 = torch.empty(64 * 2**20, dtype=torch.int8, device=x2.device)
    rejected = []
    best = None
    for cfg in candidates:
        def run() -> Tensor:
            return _gemv_launch(cfg, x2, packed, scales, zeros, group_size)

        try:
            y = run()
        except OutOfResources as error:
            rejected.append(f"{cfg}: {error}")
            continue
        rel = float((y.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-12))
        if not rel < 2e-3:
            rejected.append(f"{cfg}: relative error {rel:.2e}")
            continue
        t_gpu = _bench_cuda(run, l2)
        t_host = _host_ms(run, x2.device)
        if not torch.equal(run(), y):
            rejected.append(f"{cfg}: inconsistent outputs")
            continue
        score = max(t_gpu, t_host)
        if best is None or score < best["score_ms"]:
            best = dict(cfg, t_gpu_ms=t_gpu, t_host_ms=t_host, score_ms=score, rel_err=rel)

    if best is None:
        raise RuntimeError(f"No valid GEMV configuration for {name}: {rejected[:1]}")
    if rejected:
        _GEMV_ERRORS.append(f"{name}: rejected {len(rejected)}/{len(candidates)} candidates, first: {rejected[0]}")
    return dict(best, candidates=len(candidates), rejected=len(rejected))


def w4a16_gemv(
    x2: Tensor, packed: Tensor, scales: Tensor, zeros: int | Tensor, group_size: int,
) -> Tensor:
    """Multiply a single contiguous activation row [1, K] by the packed weights."""
    key = (packed.shape[1], x2.shape[1], group_size, _zero_key(zeros))
    if key not in _GEMV_CFG:
        _GEMV_CFG[key] = _gemv_tune(x2, packed, scales, zeros, group_size)
    return _gemv_launch(_GEMV_CFG[key], x2, packed, scales, zeros, group_size)


def tuning_report() -> dict:
    """Report the configurations and validation results for completed launches."""
    if triton is None:
        return {"triton": None}
    gemm = []
    for key, cfg in sorted(w4a16_gemm_autotuned.cache.items(), key=lambda kv: str(kv[0])):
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
            "fallback": {},
            "variants": dict(GEMM_STATE["variants"]),
            "sm_count": GEMM_STATE["sm_count"],
        },
        "gemv": {
            "enabled": True,
            "fast_launch": True,
            "tuned": {f"{n}x{k}|{zero}": cfg.copy() for (n, k, _, zero), cfg in _GEMV_CFG.items()},
            "errors": list(_GEMV_ERRORS),
            "fast_ok": len(_FAST),
            "fast_failed": 0,
            "fallback_to_gemm": 0,
        },
    }


def linear_w4a16(
    x2d: Tensor,
    packed: Tensor,
    scales: Tensor,
    zeros: int | Tensor,
    group_size: int,
) -> Tensor:
    """Return FP16 X @ W.T for activations [M, K] and packed weights [K/8, N].

    Packed weights, scales and tensor zero points must be contiguous.
    Each group of G input channels uses an FP16 scale and a scalar or
    grouped integer zero point. Both paths compute FP16(FP16(q - z) * scale)
    before accumulating in FP32. One row uses GEMV. GEMM requires K % 32 == 0.
    """
    if triton is None:
        raise RuntimeError("linear_w4a16 needs Triton and a CUDA GPU")
    M, K = x2d.shape
    N = packed.shape[1]
    if x2d.dtype != torch.float16 or scales.dtype != torch.float16:
        raise ValueError(f"FP16 activations and scales expected, got {x2d.dtype} and {scales.dtype}")
    validate_group_size(K, group_size)
    if packed.shape[0] * 8 != K or scales.shape != (K // group_size, N):
        raise ValueError(
            f"shapes do not match: x {tuple(x2d.shape)}, packed {tuple(packed.shape)}, scales {tuple(scales.shape)}"
        )
    if isinstance(zeros, Tensor) and (zeros.is_floating_point() or zeros.shape != scales.shape):
        raise ValueError(f"zero points must be an int or an integer [K/G, N] tensor, got {zeros.dtype} {tuple(zeros.shape)}")
    if M == 1:
        return w4a16_gemv(x2d.contiguous(), packed, scales, zeros, group_size)
    return _gemm(x2d, packed, scales, zeros, group_size)
