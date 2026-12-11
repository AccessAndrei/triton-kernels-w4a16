"""Calibrate Llama with AWQ and pack asymmetric INT4 weights for W4Linear."""

import gc
import math
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Never

import torch
import triton
import triton.language as tl
from torch import Tensor, nn
from torch.nn import functional as F

from w4a16.kernels import weight_shape
from w4a16.linear import W4Linear
from w4a16.llama import llama_projection_paths


@dataclass(frozen=True)
class AWQConfig:
    """Batch size, scale search and clipping settings for AWQ calibration."""

    calib_batch: int = 8  # calibration samples per forward pass
    n_grid: int = 20  # exponents 0, 1/n_grid, ..., (n_grid-1)/n_grid
    duo_scaling: bool = True
    plain_grid: bool = False
    rtn_candidate: bool = False  # include the unscaled weights in the search
    apply_clip: bool = True
    clip_n_grid: int = 20
    clip_max_shrink: float = 0.5
    clip_n_tokens: int = 512
    seed: int = 0
    verbose: bool = True  # one line per decoder block on stderr


@torch.no_grad()
def pseudo_quantize_tensor(w: Tensor, group_size: int) -> Tensor:
    """Simulate INT4 quantization during the scale and clipping searches.

    Include zero in each group's range to handle one-sided and constant weights.
    Round scales to FP16 before computing codes, then restore the input dtype.
    """
    shape, dtype = w.shape, w.dtype
    wg = w.float().reshape(-1, group_size)
    w_max, w_min = wg.amax(1, keepdim=True).clamp(min=0), wg.amin(1, keepdim=True).clamp(max=0)
    sf = ((w_max - w_min).clamp(min=1e-5) * (1.0 / 15.0)).to(torch.float16).float()
    zero = torch.clamp(torch.floor(-w_min / sf + 0.5), 0, 15)
    q = torch.clamp(torch.floor(wg / sf + 0.5) + zero, 0, 15)
    return ((q - zero) * sf).reshape(shape).to(dtype)


@torch.no_grad()
def quantize_asymmetric(weight: Tensor, group_size: int) -> tuple[Tensor, Tensor, Tensor]:
    """Compute the PyTorch reference for asymmetric INT4 quantization.

    Return unpacked uint8 codes [N, K], FP16 scales [K/G, N] and uint8 zero
    points [K/G, N]. Each group covers G consecutive input channels.
    """
    n, k = weight.shape
    wg = weight.float().reshape(n, k // group_size, group_size)
    w_max, w_min = wg.amax(-1).clamp(min=0), wg.amin(-1).clamp(max=0)  # the range contains 0
    scales = ((w_max - w_min).clamp(min=1e-5) * (1.0 / 15.0)).to(torch.float16)
    sf = scales.float()
    zeros = torch.clamp(torch.floor(-w_min / sf + 0.5), 0, 15)
    codes = torch.clamp(torch.floor(wg / sf[..., None] + 0.5) + zeros[..., None], 0, 15)
    return (
        codes.reshape(n, k).to(torch.uint8).contiguous(),
        scales.T.contiguous(),
        zeros.T.contiguous().to(torch.uint8),
    )


@triton.jit
def quantize_pack_asymmetric_kernel(
    w_ptr, qw_ptr, s_ptr, z_ptr,
    N, stride_wn, stride_wk,
    GROUP: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Quantize one group of K channels for up to BLOCK_N output rows."""
    pid_n = tl.program_id(0)
    g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    row_ptr = w_ptr + offs_n[:, None] * stride_wn

    # Include zero in the range and use the scale rounded to its storage dtype.
    offs_k = g * GROUP + tl.arange(0, GROUP)
    w = tl.load(row_ptr + offs_k[None, :] * stride_wk, mask=mask_n[:, None], other=0.0).to(tl.float32)
    w_max = tl.maximum(tl.max(w, axis=1), 0.0)
    w_min = tl.minimum(tl.min(w, axis=1), 0.0)
    rng = tl.maximum(w_max - w_min, 1e-5)
    scale = rng * (1.0 / 15.0)
    scale = scale.to(tl.float16).to(tl.float32)
    zf = tl.div_rn(-w_min, scale)
    zero = tl.minimum(tl.maximum(tl.floor(zf + 0.5), 0.0), 15.0)
    tl.store(s_ptr + g * N + offs_n, scale.to(tl.float16), mask=mask_n)
    tl.store(z_ptr + g * N + offs_n, zero.to(tl.uint8), mask=mask_n)

    # Store eight consecutive K codes per int32, lowest four bits first.
    offs_j = tl.arange(0, GROUP // 8)
    packed = tl.zeros((BLOCK_N, GROUP // 8), dtype=tl.int32)
    for i in tl.static_range(8):
        kk = g * GROUP + offs_j * 8 + i
        wi = tl.load(row_ptr + kk[None, :] * stride_wk, mask=mask_n[:, None], other=0.0).to(tl.float32)
        qf = tl.div_rn(wi, scale[:, None])
        q = tl.minimum(tl.maximum(tl.floor(qf + 0.5) + zero[:, None], 0.0), 15.0).to(tl.int32)
        packed = packed | (q << (4 * i))
    rows = g * (GROUP // 8) + offs_j
    tl.store(qw_ptr + rows[None, :] * N + offs_n[:, None], packed, mask=mask_n[:, None])


def quantize_pack_asymmetric(weight: Tensor, group_size: int) -> tuple[Tensor, Tensor, Tensor]:
    """Pack CUDA weights [N, K] into int32 [K/8, N] with FP16 scales and uint8 zero points."""
    n, k = weight_shape(weight, group_size)
    packed = torch.empty((k // 8, n), dtype=torch.int32, device=weight.device)
    scales = torch.empty((k // group_size, n), dtype=torch.float16, device=weight.device)
    zeros = torch.empty((k // group_size, n), dtype=torch.uint8, device=weight.device)
    if n and k:
        block_n = max(8, min(32, 4096 // group_size))
        grid = (triton.cdiv(n, block_n), k // group_size)
        with torch.cuda.device(weight.device):
            quantize_pack_asymmetric_kernel[grid](
                weight, packed, scales, zeros, n, weight.stride(0), weight.stride(1),
                GROUP=group_size, BLOCK_N=block_n, num_warps=4,
            )
    return packed, scales, zeros


def _free_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()


class _StopForward(Exception):
    """Stop calibration before the first decoder block runs."""


@torch.no_grad()
def awq_capture_layer0_inputs(
    model: nn.Module, calibration_ids: Tensor, batch_size: int
) -> tuple[list[Tensor], dict[str, Any]]:
    """Capture hidden states and reuse the first batch's position and mask arguments."""
    device = model.model.embed_tokens.weight.device
    hidden: list[Tensor] = []
    layer_kw: dict[str, Any] = {}

    def capture(_layer: nn.Module, args: tuple[Tensor, ...], kwargs: dict[str, Any]) -> Never:
        states = args[0] if args else kwargs["hidden_states"]
        if not hidden:
            layer_kw.update(kwargs)
            layer_kw.pop("hidden_states", None)
        hidden.append(states.detach())
        raise _StopForward

    with model.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True):
        for i in range(0, calibration_ids.shape[0], batch_size):
            try:
                model(input_ids=calibration_ids[i:i + batch_size].to(device), use_cache=False)
            except _StopForward:
                pass
    if not hidden:
        raise RuntimeError("decoder layer 0 was not called")

    for key in ("past_key_value", "past_key_values"):
        if key in layer_kw:
            layer_kw[key] = None
    for key in ("use_cache", "output_attentions"):
        if key in layer_kw:
            layer_kw[key] = False
    return hidden, layer_kw


def _first(out: Tensor | tuple | list) -> Tensor:
    return out[0] if isinstance(out, (tuple, list)) else out


_FEAT_SOURCES = {
    "qkv": "self_attn.q_proj",
    "o": "self_attn.o_proj",
    "gate_up": "mlp.gate_proj",
    "down": "mlp.down_proj",
}


@torch.no_grad()
def awq_run_layer_collect(
    layer: nn.Module, inps: list[Tensor], layer_kw: dict[str, Any]
) -> tuple[dict[str, Tensor], list[Tensor]]:
    """Collect projection inputs and decoder outputs before modifying the layer."""
    feats = {k: [] for k in _FEAT_SOURCES}
    with ExitStack() as hooks:
        for key, path in _FEAT_SOURCES.items():
            def capture(
                _module: nn.Module, args: tuple[Tensor, ...], kwargs: dict[str, Tensor], name: str = key
            ) -> None:
                feats[name].append((args[0] if args else kwargs["input"]).detach())

            hooks.enter_context(layer.get_submodule(path).register_forward_pre_hook(capture, with_kwargs=True))
        outs = [_first(layer(x, **layer_kw)) for x in inps]
    return {k: torch.cat(v, 0) for k, v in feats.items()}, outs


@torch.no_grad()
def awq_search_scale(
    fn: Callable[[Tensor], Tensor],
    linears: Sequence[nn.Linear],
    x: Tensor,
    group_size: int,
    n_grid: int,
    batch: int,
    duo_scaling: bool = True,
    plain_grid: bool = False,
    rtn_candidate: bool = False,
) -> tuple[Tensor, str, float, float, float]:
    """Minimize output MSE over channel scales shared by the input projections.

    The duo grid uses both mean absolute activations and normalized weights.
    The plain grid uses activations alone. Return the best scale, grid name,
    exponent and MSE, plus the MSE of unscaled RTN for comparison.
    """
    K = x.shape[-1]
    chunks = x.split(batch)
    x_mean = torch.zeros(K, device=x.device, dtype=torch.float32)
    for c in chunks:
        x_mean += c.abs().float().reshape(-1, K).sum(0)
    x_mean /= x[..., 0].numel()
    W = torch.cat([linear.weight for linear in linears], 0)
    wa = W.abs().float().reshape(-1, group_size)
    w_mean = (wa / (wa.amax(1, keepdim=True) + 1e-6)).reshape(W.shape).mean(0)
    del W, wa

    orig = [linear.weight.clone() for linear in linears]
    ref = [fn(c) for c in chunks]
    n_el = sum(r.numel() for r in ref)

    def block_mse() -> float:
        err = torch.zeros((), device=x.device, dtype=torch.float64)
        for c, rf in zip(chunks, ref):
            err += (fn(c).float() - rf.float()).pow(2).sum().double()
        return float(err) / n_el

    grids = (["duo"] if duo_scaling else []) + (["plain"] if (plain_grid or not duo_scaling) else [])
    try:
        for linear, w0 in zip(linears, orig):
            linear.weight.data = pseudo_quantize_tensor(w0, group_size)
        rtn_err = block_mse()
        best_err, best_kind, best_ratio, best_s = float("inf"), "rtn", 0.0, torch.ones(K, device=x.device)
        if rtn_candidate and math.isfinite(rtn_err):
            best_err = rtn_err
        for kind in grids:
            for r in range(n_grid):
                ratio = r / n_grid
                if kind == "duo":
                    s = (x_mean.pow(ratio) / (w_mean.pow(1 - ratio) + 1e-4)).clamp(min=1e-4)
                else:
                    if r == 0:  # x_mean^0 == 1 -> exactly the RTN candidate, already measured
                        if rtn_err < best_err:
                            best_err, best_kind, best_ratio, best_s = rtn_err, "plain", 0.0, torch.ones(K, device=x.device)
                        continue
                    s = x_mean.pow(ratio).clamp(min=1e-4)
                s = s / (s.max() * s.min()).sqrt()
                s[~torch.isfinite(s)] = 1.0
                sv = s.view(1, -1)
                for linear, w0 in zip(linears, orig):
                    ws = (w0.float() * sv).to(w0.dtype)
                    linear.weight.data = (pseudo_quantize_tensor(ws, group_size).float() / sv).to(w0.dtype)
                err = block_mse()
                if err < best_err:
                    best_err, best_kind, best_ratio, best_s = err, kind, ratio, s.clone()
    finally:
        for linear, w0 in zip(linears, orig):
            linear.weight.data = w0
    return best_s, best_kind, best_ratio, best_err, rtn_err


@torch.no_grad()
def awq_apply_scale(prev: nn.Module, linears: Sequence[nn.Linear], s: Tensor) -> None:
    """Divide the preceding layer's output by s and multiply the next input columns by s."""
    s = s.float()
    if isinstance(prev, nn.Linear):
        n = s.numel()
        prev.weight.data[-n:] = (prev.weight.data[-n:].float() / s.view(-1, 1)).to(prev.weight.dtype)
        if prev.bias is not None:
            prev.bias.data[-n:] = (prev.bias.data[-n:].float() / s).to(prev.bias.dtype)
    else:  # RMSNorm / LayerNorm
        prev.weight.data = (prev.weight.data.float() / s).to(prev.weight.dtype)
        if getattr(prev, "bias", None) is not None:
            prev.bias.data = (prev.bias.data.float() / s).to(prev.bias.dtype)
    for linear in linears:
        linear.weight.data = (linear.weight.float() * s.view(1, -1)).to(linear.weight.dtype)


@torch.no_grad()
def awq_search_clip(
    w: Tensor, x: Tensor, group_size: int, n_grid: int = 20, max_shrink: float = 0.5, oc_batch: int = 512
) -> Tensor:
    """Find clipping bounds [N, K/G, 1] that minimize output MSE on rescaled activations."""
    co, K = w.shape
    ng = K // group_size
    xg = x.float().reshape(-1, ng, group_size).permute(1, 0, 2).contiguous()  # [ng, n, gs]
    best_all = []
    for b0 in range(0, co, oc_batch):
        wb = w[b0:b0 + oc_batch].float().reshape(-1, ng, group_size)  # [ob, ng, gs]
        org_max = wb.abs().amax(-1, keepdim=True)  # [ob, ng, 1]
        org_out = torch.bmm(xg, wb.permute(1, 2, 0))  # [ng, n, ob]
        best_max = org_max.clone()
        min_err = torch.full_like(org_max, float("inf"))
        for i in range(int(max_shrink * n_grid)):
            max_val = org_max * (1 - i / n_grid)
            q = pseudo_quantize_tensor(torch.clamp(wb, -max_val, max_val), group_size)
            err = (torch.bmm(xg, q.permute(1, 2, 0)) - org_out).pow(2).mean(1).t().unsqueeze(-1)  # [ob, ng, 1]
            better = err < min_err
            min_err[better] = err[better]
            best_max[better] = max_val[better]
        best_all.append(best_max)
    return torch.cat(best_all, 0)


@torch.no_grad()
def awq_apply_clip(lin: nn.Linear, max_val: Tensor) -> float:
    w = lin.weight.data
    co, K = w.shape
    wg = w.float().reshape(co, max_val.shape[1], -1)
    lin.weight.data = torch.clamp(wg, -max_val, max_val).reshape(co, K).to(w.dtype)
    return float((max_val / wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)).mean())


@torch.no_grad()
def awq_calibrate_model_(
    model: nn.Module, calibration_ids: Tensor, group_size: int, cfg: AWQConfig, scales_out: dict | None = None
) -> list[dict]:
    """Apply AWQ scales and optional clipping before packing the decoder weights.

    Record CPU FP32 scales by projection path in scales_out when requested.
    The effective weight is diag(output_scale) @ W @ diag(1 / input_scale).
    """
    gs, B = group_size, cfg.calib_batch
    if calibration_ids.dim() != 2 or calibration_ids.shape[0] % B:
        raise ValueError(f"calibration_ids must be [samples, tokens] with samples divisible by {B}, "
                         f"got {tuple(calibration_ids.shape)}")
    model.eval()
    inps, layer_kw = awq_capture_layer0_inputs(model, calibration_ids, B)
    attn_kw = {
        key: value for key, value in layer_kw.items()
        if key in ("attention_mask", "position_ids", "position_embeddings", "cache_position")
    }
    gen = torch.Generator().manual_seed(cfg.seed)
    log = []
    for li, layer in enumerate(model.model.layers):
        t0 = time.time()
        feats, outs = awq_run_layer_collect(layer, inps, layer_kw)
        sa, mlp = layer.self_attn, layer.mlp

        def attn_fn(c: Tensor, _sa: nn.Module = sa) -> Tensor:
            return _first(_sa(hidden_states=c, **attn_kw))

        qkv = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
        gate_up = ("mlp.gate_proj", "mlp.up_proj")
        groups = [("qkv", "input_layernorm", qkv, attn_fn)]
        # In grouped-query attention, the value and output dimensions differ.
        if sa.v_proj.weight.shape == sa.o_proj.weight.shape:
            groups.append(("o", "self_attn.v_proj", ("self_attn.o_proj",), sa.o_proj))
        groups.append(("gate_up", "post_attention_layernorm", gate_up, mlp))
        groups.append(("down", "mlp.up_proj", ("mlp.down_proj",), mlp.down_proj))

        # Search all groups on the original weights before applying any scales.
        rec = {"layer": li}
        found = []
        feat_scale = {}
        for name, prev_path, paths, fn in groups:
            linears = [layer.get_submodule(path) for path in paths]
            s, kind, ratio, err, rtn_err = awq_search_scale(
                fn, linears, feats[name], gs, cfg.n_grid, B, cfg.duo_scaling, cfg.plain_grid, cfg.rtn_candidate
            )
            found.append((prev_path, paths, linears, s))
            feat_scale[name] = s
            rec[f"best_{name}"] = kind if kind == "rtn" else f"{kind} {ratio:.2f}"
            rec[f"mse_{name}"] = err
            rec[f"rtn_over_awq_{name}"] = rtn_err / err if err > 0 else float("nan")

        for prev_path, paths, linears, s in found:
            prev = layer.get_submodule(prev_path)
            awq_apply_scale(prev, linears, s)
            if scales_out is not None:
                prefix = f"model.layers.{li}."
                s_cpu = s.detach().float().cpu()
                for path in paths:
                    scales_out.setdefault("input", {})[prefix + path] = s_cpu
                if isinstance(prev, nn.Linear):
                    scales_out.setdefault("output", {})[prefix + prev_path] = s_cpu

        if cfg.apply_clip:
            shrink = []
            for path, feat in (("self_attn.v_proj", "qkv"), ("self_attn.o_proj", "o"), ("mlp.gate_proj", "gate_up"),
                               ("mlp.up_proj", "gate_up"), ("mlp.down_proj", "down")):
                lin = layer.get_submodule(path)
                xf = feats[feat].reshape(-1, feats[feat].shape[-1])
                idx = torch.randperm(xf.shape[0], generator=gen)[: cfg.clip_n_tokens].to(xf.device)
                xs = xf[idx].float()
                if feat in feat_scale:
                    xs = xs / feat_scale[feat].view(1, -1)
                max_val = awq_search_clip(lin.weight.data, xs, gs, cfg.clip_n_grid, cfg.clip_max_shrink)
                shrink.append(awq_apply_clip(lin, max_val))
            rec["clip_mean_ratio"] = statistics.fmean(shrink)
        inps = outs  # next block sees the original fp16 block output
        del feats, found, feat_scale
        _free_memory()
        rec["time_s"] = time.time() - t0
        log.append(rec)
        if cfg.verbose:
            print(
                f"[AWQ] layer {li:2d} | best qkv={rec['best_qkv']} gate_up={rec['best_gate_up']} "
                f"down={rec['best_down']} | MSE RTN/AWQ: qkv x{rec['rtn_over_awq_qkv']:.2f} "
                f"gate_up x{rec['rtn_over_awq_gate_up']:.2f} down x{rec['rtn_over_awq_down']:.2f} | "
                f"clip {rec.get('clip_mean_ratio', 1.0):.3f} | {rec['time_s']:.1f}s",
                file=sys.stderr,
                flush=True,
            )
    del inps
    _free_memory()
    return log


@torch.no_grad()
def _check_layer(path: str, linear: nn.Linear, layer: W4Linear, group_size: int) -> None:
    """Check relative output error against the simulated quantized weights."""
    weight = linear.weight
    rng = torch.Generator(device=weight.device).manual_seed(0)
    x = torch.randn((5, linear.in_features), generator=rng, device=weight.device, dtype=weight.dtype)
    bias = None if linear.bias is None else linear.bias.float()
    y_ref = F.linear(x.float(), pseudo_quantize_tensor(weight, group_size).float(), bias)
    rel = float((layer(x).float() - y_ref).norm() / y_ref.norm().clamp_min(1e-12))
    if not rel < 5e-3:
        raise RuntimeError(f"{path}: W4Linear != pseudo-quantized reference (rel err {rel:.2e})")


@torch.no_grad()
def replace_projections_asymmetric(model: nn.Module, group_size: int, check: bool = True) -> None:
    """Replace decoder projections with W4Linear for AWQ and asymmetric RTN."""
    for path in llama_projection_paths(model):
        linear = model.get_submodule(path)
        packed, scales, zeros = quantize_pack_asymmetric(linear.weight, group_size)
        layer = W4Linear(packed, scales, zeros, group_size, bias=linear.bias).train(linear.training)
        if check and path.startswith("model.layers.0."):
            _check_layer(path, linear, layer, group_size)
        model.set_submodule(path, layer)
        del linear
    _free_memory()


def quantize_model(
    model: nn.Module, *, group_size: int, calibration_ids: Tensor, config: AWQConfig = AWQConfig()
) -> dict:
    """Quantize Llama in place and return projection scales and per-layer search metrics."""
    scales: dict = {}
    log = awq_calibrate_model_(model, calibration_ids, group_size, config, scales_out=scales)
    replace_projections_asymmetric(model, group_size)
    return {"input_scales": scales.get("input", {}), "output_scales": scales.get("output", {}), "layers": log}
