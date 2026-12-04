import gc
import math
import statistics
import sys
import time
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from w4a16.linear import W4Linear
from w4a16.llama import llama_projection_paths


import triton
import triton.language as tl


@dataclass(frozen=True)
class AWQConfig:
    """AWQ hyper-parameters from the notebook's CFG (AutoAWQ defaults)."""

    calib_batch: int = 8  # calibration samples per forward pass
    n_grid: int = 20  # scale search: a in {0, 1/n_grid, ..., (n_grid-1)/n_grid}
    duo_scaling: bool = True  # AutoAWQ grid s = mean|x|^a / mean|w_hat|^(1-a)
    plain_grid: bool = False  # also llm-awq's grid s = mean|x|^a (about 2x search time)
    rtn_candidate: bool = False  # s = 1 (plain round-to-nearest) is also a candidate
    apply_clip: bool = True
    clip_n_grid: int = 20
    clip_max_shrink: float = 0.5
    clip_n_tokens: int = 512
    seed: int = 0
    verbose: bool = True  # one line per decoder block on stderr


# ----------------------------- asymmetric INT4 (the format AWQ stores) -----------------------------
@torch.no_grad()
def pseudo_quantize_tensor(w: Tensor, group_size: int) -> Tensor:
    """Quantize -> dequantize with exactly the packed-weight math (used inside the AWQ search). Groups = last-dim chunks.

    The quantization range always contains 0: hi = max(max(w), 0), lo = min(min(w), 0).
    s = max(hi - lo, 1e-5) * fp32(1 / 15) stored in FP16, z = clamp(floor(-lo / s + 0.5), 0, 15),
    q = clamp(floor(w / s + 0.5) + z, 0, 15), w_hat = fp16((q - z) * s).
    Without the 0 an all-positive group got z = 0 with codes far above 15 (saturated at 15 * s = max - min), an
    all-negative group z > 15 (saturated at 0) and a constant group collapsed to ~1e-5. Groups with both signs are
    unchanged.
    """
    shape, dtype = w.shape, w.dtype
    wg = w.float().reshape(-1, group_size)
    w_max, w_min = wg.amax(1, keepdim=True).clamp(min=0), wg.amin(1, keepdim=True).clamp(max=0)
    sf = ((w_max - w_min).clamp(min=1e-5) * (1.0 / 15.0)).to(torch.float16).float()  # = CUDA's x / 15.0, on any device
    zero = torch.clamp(torch.floor(-w_min / sf + 0.5), 0, 15)
    q = torch.clamp(torch.floor(wg / sf + 0.5) + zero, 0, 15)
    return ((q - zero) * sf).reshape(shape).to(dtype)


@torch.no_grad()
def quantize_asymmetric(weight: Tensor, group_size: int) -> tuple[Tensor, Tensor, Tensor]:
    """W [N, K] -> codes uint8 [N, K] in 0..15, scales FP16 [K/G, N], zero points uint8 [K/G, N].

    The same math as pseudo_quantize_tensor (the notebook's ref_quantize_w4), so the packed layer reproduces the
    weights the search evaluated. Together with pack_codes it is the PyTorch reference of quantize_pack_asymmetric.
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
    pid_n = tl.program_id(0)
    g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    row_ptr = w_ptr + offs_n[:, None] * stride_wn

    # --- group statistics -> scale / zero point ---
    offs_k = g * GROUP + tl.arange(0, GROUP)
    w = tl.load(row_ptr + offs_k[None, :] * stride_wk, mask=mask_n[:, None], other=0.0).to(tl.float32)
    w_max = tl.maximum(tl.max(w, axis=1), 0.0)  # the range contains 0, as in pseudo_quantize_tensor
    w_min = tl.minimum(tl.min(w, axis=1), 0.0)
    rng = tl.maximum(w_max - w_min, 1e-5)
    scale = rng * (1.0 / 15.0)
    scale = scale.to(tl.float16).to(tl.float32)  # exactly the value that is stored
    zf = tl.div_rn(-w_min, scale)
    zero = tl.minimum(tl.maximum(tl.floor(zf + 0.5), 0.0), 15.0)
    tl.store(s_ptr + g * N + offs_n, scale.to(tl.float16), mask=mask_n)
    tl.store(z_ptr + g * N + offs_n, zero.to(tl.uint8), mask=mask_n)

    # --- quantize + pack: word j of the group holds k = 8j..8j+7, nibble i at bits 4i..4i+3 ---
    offs_j = tl.arange(0, GROUP // 8)
    packed = tl.zeros((BLOCK_N, GROUP // 8), dtype=tl.int32)
    for i in tl.static_range(8):
        kk = g * GROUP + offs_j * 8 + i
        wi = tl.load(row_ptr + kk[None, :] * stride_wk, mask=mask_n[:, None], other=0.0).to(tl.float32)
        qf = tl.div_rn(wi, scale[:, None] + tl.zeros_like(wi))
        q = tl.minimum(tl.maximum(tl.floor(qf + 0.5) + zero[:, None], 0.0), 15.0).to(tl.int32)
        packed = packed | (q << (4 * i))
    rows = g * (GROUP // 8) + offs_j
    tl.store(qw_ptr + rows[None, :] * N + offs_n[:, None], packed, mask=mask_n[:, None])


def quantize_pack_asymmetric(weight: Tensor, group_size: int) -> tuple[Tensor, Tensor, Tensor]:
    if weight.dim() != 2 or not weight.is_cuda or weight.dtype not in (torch.float16, torch.float32):
        raise ValueError(
            f"expected a CUDA FP16/FP32 weight [N, K], got {weight.dtype} {tuple(weight.shape)} on {weight.device}"
        )
    n, k = weight.shape
    if group_size < 8 or group_size & (group_size - 1) or k % group_size:
        raise ValueError(f"group_size={group_size} must be a power of two >= 8 that divides K={k}")
    if n and k and (n - 1) * weight.stride(0) + (k - 1) * weight.stride(1) >= 2**31:
        raise ValueError(f"weight {tuple(weight.shape)} with strides {weight.stride()} needs 64-bit offsets")
    packed = torch.empty((k // 8, n), dtype=torch.int32, device=weight.device)
    scales = torch.empty((k // group_size, n), dtype=torch.float16, device=weight.device)
    zeros = torch.empty((k // group_size, n), dtype=torch.uint8, device=weight.device)
    if n and k:
        block_n = max(8, min(32, 4096 // group_size))  # tile BLOCK_N x G of at most 4096 values (G=128: 32 rows)
        grid = (triton.cdiv(n, block_n), k // group_size)
        with torch.cuda.device(weight.device):
            quantize_pack_asymmetric_kernel[grid](
                weight, packed, scales, zeros, n, weight.stride(0), weight.stride(1),
                GROUP=group_size, BLOCK_N=block_n, num_warps=4,
            )
    return packed, scales, zeros


# ----------------------------- calibration -----------------------------
def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class _StopForward(Exception):
    pass


class _LayerInputCatcher(nn.Module):
    """Replaces decoder layer 0: stores its input hidden states + kwargs, then aborts the forward pass."""

    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        self.layer = layer
        self.hidden = []
        self.kwargs = None

    def forward(self, *args, **kwargs):
        hs = args[0] if args else kwargs.pop("hidden_states")
        self.hidden.append(hs.detach())
        if self.kwargs is None:
            self.kwargs = dict(kwargs)
        raise _StopForward

    def __getattr__(self, name):  # e.g. `attention_type` that some transformers versions read from layers
        try:
            return super().__getattr__(name)
        except AttributeError:
            layer = self.__dict__.get("_modules", {}).get("layer")
            if layer is None:
                raise
            return getattr(layer, name)


def _sanitize_layer_kwargs(kw):
    kw = dict(kw or {})
    for k in ("past_key_value", "past_key_values"):
        if k in kw:
            kw[k] = None
    if "use_cache" in kw:
        kw["use_cache"] = False
    if "output_attentions" in kw:
        kw["output_attentions"] = False
    return kw


def _first(out):
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def awq_capture_layer0_inputs(model: nn.Module, calibration_ids: Tensor, batch_size: int):
    device = model.model.embed_tokens.weight.device
    layers = model.model.layers
    catcher = _LayerInputCatcher(layers[0])
    layers[0] = catcher
    try:
        for i in range(0, calibration_ids.shape[0], batch_size):
            try:
                model(input_ids=calibration_ids[i:i + batch_size].to(device), use_cache=False)
            except _StopForward:
                pass
    finally:
        layers[0] = catcher.layer
    if catcher.kwargs is None:
        raise RuntimeError("decoder layer 0 was not called")
    return catcher.hidden, _sanitize_layer_kwargs(catcher.kwargs)


_FEAT_SOURCES = {"qkv": "self_attn.q_proj", "o": "self_attn.o_proj", "gate_up": "mlp.gate_proj", "down": "mlp.down_proj"}


@torch.no_grad()
def awq_run_layer_collect(layer: nn.Module, inps, layer_kw):
    """Runs the (original fp16) layer on all calibration chunks; returns inputs of its linear layers + layer outputs."""
    feats = {k: [] for k in _FEAT_SOURCES}
    hooks = []
    for key, path in _FEAT_SOURCES.items():
        def _hook(mod, args, kwargs, _key=key):
            feats[_key].append((args[0] if args else kwargs["input"]).detach())

        hooks.append(layer.get_submodule(path).register_forward_pre_hook(_hook, with_kwargs=True))
    try:
        outs = [_first(layer(x, **layer_kw)) for x in inps]
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(v, 0) for k, v in feats.items()}, outs


@torch.no_grad()
def awq_search_scale(fn, linears, x, group_size, n_grid, batch, duo_scaling=True, plain_grid=False, rtn_candidate=False):
    """Grid search of per-input-channel scales s shared by `linears` (whose input is x[n, L, K]).
    fn(x_chunk) = output of the module whose output we preserve.
    Candidates: AutoAWQ's duo grid s = mean|x|^a / mean|w_hat|^(1-a) (if duo_scaling), llm-awq's grid s = mean|x|^a
    (if plain_grid or not duo_scaling) and s = 1 (if rtn_candidate). The RTN error is always measured (diagnostic).
    Returns (best_s, best_kind, best_alpha, best_mse, rtn_mse)."""
    K = x.shape[-1]
    chunks = [x[i:i + batch] for i in range(0, x.shape[0], batch)]
    x_mean = torch.zeros(K, device=x.device, dtype=torch.float32)
    for c in chunks:
        x_mean += c.abs().float().reshape(-1, K).sum(0)
    x_mean /= x[..., 0].numel()
    W = torch.cat([l.weight.data for l in linears], 0)
    wa = W.abs().float().reshape(-1, group_size)
    w_mean = (wa / (wa.amax(1, keepdim=True) + 1e-6)).reshape(W.shape).mean(0)
    del W, wa

    orig = [l.weight.data.clone() for l in linears]
    ref = [fn(c) for c in chunks]
    n_el = sum(r.numel() for r in ref)

    def block_mse():
        err = torch.zeros((), device=x.device, dtype=torch.float64)
        for c, rf in zip(chunks, ref):
            err += (fn(c).float() - rf.float()).pow(2).sum().double()
        return float(err) / n_el

    grids = (["duo"] if duo_scaling else []) + (["plain"] if (plain_grid or not duo_scaling) else [])
    try:
        for l, w0 in zip(linears, orig):  # s = 1: plain RTN (diagnostic; a candidate only if rtn_candidate)
            l.weight.data = pseudo_quantize_tensor(w0, group_size)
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
                for l, w0 in zip(linears, orig):
                    ws = (w0.float() * sv).to(w0.dtype)  # what will really be stored
                    l.weight.data = (pseudo_quantize_tensor(ws, group_size).float() / sv).to(w0.dtype)
                err = block_mse()
                if err < best_err:
                    best_err, best_kind, best_ratio, best_s = err, kind, ratio, s.clone()
    finally:
        for l, w0 in zip(linears, orig):
            l.weight.data = w0
    return best_s, best_kind, best_ratio, best_err, rtn_err


@torch.no_grad()
def awq_apply_scale(prev, linears, s):
    """prev(x)/s feeds linears whose columns are multiplied by s -> identical fp function."""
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
    for l in linears:
        l.weight.data = (l.weight.data.float() * s.view(1, -1)).to(l.weight.dtype)


@torch.no_grad()
def awq_search_clip(w, x, group_size, n_grid=20, max_shrink=0.5, oc_batch=512):
    """w[co, K]; x[n_tok, K] (already divided by the AWQ scale). Returns best max|w| per group: [co, K//G, 1]."""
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
def awq_apply_clip(lin, max_val):
    w = lin.weight.data
    co, K = w.shape
    wg = w.float().reshape(co, max_val.shape[1], -1)
    lin.weight.data = torch.clamp(wg, -max_val, max_val).reshape(co, K).to(w.dtype)
    return float((max_val / wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)).mean())


@torch.no_grad()
def awq_calibrate_model_(
    model: nn.Module, calibration_ids: Tensor, group_size: int, cfg: AWQConfig, scales_out: dict | None = None
) -> list[dict]:
    """AWQ calibration in place (the notebook's awq_quantize_model_): searches & applies scales and clipping to the
    fp16 decoder layers. Weights stay fp16 here; int4 packing is done afterwards by replace_projections_asymmetric().

    If scales_out is a dict, it receives the applied scales as CPU fp32 tensors: scales_out["input"][path] = s for
    every projection whose input channels were multiplied by s, scales_out["output"][path] = s for every Linear
    whose output channels were divided by s (the `prev` of a group). The FP16-equivalent weight of a projection is then
    diag(output s) @ W @ diag(1 / input s), which is what the quantization error must be measured against."""
    gs, B = group_size, cfg.calib_batch
    if calibration_ids.dim() != 2 or calibration_ids.shape[0] % B:
        raise ValueError(f"calibration_ids must be [samples, tokens] with samples divisible by {B}, "
                         f"got {tuple(calibration_ids.shape)}")
    model.eval()
    inps, layer_kw = awq_capture_layer0_inputs(model, calibration_ids, B)
    attn_kw = {k: v for k, v in layer_kw.items() if k in ("attention_mask", "position_ids", "position_embeddings", "cache_position")}
    gen = torch.Generator().manual_seed(cfg.seed)
    log = []
    for li, layer in enumerate(model.model.layers):
        t0 = time.time()
        feats, outs = awq_run_layer_collect(layer, inps, layer_kw)
        sa, mlp = layer.self_attn, layer.mlp

        def attn_fn(c, _sa=sa):
            return _first(_sa(hidden_states=c, **attn_kw))

        groups = [dict(name="qkv", prev="input_layernorm", linears=["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                       feat="qkv", fn=attn_fn)]
        if sa.v_proj.weight.shape == sa.o_proj.weight.shape:  # MHA only (Llama-3.2-1B is GQA -> skipped, as in AutoAWQ)
            groups.append(dict(name="o", prev="self_attn.v_proj", linears=["self_attn.o_proj"], feat="o", fn=sa.o_proj))
        groups.append(dict(name="gate_up", prev="post_attention_layernorm", linears=["mlp.gate_proj", "mlp.up_proj"],
                           feat="gate_up", fn=mlp))
        groups.append(dict(name="down", prev="mlp.up_proj", linears=["mlp.down_proj"], feat="down", fn=mlp.down_proj))
        for g in groups:
            g["prev_path"], g["linear_paths"] = g["prev"], g["linears"]
            g["prev"] = layer.get_submodule(g["prev"])
            g["linears"] = [layer.get_submodule(path) for path in g["linears"]]

        rec = dict(layer=li)
        found = []
        for g in groups:  # 1) search every group on the ORIGINAL weights
            s, kind, ratio, err, rtn_err = awq_search_scale(g["fn"], g["linears"], feats[g["feat"]], gs, cfg.n_grid, B,
                                                            cfg.duo_scaling, cfg.plain_grid, cfg.rtn_candidate)
            found.append((g, s))
            rec[f"best_{g['name']}"] = kind if kind == "rtn" else f"{kind} {ratio:.2f}"
            rec[f"mse_{g['name']}"] = err
            rec[f"rtn_over_awq_{g['name']}"] = (rtn_err / err) if err > 0 else float("nan")
        feat_scale = {}
        for g, s in found:  # 2) apply scales
            awq_apply_scale(g["prev"], g["linears"], s)
            feat_scale[g["feat"]] = s
            if scales_out is not None:
                prefix = f"model.layers.{li}."
                s_cpu = s.detach().float().cpu()
                for path in g["linear_paths"]:
                    scales_out.setdefault("input", {})[prefix + path] = s_cpu
                if isinstance(g["prev"], nn.Linear):
                    scales_out.setdefault("output", {})[prefix + g["prev_path"]] = s_cpu
        if cfg.apply_clip:  # 3) clipping (q/k skipped as in AutoAWQ)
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
            _log(f"[AWQ] layer {li:2d} | best qkv={rec['best_qkv']} gate_up={rec['best_gate_up']} "
                 f"down={rec['best_down']} | MSE RTN/AWQ: qkv x{rec['rtn_over_awq_qkv']:.2f} "
                 f"gate_up x{rec['rtn_over_awq_gate_up']:.2f} down x{rec['rtn_over_awq_down']:.2f} | "
                 f"clip {rec.get('clip_mean_ratio', 1.0):.3f} | {rec['time_s']:.1f}s")
    del inps
    _free_memory()
    return log


# ----------------------------- packing + layer replacement -----------------------------
@torch.no_grad()
def _check_layer(path: str, linear: nn.Linear, layer: W4Linear, group_size: int) -> None:
    """The real int4 layer must equal the AWQ-simulated (pseudo-quantized) layer."""
    weight = linear.weight
    rng = torch.Generator(device=weight.device).manual_seed(0)
    x = torch.randn((5, linear.in_features), generator=rng, device=weight.device, dtype=weight.dtype)
    bias = None if linear.bias is None else linear.bias.float()
    y_ref = F.linear(x.float(), pseudo_quantize_tensor(weight, group_size).float(), bias)
    rel = float((layer(x).float() - y_ref).norm() / y_ref.norm())
    if not rel < 5e-3:
        raise RuntimeError(f"{path}: W4Linear != pseudo-quantized reference (rel err {rel:.2e})")


@torch.no_grad()
def replace_projections_asymmetric(model: nn.Module, group_size: int, check: bool = True) -> None:
    """Quantize + pack every projection with the fused asymmetric kernel and swap in W4Linear (the notebook's
    replace_linears_with_w4). Used by AWQ after calibration and, on the original weights, by asymmetric RTN."""
    for path in llama_projection_paths(model):
        linear = model.get_submodule(path)
        packed, scales, zeros = quantize_pack_asymmetric(linear.weight, group_size)
        layer = W4Linear(packed, scales, zeros, group_size, bias=linear.bias).train(linear.training)
        if check and path.startswith("model.layers.0."):
            _check_layer(path, linear, layer, group_size)
        model.set_submodule(path, layer)
        del linear
    _free_memory()


_replace_projections = replace_projections_asymmetric  # previous name


def quantize_model(
    model: nn.Module, *, group_size: int, calibration_ids: Tensor, config: AWQConfig = AWQConfig()
) -> dict:
    """Calibrate with token IDs and replace Llama projections in place.

    Returns {"input_scales", "output_scales", "layers"}: the applied AWQ scales per projection path (CPU fp32, see
    awq_calibrate_model_) and the per-layer search log (scalars only)."""
    scales: dict = {}
    log = awq_calibrate_model_(model, calibration_ids, group_size, config, scales_out=scales)
    replace_projections_asymmetric(model, group_size)
    return {"input_scales": scales.get("input", {}), "output_scales": scales.get("output", {}), "layers": log}
