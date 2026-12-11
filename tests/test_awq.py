import copy
import unittest

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from tests.test_kernels import GROUP_SIZE, pack_reference
from w4a16.kernels.quantize_pack import pack_codes
from w4a16.linear import W4Linear
from w4a16.llama import llama_projection_paths
from w4a16.methods import quantize_model
from w4a16.methods.awq.quantize import (
    AWQConfig,
    _replace_projections,
    awq_apply_scale,
    awq_calibrate_model_,
    pseudo_quantize_tensor,
    quantize_asymmetric,
    quantize_pack_asymmetric,
)
from w4a16.reference import dequantize_weight

BUFFERS = ("packed", "scales", "zeros")


def _tiny_llama(dtype: torch.dtype = torch.float16, layers: int = 2) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=32, hidden_size=128, intermediate_size=256,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).cuda().to(dtype).eval()
    model.tie_weights()
    return model


def _group_scales(weight: Tensor, group_size: int) -> Tensor:
    """The FP16 scale of every weight's group, [N, K] (from the PyTorch reference)."""
    _, scales, _ = quantize_asymmetric(weight, group_size)
    return scales.T.float().repeat_interleave(group_size, dim=1)


def _llama_like_weight(n: int, k: int, seed: int = 0) -> Tensor:
    """FP16 weights at the scale of Llama projections with outlier input channels, as after AWQ."""
    rng = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn((n, k), generator=rng, device="cuda") * 0.02
    weight[:, 5::67] *= 10
    return weight.half()


def _reference(weight: Tensor, group_size: int) -> tuple[Tensor, Tensor, Tensor]:
    """The previous AWQ path: PyTorch codes and words built independently of the Triton kernels."""
    codes, scales, zeros = quantize_asymmetric(weight, group_size)
    return pack_reference(codes), scales, zeros


class AWQTests(unittest.TestCase):
    def test_packed_codes_dequantize_to_the_weights_the_search_evaluated(self) -> None:
        rng = torch.Generator(device="cuda").manual_seed(0)
        weight = torch.randn((96, 2 * GROUP_SIZE), generator=rng, device="cuda").half() * 0.02
        weight[:, 3] *= 50  # an outlier input channel

        codes, scales, zeros = quantize_asymmetric(weight, GROUP_SIZE)

        self.assertEqual((codes.dtype, tuple(codes.shape)), (torch.uint8, (96, 2 * GROUP_SIZE)))
        self.assertLessEqual(int(codes.max()), 15)
        self.assertEqual((scales.dtype, tuple(scales.shape)), (torch.float16, (2, 96)))
        self.assertEqual((zeros.dtype, tuple(zeros.shape)), (torch.uint8, (2, 96)))
        torch.testing.assert_close(
            dequantize_weight(pack_codes(codes), scales, zeros, GROUP_SIZE),
            pseudo_quantize_tensor(weight, GROUP_SIZE),
            rtol=0, atol=0,
        )

    def test_calibrated_llama_runs_through_all_projections(self) -> None:
        config = LlamaConfig(
            vocab_size=32, hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        torch.manual_seed(0)
        model = LlamaForCausalLM(config).cuda().half().eval()
        model.tie_weights()
        embedding = model.model.embed_tokens.weight
        paths = llama_projection_paths(model)
        calibration_ids = torch.randint(
            config.vocab_size, (16, 32), generator=torch.Generator().manual_seed(0)
        )

        self.assertIs(
            quantize_model(model, method="awq", calibration_ids=calibration_ids), model
        )

        self.assertEqual(len(paths), 14)
        self.assertIs(model.lm_head.weight, embedding)
        for path in paths:
            layer = model.get_submodule(path)
            self.assertIsInstance(layer, W4Linear)
            self.assertFalse(layer.training)
            self.assertEqual(layer.zeros.dtype, torch.uint8)
            self.assertEqual(tuple(layer.zeros.shape), tuple(layer.scales.shape))
        layer = model.model.layers[1].mlp.down_proj
        weight = dequantize_weight(layer.packed, layer.scales, layer.zeros, layer.group_size)
        with torch.inference_mode():
            x = torch.ones((1, 5, layer.in_features), dtype=torch.float16, device="cuda")
            torch.testing.assert_close(layer(x), F.linear(x, weight), rtol=0.01, atol=0.02)
            logits = model(input_ids=calibration_ids[:1, :5].cuda(), use_cache=False).logits
        self.assertEqual(logits.shape, (1, 5, config.vocab_size))
        self.assertTrue(torch.isfinite(logits).all())


class FusedQuantizePackTests(unittest.TestCase):
    """quantize_pack_asymmetric against quantize_asymmetric + independent packing, bit for bit."""

    def assert_matches_reference(
        self, weight: Tensor, group_size: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        actual = quantize_pack_asymmetric(weight, group_size)
        for name, value, expected in zip(BUFFERS, actual, _reference(weight, group_size)):
            # Row-major layout, not exact strides: a size-1 dim (K/G = 1 or N = 1) may carry any stride.
            self.assertTrue(value.is_contiguous(), name)
            torch.testing.assert_close(
                value, expected, rtol=0, atol=0,
                msg=lambda m, name=name: f"{name}: {m}",
            )
        return actual

    def test_matches_reference_for_shapes_and_group_sizes(self) -> None:
        cases = (
            # N below BLOCK_N and not a multiple of it
            (1, 128, 128), (3, 256, 128), (137, 384, 128),
            (24, 128, 16), (96, 512, 32), (64, 512, 64), (40, 1024, 256), (33, 1024, 512),
            # Llama-3.2-1B: k/v, q/o, gate/up, down
            (512, 2048, 128), (2048, 2048, 128), (8192, 2048, 128), (2048, 8192, 128),
        )
        for n, k, group_size in cases:
            with self.subTest(n=n, k=k, group_size=group_size):
                self.assert_matches_reference(_llama_like_weight(n, k), group_size)
        with self.subTest("FP32 weight"):
            self.assert_matches_reference(_llama_like_weight(96, 256).float(), GROUP_SIZE)

    def test_dequantized_weights_are_the_ones_the_search_evaluated(self) -> None:
        for n, k, group_size in ((96, 256, 128), (2048, 8192, 128), (64, 512, 32)):
            with self.subTest(n=n, k=k, group_size=group_size):
                weight = _llama_like_weight(n, k, seed=1)
                packed, scales, zeros = quantize_pack_asymmetric(weight, group_size)
                torch.testing.assert_close(
                    dequantize_weight(packed, scales, zeros, group_size),
                    pseudo_quantize_tensor(weight, group_size),
                    rtol=0, atol=0,
                )

    def test_w4linear_outputs_match_the_reference_buffers(self) -> None:
        weight = _llama_like_weight(512, 2048, seed=2)
        fused = W4Linear(*quantize_pack_asymmetric(weight, GROUP_SIZE), GROUP_SIZE)
        reference = W4Linear(*_reference(weight, GROUP_SIZE), GROUP_SIZE)
        w_hat = pseudo_quantize_tensor(weight, GROUP_SIZE)
        rng = torch.Generator(device="cuda").manual_seed(3)
        with torch.inference_mode():
            for m in (1, 7, 128):  # split-K GEMV, GEMM with a partial tile, GEMM
                with self.subTest(m=m):
                    x = torch.randn((m, 2048), generator=rng, device="cuda", dtype=torch.float16)
                    for layer in (fused, reference):  # settle the tuned launch config first
                        layer(x)
                    actual = fused(x)
                    torch.testing.assert_close(actual, reference(x), rtol=0, atol=0)
                    torch.testing.assert_close(actual, F.linear(x, w_hat), rtol=1e-2, atol=1e-2)

    def test_edge_case_groups(self) -> None:
        g = GROUP_SIZE
        rows = {
            "all zero": torch.zeros(g),
            "constant": torch.full((g,), 0.5),
            "only negative": -torch.linspace(0.1, 1.0, g),
            "only positive": torch.linspace(0.1, 1.0, g),
            "fp16 extremes": torch.tensor([-65504.0, 65504.0]).repeat(g // 2),
            "zero to fp16 max": torch.linspace(0, 65504, g),
            "fp16 subnormals": torch.arange(g) * 2.0**-24,
            "tiny range": 1 + torch.arange(g) % 2 * 2.0**-10,
            "huge outlier": torch.cat([torch.full((g - 1,), 0.01), torch.tensor([60000.0])]),
            # (18.75 + 15/2048) / 15 lies exactly halfway between two FP16 values
            "scale tie": torch.cat([torch.tensor([18.75, -15 / 2048]), torch.zeros(g - 2)]),
        }
        names = list(rows)
        weight = torch.stack(list(rows.values())).half().cuda()

        packed, scales, zeros = self.assert_matches_reference(weight, g)

        self.assertEqual(int(zeros[0, names.index("only negative")]), 15)
        self.assertEqual(int(zeros[0, names.index("only positive")]), 0)
        w_hat = dequantize_weight(packed, scales, zeros, g)
        self.assertEqual(int(w_hat[names.index("all zero")].count_nonzero()), 0)
        # The range contains 0, so every weight is reproduced to within one step of its group (half a step plus
        # rounding of the FP16 scale). Before, one-sided and constant groups saturated: e.g. "constant" came back as
        # ~1e-5 instead of 0.5 and "only positive" as 15 * (max - min) / 15 = 0.9 for every value.
        # "zero to fp16 max" is excluded: 15 * fp16(65504 / 15) = 65520 overflows FP16 when dequantized.
        error = (w_hat.float() - weight.float()).abs().amax(dim=1)
        for i, name in enumerate(names):
            if name == "zero to fp16 max":
                continue
            with self.subTest(name):
                self.assertTrue(torch.isfinite(w_hat[i]).all())
                self.assertLessEqual(float(error[i]), float(scales[0, i]))

    def test_one_sided_and_constant_groups_keep_their_range(self) -> None:
        g = GROUP_SIZE
        rows = {
            "all positive": torch.linspace(0.01, 0.05, g),
            "all negative": -torch.linspace(0.01, 0.05, g),
            "constant positive": torch.full((g,), 0.02),
            "constant negative": torch.full((g,), -0.02),
            "positive with zeros": torch.cat([torch.zeros(g // 2), torch.linspace(0.01, 0.05, g // 2)]),
            "both signs": torch.linspace(-0.03, 0.05, g),
            "all zero": torch.zeros(g),
        }
        weight = torch.stack(list(rows.values())).half().cuda()
        w_hat = pseudo_quantize_tensor(weight, g)
        step = _group_scales(weight, g)
        error = (w_hat.float() - weight.float()).abs()
        for i, name in enumerate(rows):
            with self.subTest(name):
                self.assertLessEqual(float((error[i] / step[i]).max()), 0.6)
        self.assertEqual(int(w_hat[-1].count_nonzero()), 0)
        # quantize_asymmetric (the PyTorch reference of the kernel) dequantizes to the same weights
        codes, scales, zeros = quantize_asymmetric(weight, g)
        torch.testing.assert_close(dequantize_weight(pack_codes(codes), scales, zeros, g), w_hat, rtol=0, atol=0)

    def test_strided_weights(self) -> None:
        base = _llama_like_weight(64, 512, seed=4)
        views = {
            "column slice": base[:, :256],
            "every other row": base[::2],
            "column-major": base.T.contiguous().T,
        }
        for name, weight in views.items():
            with self.subTest(name):
                self.assertFalse(weight.is_contiguous())
                self.assert_matches_reference(weight, GROUP_SIZE)

    def test_rejects_unsupported_inputs(self) -> None:
        weight = _llama_like_weight(8, 256)
        cases = {
            "CPU weight": (weight.cpu(), GROUP_SIZE),
            "bfloat16 weight": (weight.bfloat16(), GROUP_SIZE),
            "1-D weight": (weight[0], GROUP_SIZE),
            "group below 8": (weight, 4),
            "group not a power of two": (weight[:, :192], 96),
            "K not divisible by G": (weight[:, :192], GROUP_SIZE),
        }
        for name, (value, group_size) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                quantize_pack_asymmetric(value, group_size)

    def test_replace_projections_stores_the_reference_buffers(self) -> None:
        config = LlamaConfig(
            vocab_size=32, hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        torch.manual_seed(0)
        model = LlamaForCausalLM(config).cuda().half().eval()
        paths = llama_projection_paths(model)
        expected = {
            path: _reference(model.get_submodule(path).weight, GROUP_SIZE) for path in paths
        }

        _replace_projections(model, GROUP_SIZE)

        for path in paths:
            layer = model.get_submodule(path)
            self.assertIsInstance(layer, W4Linear)
            self.assertFalse(layer.training)
            for name, reference in zip(BUFFERS, expected[path]):
                self.assertTrue(getattr(layer, name).is_contiguous(), f"{path}.{name}")
                torch.testing.assert_close(
                    getattr(layer, name), reference, rtol=0, atol=0,
                    msg=lambda m, name=name, path=path: f"{path}.{name}: {m}",
                )



class AWQScalingTests(unittest.TestCase):
    """AWQ only re-parametrises the FP16 model before quantization: prev(x) / s feeds linears whose input columns are
    multiplied by s. These tests check that the function is preserved and that the recorded scales are the applied
    ones."""

    def test_apply_scale_preserves_each_decoder_layer_for_arbitrary_scales(self) -> None:
        model = _tiny_llama(torch.float32, layers=1)
        layer = model.model.layers[0]
        hidden = model.config.hidden_size
        rng = torch.Generator(device="cuda").manual_seed(1)
        x = torch.randn((2, 9, hidden), generator=rng, device="cuda")
        position_ids = torch.arange(9, device="cuda")[None].expand(2, -1)
        position_embeddings = model.model.rotary_emb(x, position_ids)

        def layer_out() -> Tensor:
            out = layer(x, position_embeddings=position_embeddings, position_ids=position_ids)
            return out[0] if isinstance(out, tuple) else out

        with torch.no_grad():
            reference = layer_out()
            sa, mlp = layer.self_attn, layer.mlp
            pairs = (
                (layer.input_layernorm, [sa.q_proj, sa.k_proj, sa.v_proj]),
                (layer.post_attention_layernorm, [mlp.gate_proj, mlp.up_proj]),
                (mlp.up_proj, [mlp.down_proj]),
            )
            for prev, linears in pairs:  # log-uniform scales in [1/8, 8]
                n = linears[0].in_features
                s = torch.exp((torch.rand(n, generator=rng, device="cuda") * 2 - 1) * 2.08)
                awq_apply_scale(prev, linears, s)
            torch.testing.assert_close(layer_out(), reference, rtol=1e-4, atol=1e-5)
            self.assertFalse(torch.allclose(layer.input_layernorm.weight, torch.ones_like(layer.input_layernorm.weight)))

    def test_apply_scale_through_a_linear_with_bias(self) -> None:
        torch.manual_seed(2)
        prev = torch.nn.Linear(16, 24, bias=True).cuda()
        nxt = torch.nn.Linear(24, 8, bias=True).cuda()
        x = torch.randn(5, 16, device="cuda")
        with torch.no_grad():
            gate = torch.randn(5, 24, device="cuda")
            reference = nxt(F.silu(gate) * prev(x))
            awq_apply_scale(prev, [nxt], torch.rand(24, device="cuda") * 4 + 0.25)
            torch.testing.assert_close(nxt(F.silu(gate) * prev(x)), reference, rtol=1e-5, atol=1e-6)

    def test_calibration_without_clipping_keeps_the_model_function(self) -> None:
        model = _tiny_llama(torch.float32)
        original = copy.deepcopy(model)
        calibration_ids = torch.randint(32, (16, 32), generator=torch.Generator().manual_seed(0))
        ids = torch.randint(32, (2, 24), generator=torch.Generator().manual_seed(1)).cuda()
        scales: dict = {}

        with torch.no_grad():
            awq_calibrate_model_(model, calibration_ids, GROUP_SIZE, AWQConfig(apply_clip=False, verbose=False),
                                 scales_out=scales)
            torch.testing.assert_close(
                model(input_ids=ids, use_cache=False).logits,
                original(input_ids=ids, use_cache=False).logits,
                rtol=1e-4, atol=1e-4,
            )
        # the scales are not trivial, so the check above is not vacuous
        self.assertTrue(any(not torch.allclose(s, torch.ones_like(s)) for s in scales["input"].values()))
        for path, s in scales["input"].items():  # W_scaled = W_orig * s (input columns)
            torch.testing.assert_close(
                model.get_submodule(path).weight,
                self._expected_scaled(original, scales, path),
                rtol=2e-6, atol=1e-7, msg=path,
            )

    @staticmethod
    def _expected_scaled(original: torch.nn.Module, scales: dict, path: str) -> Tensor:
        weight = original.get_submodule(path).weight
        weight = weight * scales["input"][path].cuda()[None, :]
        if path in scales.get("output", {}):
            weight = weight / scales["output"][path].cuda()[:, None]
        return weight

    def test_quantize_model_reports_the_applied_scales(self) -> None:
        model = _tiny_llama(torch.float16)
        original = {path: model.get_submodule(path).weight.detach().clone() for path in llama_projection_paths(model)}
        calibration_ids = torch.randint(32, (16, 32), generator=torch.Generator().manual_seed(0))
        info: dict = {}

        quantize_model(model, method="awq", calibration_ids=calibration_ids, info=info)

        self.assertEqual(info["method"], "awq")
        self.assertEqual(info["group_size"], GROUP_SIZE)
        self.assertEqual(len(info["layers"]), 2)
        for layer in range(2):
            prefix = f"model.layers.{layer}."
            for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj",
                         "mlp.down_proj"):
                self.assertIn(prefix + name, info["input_scales"])
            self.assertIn(prefix + "mlp.up_proj", info["output_scales"])
        for path, weight in original.items():
            layer = model.get_submodule(path)
            w_eff = dequantize_weight(layer.packed, layer.scales, layer.zeros, layer.group_size).float()
            if path in info["input_scales"]:
                w_eff = w_eff / info["input_scales"][path].cuda()[None, :]
            if path in info["output_scales"]:
                w_eff = w_eff * info["output_scales"][path].cuda()[:, None]
            with self.subTest(path):  # W_eff is the original weight up to quantization (and clipping) error
                rel = float((w_eff - weight.float()).norm() / weight.float().norm())
                self.assertLess(rel, 0.25)
