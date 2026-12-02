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
    _replace_projections,
    pseudo_quantize_tensor,
    quantize_asymmetric,
    quantize_pack_asymmetric,
)
from w4a16.reference import dequantize_weight

BUFFERS = ("packed", "scales", "zeros")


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
            torch.testing.assert_close(
                value, expected, rtol=0, atol=0, check_stride=True,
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
                torch.testing.assert_close(
                    getattr(layer, name), reference, rtol=0, atol=0, check_stride=True,
                    msg=lambda m, name=name, path=path: f"{path}.{name}: {m}",
                )
