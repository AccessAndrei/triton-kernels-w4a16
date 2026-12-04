import unittest

import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from tests.test_kernels import GROUP_SIZE, pack_reference
from w4a16.linear import W4Linear
from w4a16.llama import llama_projection_paths
from w4a16.methods import METHODS, quantize_model
from w4a16.methods.awq.quantize import quantize_pack_asymmetric
from w4a16.methods.rtn.quantize import quantize_pack_symmetric
from w4a16.reference import dequantize_weight


class RTNTests(unittest.TestCase):
    def test_quantize_and_pack_matches_rtn_grid(self) -> None:
        weight = torch.zeros((3, 2 * GROUP_SIZE), device="cuda", dtype=torch.float16)
        weight[0, :7] = torch.tensor([-7, -2.5, -1.5, -0.5, 0.5, 1.5, 7], device="cuda")
        weight[1, 0] = 2**-24
        weight[2, GROUP_SIZE] = 65504
        groups = weight.float().unflatten(1, (-1, GROUP_SIZE))
        absmax = groups.abs().amax(dim=-1)
        scales = torch.where(absmax == 0, 1, (absmax / 7).clamp(2**-24, 9352)).half()
        signed = (groups / scales.float().unsqueeze(-1)).round().clamp(-7, 7)
        codes = (signed.flatten(1) + 8).byte()

        actual_packed, actual_scales, zeros = quantize_pack_symmetric(weight, GROUP_SIZE)

        self.assertIs(type(zeros), int)
        self.assertEqual(zeros, 8)
        torch.testing.assert_close(
            actual_packed, pack_reference(codes), rtol=0, atol=0, check_stride=True
        )
        torch.testing.assert_close(
            actual_scales, scales.T.contiguous(), rtol=0, atol=0, check_stride=True
        )

    def test_quantized_llama_runs_through_all_seven_projections(self) -> None:
        config = LlamaConfig(
            vocab_size=32, hidden_size=128, intermediate_size=256,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        model = LlamaForCausalLM(config).cuda().half().eval()
        model.tie_weights()
        embedding = model.model.embed_tokens.weight
        paths = llama_projection_paths(model)

        self.assertIs(quantize_model(model, method="rtn"), model)

        self.assertEqual(len(paths), 7)
        self.assertIs(model.lm_head.weight, embedding)
        self.assertIs(model.model.embed_tokens.weight, embedding)
        for path in paths:
            layer = model.get_submodule(path)
            self.assertIsInstance(layer, W4Linear)
            self.assertFalse(layer.training)
        layer = model.model.layers[0].mlp.down_proj
        weight = dequantize_weight(layer.packed, layer.scales, layer.zeros, layer.group_size)
        with torch.inference_mode():
            x = torch.ones((1, 5, layer.in_features), dtype=torch.float16, device="cuda")
            torch.testing.assert_close(layer(x), F.linear(x, weight), rtol=0.01, atol=0.02)
            ids = torch.arange(5, device="cuda")[None]
            logits = model(input_ids=ids, use_cache=False).logits
        self.assertEqual(logits.shape, (1, 5, config.vocab_size))
        self.assertTrue(torch.isfinite(logits).all())

    def test_asymmetric_rtn_stores_the_awq_kernel_buffers_of_the_original_weights(self) -> None:
        config = LlamaConfig(
            vocab_size=32, hidden_size=128, intermediate_size=256,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        torch.manual_seed(0)
        model = LlamaForCausalLM(config).cuda().half().eval()
        paths = llama_projection_paths(model)
        expected = {path: quantize_pack_asymmetric(model.get_submodule(path).weight, GROUP_SIZE) for path in paths}
        info: dict = {}

        self.assertIn("rtn_asym", METHODS)
        self.assertIs(quantize_model(model, method="rtn_asym", info=info), model)

        self.assertEqual(info, {"method": "rtn_asym", "group_size": GROUP_SIZE})
        for path in paths:  # no activation-aware scaling, no clipping: exactly the kernel's buffers
            layer = model.get_submodule(path)
            self.assertIsInstance(layer, W4Linear)
            self.assertFalse(layer.training)
            for name, value in zip(("packed", "scales", "zeros"), expected[path]):
                torch.testing.assert_close(getattr(layer, name), value, rtol=0, atol=0, msg=f"{path}.{name}")
        with torch.inference_mode():
            logits = model(input_ids=torch.arange(5, device="cuda")[None], use_cache=False).logits
        self.assertTrue(torch.isfinite(logits).all())
