import unittest

import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from tests.test_kernels import GROUP_SIZE
from w4a16.kernels.quantize_pack import pack_codes
from w4a16.linear import W4Linear
from w4a16.llama import llama_projection_paths
from w4a16.methods import quantize_model
from w4a16.methods.awq.quantize import pseudo_quantize_tensor, quantize_asymmetric
from w4a16.reference import dequantize_weight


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
