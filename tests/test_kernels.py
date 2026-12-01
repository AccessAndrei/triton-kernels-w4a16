import unittest

import torch
from torch import Tensor
from torch.nn import functional as F

from w4a16.kernels.gemm import linear_w4a16
from w4a16.kernels.quantize_pack import pack_codes
from w4a16.linear import W4Linear
from w4a16.reference import dequantize_weight, unpack_codes


GROUP_SIZE = 128


def pack_reference(codes: Tensor) -> Tensor:
    """Build words independently so GEMM tests can run before pack_codes is filled."""
    shifts = 4 * torch.arange(8, device="cuda")
    words = (codes.unflatten(1, (-1, 8)).long() << shifts).sum(dim=-1)
    return words.to(torch.int32).T.contiguous()


class KernelTests(unittest.TestCase):
    def test_packing_order_and_signed_words(self) -> None:
        codes = torch.tensor(
            [list(range(16)), list(range(15, -1, -1))], dtype=torch.uint8, device="cuda"
        )
        expected = torch.tensor(
            [[0x76543210, 0x89ABCDEF - 2**32], [0xFEDCBA98 - 2**32, 0x01234567]],
            dtype=torch.int32,
            device="cuda",
        )
        torch.testing.assert_close(pack_codes(codes), expected, rtol=0, atol=0, check_stride=True)
        torch.testing.assert_close(unpack_codes(expected), codes, rtol=0, atol=0, check_stride=True)

    def test_gemm_matches_same_codes_with_grouped_zeros_and_partial_tiles(self) -> None:
        n, k = 137, 384
        rng = torch.Generator(device="cuda").manual_seed(7)
        codes = torch.randint(16, (n, k), generator=rng, dtype=torch.uint8, device="cuda")
        packed = pack_reference(codes)
        scales = torch.randint(1, 5, (k // GROUP_SIZE, n), generator=rng, device="cuda")
        scales = scales.half() / 32
        integer_zeros = torch.arange(scales.numel(), device="cuda").reshape_as(scales) % 15
        x = torch.randint(-2, 3, (2048, k), generator=rng, device="cuda").half() / 8
        zeros_cases = (8, integer_zeros.byte())
        scale_per_weight = scales.T.repeat_interleave(GROUP_SIZE, dim=1)
        for zeros in zeros_cases:
            zero_per_weight = (
                zeros.T.repeat_interleave(GROUP_SIZE, dim=1) if isinstance(zeros, Tensor) else zeros
            )
            weight = (codes.float() - zero_per_weight).half() * scale_per_weight
            for m in (1, 128, 129, 512, 2048):
                with self.subTest(zero_type=getattr(zeros, "dtype", int), m=m):
                    activations = x[:m]
                    actual = linear_w4a16(activations, packed, scales, zeros, GROUP_SIZE)
                    torch.testing.assert_close(actual, F.linear(activations, weight), rtol=0, atol=0)

    def test_w4linear_uses_default_gemm_and_restores_shape_with_bias(self) -> None:
        n, k = 32, GROUP_SIZE
        codes = torch.ones((n, k), dtype=torch.uint8, device="cuda")
        packed = pack_reference(codes)
        scales = torch.full((1, n), 1.5, dtype=torch.float16, device="cuda")
        bias = torch.arange(n, dtype=torch.float16, device="cuda") / 32
        x = torch.zeros((2, 3, 2 * k), dtype=torch.float16, device="cuda")[..., ::2]
        x[..., 0] = 1
        weight = torch.full((n, k), -10.5, dtype=torch.float16, device="cuda")

        layer = W4Linear(packed, scales, 8, GROUP_SIZE, bias=bias)

        torch.testing.assert_close(layer(x), F.linear(x, weight) + bias, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "expects input K=128"):
            layer(x[..., :-1])

    def test_reference_rounds_fractional_offset_before_scaling(self) -> None:
        codes = torch.ones((1, GROUP_SIZE), dtype=torch.uint8, device="cuda")
        scales = torch.full((1, 1), 1.4, dtype=torch.float16, device="cuda")
        zeros = torch.full_like(scales, 0.1)
        expected = torch.full((1, GROUP_SIZE), 1.259765625, dtype=torch.float16, device="cuda")

        weight = dequantize_weight(pack_reference(codes), scales, zeros, GROUP_SIZE)

        torch.testing.assert_close(weight, expected, rtol=0, atol=0)

    def test_layer_state_dict_restores_scalar_offset(self) -> None:
        codes = torch.ones((16, GROUP_SIZE), dtype=torch.uint8, device="cuda")
        packed = pack_reference(codes)
        scales = torch.ones((1, 16), dtype=torch.float16, device="cuda")
        layer = W4Linear(packed, scales, 8, GROUP_SIZE)
        restored = W4Linear(torch.zeros_like(packed), torch.zeros_like(scales), 0, GROUP_SIZE)

        restored.load_state_dict(layer.state_dict(), assign=True)

        x = torch.eye(GROUP_SIZE, dtype=torch.float16, device="cuda")[:1]
        expected = torch.full((1, 16), -7, dtype=torch.float16, device="cuda")
        torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)
