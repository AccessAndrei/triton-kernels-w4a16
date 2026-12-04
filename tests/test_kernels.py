import json
import unittest

import torch
from torch import Tensor
from torch.nn import functional as F

from w4a16.kernels import gemm
from w4a16.kernels.gemm import linear_w4a16, tuning_report
from w4a16.kernels.quantize_pack import pack_codes
from w4a16.linear import W4Linear
from w4a16.reference import dequantize_weight, unpack_codes


GROUP_SIZE = 128
SMALL_AND_COURSE_ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 129, 512, 2048)


def pack_reference(codes: Tensor) -> Tensor:
    """Build words independently so GEMM tests can run before pack_codes is filled."""
    shifts = 4 * torch.arange(8, device="cuda")
    words = (codes.unflatten(1, (-1, 8)).long() << shifts).sum(dim=-1)
    return words.to(torch.int32).T.contiguous()


def exact_problem(n: int, k: int, group_size: int, seed: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Random codes, zero points, scales k/32 and activations in {-2..2}/8: every product and every partial sum is
    exact in fp32, so any summation order (GEMV, GEMM tiles, split-K) must reproduce F.linear bit for bit."""
    rng = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(16, (n, k), generator=rng, dtype=torch.uint8, device="cuda")
    scales = torch.randint(1, 5, (k // group_size, n), generator=rng, device="cuda").half() / 32
    zeros = torch.randint(16, (k // group_size, n), generator=rng, device="cuda").byte()
    x = torch.randint(-2, 3, (2048, k), generator=rng, device="cuda").half() / 8
    return pack_reference(codes), scales, zeros, x, codes


def assert_counters_reset(test: unittest.TestCase) -> None:
    for device, buffers in gemm._COUNTERS.items():
        for buffer in buffers:
            test.assertEqual(int(buffer.count_nonzero()), 0, f"split-K counters on {device} were not reset")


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
            for m in SMALL_AND_COURSE_ROWS:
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


    def test_gemv_and_gemm_share_the_dequantization_contract(self) -> None:
        # W[:, 0] = fp16(5 * (1 + 2**-10)) = 5 + 2**-8 (the exact product 5 + 1.25 * 2**-8 is rounded), W[:, 128] = -5.
        # With x = e_0 + e_128 the contract gives 2**-8. Dequantizing in fp32 without the rounding (the old GEMV) gives
        # 1.25 * 2**-8, which is also exactly representable, so the difference cannot hide in the fp16 output.
        n, k = 32, 2 * GROUP_SIZE
        codes = torch.full((n, k), 8, dtype=torch.uint8, device="cuda")
        codes[:, 0] = 13
        codes[:, GROUP_SIZE] = 3
        packed = pack_reference(codes)
        scales = torch.tensor([[1 + 2**-10], [1.0]], dtype=torch.float16, device="cuda").expand(2, n).contiguous()
        x = torch.zeros((1, k), dtype=torch.float16, device="cuda")
        x[0, 0] = x[0, GROUP_SIZE] = 1
        expected = torch.full((1, n), 2**-8, dtype=torch.float16, device="cuda")
        for zeros in (8, torch.full((2, n), 8, dtype=torch.uint8, device="cuda")):
            with self.subTest(zero_type=getattr(zeros, "dtype", int)):
                reference = F.linear(x, dequantize_weight(packed, scales, zeros, GROUP_SIZE))
                gemv = linear_w4a16(x, packed, scales, zeros, GROUP_SIZE)
                gemm_rows = linear_w4a16(x.expand(2, k).contiguous(), packed, scales, zeros, GROUP_SIZE)
                gemm_one_row, _ = gemm._launch_gemm_config(
                    x, packed, scales, zeros, GROUP_SIZE, dict(gemm._SAFE_GEMM_META)
                )
                torch.testing.assert_close(reference, expected, rtol=0, atol=0)
                torch.testing.assert_close(gemv, expected, rtol=0, atol=0)
                torch.testing.assert_close(gemm_rows, expected.expand(2, n), rtol=0, atol=0)
                torch.testing.assert_close(gemm_one_row, expected, rtol=0, atol=0)

    def test_gemv_and_gemm_agree_on_random_weights(self) -> None:
        n, k = 512, 2048
        rng = torch.Generator(device="cuda").manual_seed(11)
        packed = torch.randint(-(1 << 31), 1 << 31, (k // 8, n), dtype=torch.int32, device="cuda", generator=rng)
        scales = torch.empty((k // GROUP_SIZE, n), dtype=torch.float16, device="cuda").uniform_(0.005, 0.02, generator=rng)
        zeros = torch.randint(16, scales.shape, generator=rng, device="cuda").byte()
        x = torch.randn((1, k), generator=rng, device="cuda", dtype=torch.float16)
        reference = F.linear(x.double(), dequantize_weight(packed, scales, zeros, GROUP_SIZE).double())
        gemv = linear_w4a16(x, packed, scales, zeros, GROUP_SIZE)
        gemm_one_row, _ = gemm._launch_gemm_config(x, packed, scales, zeros, GROUP_SIZE, dict(gemm._SAFE_GEMM_META))
        tolerance = dict(rtol=2e-3, atol=2e-3 * float(reference.abs().max()))
        torch.testing.assert_close(gemv.double(), reference, **tolerance)
        torch.testing.assert_close(gemm_one_row.double(), reference, **tolerance)
        torch.testing.assert_close(gemv, gemm_one_row, **tolerance)

    def test_every_gemv_candidate_is_exact_and_reproducible(self) -> None:
        n, k = 137, 1024  # a partial last tile for every BLOCK_N
        packed, scales, zeros, x, codes = exact_problem(n, k, GROUP_SIZE, seed=5)
        x = x[:1].contiguous()
        for zero_point in (8, zeros):
            weight = dequantize_weight(packed, scales, zero_point, GROUP_SIZE)
            expected = F.linear(x, weight)
            for block_n in (32, 64, 128):
                for split_k in (1, 2, 4, 8):
                    for reduce in ((gemm.REDUCE_IN_KERNEL,) if split_k == 1 else
                                   (gemm.REDUCE_IN_KERNEL, gemm.REDUCE_SEPARATE)):
                        cfg = dict(BLOCK_N=block_n, BLOCK_K=GROUP_SIZE, SPLIT_K=split_k, REDUCE=reduce, num_warps=4)
                        with self.subTest(zero_type=getattr(zero_point, "dtype", int), **cfg):
                            for fast in (False, True, True):  # normal launch, validation, direct launch
                                actual = gemm._gemv_launch(cfg, x, packed, scales, zero_point, GROUP_SIZE, fast=fast)
                                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert_counters_reset(self)

    def test_every_gemm_variant_is_exact_and_reproducible(self) -> None:
        n, k = 137, 1024
        tiles = ((16, 32, 64, 4), (32, 64, 128, 4), (64, 128, 32, 4))
        for group_size in (32, GROUP_SIZE):  # 32: K-tiles span several groups (per-row / per-word scales)
            packed, scales, zeros, x, codes = exact_problem(n, k, group_size, seed=group_size)
            for zero_point in ((8, zeros) if group_size == GROUP_SIZE else (zeros,)):
                weight = dequantize_weight(packed, scales, zero_point, group_size)
                for m in (1, 33, 64):
                    activations = x[:m]
                    expected = F.linear(activations, weight)
                    for bm, bn, bk, nw in tiles:
                        for packed_load in (0, 1):
                            for split_k in (1, 2, 4, 8):
                                meta = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8, SPLIT_K=split_k,
                                            PACKED_LOAD=packed_load)
                                if k % (bk * split_k):
                                    continue
                                with self.subTest(group_size=group_size, zero_type=getattr(zero_point, "dtype", int),
                                                  m=m, **meta):
                                    for _ in range(2):
                                        actual, _ = gemm._launch_gemm_config(
                                            activations, packed, scales, zero_point, group_size, meta, num_warps=nw
                                        )
                                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert_counters_reset(self)

    def test_optional_gemm_variants_pass_their_probe(self) -> None:
        packed, scales, zeros, x, _ = exact_problem(64, 512, GROUP_SIZE, seed=3)
        linear_w4a16(x[:16], packed, scales, zeros, GROUP_SIZE)
        variants = gemm.GEMM_STATE["variants"]
        self.assertTrue(variants.get("packed_load"), variants.get("errors"))
        self.assertTrue(variants.get("split_k"), variants.get("errors"))
        self.assertEqual(gemm.GEMM_STATE["fallback"], {})

    def test_tuning_report_records_choices_as_json(self) -> None:
        packed, scales, zeros, x, _ = exact_problem(256, 512, GROUP_SIZE, seed=4)
        for m in (1, 16, 128):
            linear_w4a16(x[:m], packed, scales, zeros, GROUP_SIZE)
        report = json.loads(json.dumps(tuning_report(), allow_nan=False))
        self.assertIn("256x512|zeros=uint8", report["gemv"]["tuned"])
        self.assertIn("SPLIT_K", report["gemv"]["tuned"]["256x512|zeros=uint8"])
        keys = {(entry["M_BUCKET"], entry["N"], entry["K"]) for entry in report["gemm"]["autotuned"]}
        self.assertTrue({(16, 256, 512), (128, 256, 512)} <= keys, keys)
        self.assertIn("packed_load", report["gemm"]["variants"])
