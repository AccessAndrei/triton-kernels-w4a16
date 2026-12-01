import json
import math
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from benchmarks import __main__ as benchmark_cli
from benchmarks.gemm import compare_gemm
from benchmarks.model import benchmark_generation, evaluate_perplexity
from tests.test_kernels import GROUP_SIZE, pack_reference
from w4a16.linear import W4Linear


class _PositionDependentLM(nn.Module):
    def forward(self, *, input_ids: Tensor, use_cache: bool) -> SimpleNamespace:
        if use_cache:
            raise ValueError("cache must be disabled for perplexity")
        score = torch.arange(input_ids.size(1), device=input_ids.device) / 512 - 2
        logits = torch.stack((torch.zeros_like(score), score), dim=-1)[None]
        return SimpleNamespace(logits=logits)


class BenchmarkCLITests(unittest.TestCase):
    def test_dispatches_each_mode(self) -> None:
        cases = (
            (["--mode", "gemm"], "gemm", None),
            (["--method", "rtn"], "course", "rtn"),
            (["--mode", "course", "--method", "awq"], "course", "awq"),
        )
        for args, mode, method in cases:
            with self.subTest(args=args):
                stdout = StringIO()
                with (
                    patch.object(sys, "argv", ["benchmarks", *args]),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(benchmark_cli, "run_gemm", return_value={"mode": "gemm"}) as gemm,
                    patch.object(benchmark_cli, "run", return_value={"mode": "course"}) as course,
                    redirect_stdout(stdout),
                ):
                    benchmark_cli.main()

                self.assertEqual(json.loads(stdout.getvalue()), {"mode": mode})
                if method is None:
                    gemm.assert_called_once_with()
                    course.assert_not_called()
                else:
                    course.assert_called_once_with(method)
                    gemm.assert_not_called()

    def test_validates_method_for_selected_mode(self) -> None:
        cases = (
            ([], "--method is required"),
            (["--mode", "course"], "--method is required"),
            (["--mode", "gemm", "--method", "rtn"], "--method is only valid in course mode"),
            (["--method", "gptq"], "invalid --method 'gptq', choose from rtn, awq"),
        )
        for args, error in cases:
            with self.subTest(args=args):
                stderr = StringIO()
                with (
                    patch.object(sys, "argv", ["benchmarks", *args]),
                    patch.object(torch.cuda, "is_available", return_value=False),
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exc,
                ):
                    benchmark_cli.main()

                self.assertEqual(exc.exception.code, 2)
                self.assertIn(error, stderr.getvalue())


class BenchmarkTests(unittest.TestCase):
    def test_times_dense_and_real_w4_against_their_own_weights(self) -> None:
        n = 64
        shape = (n, GROUP_SIZE)
        codes = torch.full(shape, 9, dtype=torch.uint8, device="cuda")
        scales = torch.full((1, n), 0.125, dtype=torch.float16, device="cuda")
        layer = W4Linear(pack_reference(codes), scales, 8, GROUP_SIZE)
        x = torch.ones((128, GROUP_SIZE), dtype=torch.float16, device="cuda")
        dense_weight = torch.full(shape, 0.25, dtype=torch.float16, device="cuda")
        w_hat = torch.full_like(dense_weight, 0.125)

        dense, candidates = compare_gemm(x, dense_weight, w_hat, {"w4a16": layer})

        for result in (dense, candidates["w4a16"]):
            self.assertEqual(result.max_abs_error, 0)
            self.assertGreater(result.latency.p50_us, 0)
            self.assertGreaterEqual(result.latency.p90_us, result.latency.p50_us)

    def test_weight_bytes_counts_tied_parameters_and_packed_metadata(self) -> None:
        model = nn.Module()
        model.embed = nn.Embedding(16, 8, device="cuda", dtype=torch.float16)
        model.head = nn.Linear(8, 16, bias=False, device="cuda", dtype=torch.float16)
        model.head.weight = model.embed.weight
        packed = torch.zeros((1, 16), dtype=torch.int32, device="cuda")
        scales = torch.ones((1, 16), dtype=torch.float16, device="cuda")
        zeros = torch.zeros((1, 16), dtype=torch.uint8, device="cuda")
        model.projection = W4Linear(packed, scales, zeros, group_size=8)
        model.register_buffer("scratch", torch.empty(64, device="cuda"), persistent=False)

        self.assertEqual(benchmark_cli._weight_bytes(model), 16 * (8 * 2 + 4 + 2 + 1))

    def test_projection_reports_packed_compression_separately_from_metadata(self) -> None:
        weight = torch.empty((32, GROUP_SIZE), device="cuda", dtype=torch.float16)
        packed = torch.empty(
            (GROUP_SIZE // 8, 32), device="cuda", dtype=torch.int32
        )
        scales = torch.ones((1, 32), device="cuda", dtype=torch.float16)
        zero_points = torch.zeros_like(scales, dtype=torch.uint8)
        for zeros in (8, zero_points):
            with self.subTest(zero_type=type(zeros)):
                layer = W4Linear(packed, scales, zeros, GROUP_SIZE)
                storage = benchmark_cli._projection_storage(weight, layer)
                zeros_bytes = 32 if isinstance(zeros, Tensor) else 0
                self.assertEqual(storage["dense_weight_bytes"], 8192)
                self.assertEqual(storage["packed_weight_bytes"], 2048)
                self.assertEqual(storage["scales_bytes"], 64)
                self.assertEqual(storage["zero_points_bytes"], zeros_bytes)
                self.assertEqual(storage["w4a16_weight_bytes"], 2112 + zeros_bytes)
                self.assertEqual(storage["packed_compression_vs_fp16"], 4)
                self.assertAlmostEqual(
                    storage["w4a16_compression_vs_fp16"], 8192 / (2112 + zeros_bytes)
                )

    def test_perplexity_counts_new_targets_including_short_final_window(self) -> None:
        model = _PositionDependentLM().eval()
        positions = torch.cat((
            torch.arange(2047, device="cuda"),
            torch.arange(1535, 2047, device="cuda"),
            torch.tensor([1535], device="cuda"),
        ))
        input_ids = torch.zeros((1, 2561), dtype=torch.long, device="cuda")

        result = evaluate_perplexity(model, input_ids)

        expected_nll = F.softplus(positions.double() / 512 - 2).sum().item()
        self.assertEqual(result.n_targets, 2560)
        self.assertAlmostEqual(result.sum_nll, expected_nll, delta=1e-6 * expected_nll)
        self.assertAlmostEqual(result.ppl, math.exp(expected_nll / 2560), places=5)

    def test_generation_resets_cache_and_decodes_one_token_at_a_time(self) -> None:
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2,
        )).cuda().half().eval()
        steps = []

        def watch_forward(
            _module: nn.Module, _args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> None:
            steps.append((kwargs["input_ids"].size(1), kwargs["past_key_values"].get_seq_length()))

        prompt = torch.arange(4, device="cuda")[None]
        with model.register_forward_pre_hook(watch_forward, with_kwargs=True):
            metrics = benchmark_generation(model, prompt, new_tokens=3, warmup=1, repeats=2)

        self.assertEqual(steps, [(4, 0), (1, 4), (1, 5)] * 3)
        self.assertTrue(all(math.isfinite(value) and value > 0 for value in metrics.values()))
