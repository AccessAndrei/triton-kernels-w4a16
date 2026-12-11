import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, patch, sentinel

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from benchmarks import __main__ as benchmark_cli
from benchmarks import environment, summary
from benchmarks.gemm import GemmTiming, kernel_error, time_interleaved
from benchmarks.model import benchmark_generation, calibration_ids, evaluate_perplexity
from benchmarks.timing import CudaLatency
from tests import GROUP_SIZE
from w4a16.linear import W4Linear
from w4a16.reference import pack_reference

REPO_ROOT = Path(__file__).resolve().parents[1]


class _PositionDependentLM(nn.Module):
    def forward(self, *, input_ids: Tensor, use_cache: bool) -> SimpleNamespace:
        if use_cache:
            raise ValueError("cache must be disabled for perplexity")
        score = torch.arange(input_ids.size(1), device=input_ids.device) / 512 - 2
        logits = torch.stack((torch.zeros_like(score), score), dim=-1)[None]
        return SimpleNamespace(logits=logits)


class _FakeGpuStateLog:
    def __init__(self, _device: object = None) -> None:
        self.records: list[dict] = []

    def __call__(self, label: str) -> None:
        self.records.append({"label": label})


def _tiny_llama() -> LlamaForCausalLM:
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2,
    )).eval()


def _tied_model(device: str, *, bias: Tensor | None = None) -> nn.Module:
    model = nn.Module()
    model.embed = nn.Embedding(16, 8, device=device, dtype=torch.float16)
    model.head = nn.Linear(8, 16, bias=False, device=device, dtype=torch.float16)
    model.head.weight = model.embed.weight
    packed = torch.zeros((1, 16), dtype=torch.int32, device=device)
    scales = torch.ones((1, 16), dtype=torch.float16, device=device)
    zeros = torch.zeros((1, 16), dtype=torch.uint8, device=device)
    model.projection = W4Linear(packed, scales, zeros, group_size=8, bias=bias)
    model.register_buffer("scratch", torch.empty(64, device=device), persistent=False)
    return model


class BenchmarkCLITests(unittest.TestCase):
    def run_cli(self, *args: str, result: dict | None = None) -> tuple[dict, Any, Any]:
        stdout = StringIO()
        with (
            patch.object(sys, "argv", ["benchmarks", *args]),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(benchmark_cli, "run_gemm", return_value=result or {"mode": "gemm"}) as gemm,
            patch.object(benchmark_cli, "run", return_value=result or {"mode": "course"}) as course,
            patch.object(benchmark_cli, "GpuStateLog", _FakeGpuStateLog),
            patch.object(benchmark_cli, "collect_environment", return_value={"git": {"commit": None}}),
            patch.object(benchmark_cli, "tuning_report", return_value={"triton": None}),
            redirect_stdout(stdout),
        ):
            benchmark_cli.main()
        return json.loads(stdout.getvalue()), gemm, course

    def test_dispatches_each_mode_and_method(self) -> None:
        rows = benchmark_cli.GEMM_ROWS
        cases = (
            (["--mode", "gemm"], "gemm", None),
            (["--method", "rtn"], "course", "rtn"),
            (["--method", "rtn_asym"], "course", "rtn_asym"),
            (["--method", "dense"], "course", "dense"),
            (["--mode", "course", "--method", "awq"], "course", "awq"),
        )
        for args, mode, method in cases:
            with self.subTest(args=args):
                report, gemm, course = self.run_cli(*args)

                self.assertEqual(report["mode"], mode)
                if method is None:
                    gemm.assert_called_once_with(
                        rows=rows, repeats=1, zero_points=("scalar", "grouped"), snapshot=ANY
                    )
                    course.assert_not_called()
                else:
                    course.assert_called_once_with(method, rows=rows, repeats=1, snapshot=ANY)
                    gemm.assert_not_called()

    def test_adds_run_environment_gpu_state_tuning_and_summary(self) -> None:
        report, _, _ = self.run_cli("--mode", "gemm", "--repeats", "2")

        self.assertEqual(report["run"]["argv"], ["--mode", "gemm", "--repeats", "2"])
        self.assertEqual(report["run"]["args"]["repeats"], 2)
        self.assertEqual(report["run"]["args"]["zero_point"], "both")
        self.assertGreaterEqual(report["run"]["duration_s"], 0)
        self.assertLessEqual(report["run"]["started_utc"], report["run"]["finished_utc"])
        self.assertEqual([state["label"] for state in report["gpu_state"]], ["start", "end"])
        self.assertEqual(report["environment"], {"git": {"commit": None}})
        self.assertEqual(report["kernel_tuning"], {"triton": None})
        self.assertIn("gemm_geomean_speedup", report["summary"])

    def test_writes_non_finite_floats_as_null(self) -> None:
        report, _, _ = self.run_cli("--method", "awq", result={
            "mode": "course", "quantization": {"layers": [{"rtn_over_awq_qkv": float("nan")}]},
            "x": [float("inf"), -float("inf"), 1.5],
        })

        self.assertEqual(report["quantization"]["layers"], [{"rtn_over_awq_qkv": None}])
        self.assertEqual(report["x"], [None, None, 1.5])

    def test_parses_rows_repeats_and_zero_point(self) -> None:
        _, gemm, _ = self.run_cli(
            "--mode", "gemm", "--rows", "2048, 1,1", "--repeats", "3", "--zero-point", "grouped"
        )
        gemm.assert_called_once_with(rows=(2048, 1), repeats=3, zero_points=("grouped",), snapshot=ANY)

        _, _, course = self.run_cli("--method", "rtn", "--rows", "128")
        course.assert_called_once_with("rtn", rows=(128,), repeats=1, snapshot=ANY)

    def test_default_rows_keep_the_assignment_sizes(self) -> None:
        self.assertTrue({128, 512, 2048} <= set(benchmark_cli.GEMM_ROWS))
        self.assertEqual(benchmark_cli._parser().parse_args([]).rows, benchmark_cli.GEMM_ROWS)

    def test_validates_arguments(self) -> None:
        cases = (
            ([], "--method is required"),
            (["--mode", "course"], "--method is required"),
            (["--mode", "gemm", "--method", "rtn"], "--method is only valid in course mode"),
            (["--method", "unknown"], "argument --method: invalid choice"),
            (["--method", "rtn", "--zero-point", "scalar"], "--zero-point is only valid in gemm mode"),
            (["--mode", "gemm", "--zero-point", "mixed"], "invalid choice: 'mixed'"),
            (["--mode", "gemm", "--repeats", "0"], "argument --repeats: expected an integer >= 1"),
            (["--mode", "gemm", "--repeats", "1.5"], "argument --repeats: invalid"),
            (["--mode", "gemm", "--rows", "1,0"], "argument --rows: expected comma-separated positive"),
            (["--mode", "gemm", "--rows", "1,,2"], "argument --rows"),
            (["--mode", "gemm", "--rows", "a"], "argument --rows"),
            (["--mode", "gemm", "--rows", ""], "argument --rows"),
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


def _case(m: int, w4: float | None, dense: float = 20.0, error: float = 1e-4) -> dict:
    case = {"m": m, "dense_latency": {"p50_us": dense, "p90_us": dense}}
    if w4 is not None:
        case.update(
            w4a16_latency={"p50_us": w4, "p90_us": w4}, speedup_vs_dense=dense / w4,
            kernel_error={"max_abs": 0.0, "relative_l2": error},
        )
    return case


def _gemm_report(
    commit: str, w4: float, *, started: str, block_m: int = 64, dense: float = 20.0
) -> dict:
    return {
        "mode": "gemm",
        "gemm": [
            {"projection": "self_attn.q_proj", "zero_point": zero_point,
             "cases": [_case(1, w4, dense), _case(128, 2 * w4, 2 * dense)]}
            for zero_point in ("scalar", "grouped")
        ],
        "run": {"started_utc": started},
        "environment": {"git": {"commit": commit, "dirty": False}},
        "kernel_tuning": {
            "gemm": {"autotuned": [{"M_BUCKET": 128, "N": 2048, "K": 2048, "arg_dtypes": ["torch.float16"],
                                    "BLOCK_M": block_m, "BLOCK_N": 64, "num_warps": 4}]},
            "gemv": {"tuned": {"2048x2048|zero=8": {"BLOCK_N": 64, "SPLIT_K": 4, "t_gpu_ms": 0.01}}},
        },
    }


def _model_metrics(ppl: float, packed: int = 0) -> dict:
    return {
        "weight_bytes": 100 + packed,
        "weight_breakdown": {"packed_bytes": packed, "scales_bytes": 4, "zero_points_bytes": 2,
                             "bias_bytes": 0, "other_bytes": 94, "total_bytes": 100 + packed},
        "memory": {"resident_allocated_bytes": 2**20},
        "generation": {"ttft_ms_p50": 10.0, "decode_tokens_per_s": 50.0},
        "wikitext2_perplexity": {"ppl": ppl},
    }


def _course_report(method: str, ppl: float, dense_ppl: float = 10.0) -> dict:
    model = {"dense": _model_metrics(dense_ppl)}
    if method != "dense":
        model["w4a16"] = _model_metrics(ppl, packed=50)
    return {
        "mode": "course", "method": method,
        "gemm": [{"projection": "mlp.down_proj", "zero_point": "grouped",
                  "quantization_error": {"weight_relative_l2": 0.1, "output_relative_l2": 0.05},
                  "cases": [_case(1, 10.0), _case(512, 40.0, 20.0)]}],
        "model": model,
    }


class SummaryTests(unittest.TestCase):
    def test_geomean_spread_and_aggregate(self) -> None:
        self.assertAlmostEqual(summary.geomean([1, 4]), 2.0)
        self.assertAlmostEqual(summary.geomean([2.0, None, float("nan"), -1.0]), 2.0)
        self.assertIsNone(summary.geomean([]))

        stats = summary.spread([1.0, 2.0, 3.0])
        self.assertEqual((stats["mean"], stats["std"], stats["min"], stats["max"]), (2.0, 1.0, 1.0, 3.0))
        self.assertAlmostEqual(stats["cv"], 0.5)
        single = summary.spread([5.0])
        self.assertIsNone(single["std"])
        self.assertIsNone(single["cv"])
        self.assertIsNone(summary.spread([]))
        self.assertEqual(summary.aggregate([3, 1, 2])["median"], 2)
        self.assertEqual(summary.aggregate([3, 1, 2])["n"], 3)

    def test_size_classes(self) -> None:
        self.assertEqual(
            [summary.size_class(m) for m in (1, 64, 128, 256, 512, 2048)],
            ["small_m", "small_m", "course", "other", "course", "course"],
        )

    def test_sanitize_replaces_non_finite_floats(self) -> None:
        value = {"a": [float("nan"), 1.0, (float("inf"),)], "b": {"c": -float("inf"), "d": "nan", "e": 3}}

        cleaned = summary.sanitize(value)

        self.assertEqual(cleaned, {"a": [None, 1.0, [None]], "b": {"c": None, "d": "nan", "e": 3}})
        json.dumps(cleaned, allow_nan=False)

    def test_report_summary_splits_size_classes_and_zero_points(self) -> None:
        report = _gemm_report("a" * 40, 10.0, started="2026-01-01T00:00:00")
        report["gemm"][1]["cases"][0]["speedup_vs_dense"] = 8.0

        result = summary.report_summary(report)

        self.assertEqual(result["gemm_geomean_speedup"]["small_m"], summary.geomean([2.0, 8.0]))
        self.assertAlmostEqual(result["gemm_geomean_speedup"]["course"], 2.0)
        by_zero_point = result["gemm_geomean_speedup_by_zero_point"]
        self.assertAlmostEqual(by_zero_point["scalar"]["all"], 2.0)
        self.assertAlmostEqual(by_zero_point["grouped"]["small_m"], 8.0)
        self.assertNotIn("gemm_geomean_speedup_by_zero_point", summary.report_summary(_course_report("rtn", 11)))

    def test_model_comparison_aggregates_runs_and_takes_dense_from_every_course_report(self) -> None:
        reports = [
            ("rtn-1.json", _course_report("rtn", 12.0)),
            ("rtn-2.json", _course_report("rtn", 14.0)),
            ("awq.json", _course_report("awq", 11.0)),
            ("dense.json", _course_report("dense", 0.0, dense_ppl=10.5)),
            ("gemm.json", _gemm_report("a" * 40, 10.0, started="2026-01-01T00:00:00")),
        ]

        result = summary.summarize(reports)

        models = result["models"]
        self.assertEqual(list(models), ["dense", "rtn", "awq"])
        self.assertEqual(models["dense"]["metrics"]["ppl"]["n"], 4)
        self.assertEqual(models["dense"]["metrics"]["ppl"]["median"], 10.0)
        self.assertIsNone(models["dense"]["metrics"]["gemm_geomean_speedup_course"])
        rtn = models["rtn"]["metrics"]
        self.assertEqual((rtn["ppl"]["median"], rtn["ppl"]["n"]), (13.0, 2))
        self.assertAlmostEqual(rtn["ppl"]["std"], math.sqrt(2))
        self.assertEqual(rtn["metadata_bytes"]["median"], 6)
        self.assertAlmostEqual(rtn["gemm_geomean_speedup_course"]["median"], 0.5)
        self.assertAlmostEqual(rtn["gemm_geomean_speedup_small_m"]["median"], 2.0)
        markdown = summary.render_markdown(result)
        self.assertIn("Symmetric RTN (n=2)", markdown)
        self.assertIn("13.000 ± 1.414", markdown)
        self.assertIn("Dense FP16 (n=4)", markdown)
        self.assertNotIn("## A/B", markdown)

        table = next(t for t in result["gemm"] if t["method"] == "rtn")
        row = table["rows"][0]
        self.assertEqual((row["projection"], row["zero_point"], row["m"]), ("mlp.down_proj", "grouped", 1))
        self.assertEqual(row["w4a16_p50_us"]["median"], 10.0)
        self.assertEqual(row["quantization_output_relative_l2"]["median"], 0.05)

    def test_ab_table_orders_versions_by_start_time(self) -> None:
        old, new = "1" * 40, "2" * 40
        reports = [
            ("new.json", _gemm_report(new, 8.8, started="2026-01-02T00:00:00", dense=20.2)),
            ("old-1.json", _gemm_report(old, 10.0, started="2026-01-01T00:00:00")),
            ("old-2.json", _gemm_report(old, 12.0, started="2026-01-01T01:00:00")),
        ]

        (comparison,) = summary.ab_comparisons(reports)

        self.assertEqual(comparison["old"]["version"], old[:12])
        self.assertEqual(comparison["old"]["reports"], ["old-1.json", "old-2.json"])
        self.assertEqual(comparison["new"]["version"], new[:12])
        self.assertEqual(len(comparison["rows"]), 4)
        for row in comparison["rows"]:
            self.assertAlmostEqual(row["ratio"], 0.8)
            self.assertAlmostEqual(row["dense_ratio"], 1.01)
        self.assertAlmostEqual(comparison["geomean_ratio"]["all"], 0.8)
        self.assertAlmostEqual(comparison["geomean_ratio"]["course"], 0.8)
        self.assertAlmostEqual(comparison["dense_geomean_ratio"], 1.01)
        self.assertIn(f"## A/B: `{old[:12]}` (n=2) → `{new[:12]}` (n=1)", summary.render_markdown(
            summary.summarize(reports)
        ))

    def test_lists_autotune_choices_that_differ_between_runs(self) -> None:
        reports = [
            ("a.json", _gemm_report("1" * 40, 10.0, started="1", block_m=64)),
            ("b.json", _gemm_report("1" * 40, 10.0, started="2", block_m=128)),
        ]

        (difference,) = summary.autotune_differences(reports)

        self.assertTrue(difference["kernel"].startswith("gemm M_BUCKET=128 N=2048 K=2048"))
        self.assertEqual(set(difference["configs"]), {"a.json", "b.json"})
        self.assertIn("BLOCK_M=128", difference["configs"]["b.json"])

    def test_cli_skips_non_reports_and_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            earlier_summary = summary.summarize([("rtn.json", _course_report("rtn", 12.0))])
            for name, data in (("rtn.json", _course_report("rtn", 12.0)), ("summary.json", earlier_summary)):
                paths.append(Path(directory, name))
                paths[-1].write_text(json.dumps(data))
            paths.append(Path(directory, "empty.json"))
            paths[-1].write_text("")
            out = Path(directory, "summary.json")
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                summary.main([*map(str, paths), "--json", str(out)])

            written = json.loads(out.read_text())
        self.assertEqual([report["file"] for report in written["reports"]], [str(paths[0])])
        self.assertIn("not a benchmark report", stderr.getvalue())
        self.assertIn("## Model comparison", stdout.getvalue())

    def test_runs_without_torch(self) -> None:
        code = "import sys, benchmarks.summary; sys.exit('torch' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


def _completed(stdout: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], 0, stdout=stdout, stderr="")


class EnvironmentTests(unittest.TestCase):
    STATE = "585, 5000, 1590, 5001, 41, 27.31, 70.00, 70.00, P0, 0, 300, 0x0000000000000004\n"

    def test_git_info_is_none_when_git_fails(self) -> None:
        for error in (FileNotFoundError("git"), subprocess.CalledProcessError(128, ["git"])):
            with self.subTest(error=type(error).__name__), patch.object(
                environment.subprocess, "run", side_effect=error
            ):
                self.assertEqual(environment.git_info(), {"commit": None, "branch": None, "dirty": None})

    def test_git_info_reads_commit_branch_and_tracked_changes(self) -> None:
        def run(command: list[str], **_: object) -> subprocess.CompletedProcess:
            if "status" in command:
                return _completed(" M w4a16/linear.py\n")
            return _completed("main\n" if "--abbrev-ref" in command else "abc123\n")

        with patch.object(environment.subprocess, "run", side_effect=run):
            self.assertEqual(environment.git_info(), {"commit": "abc123", "branch": "main", "dirty": True})

    def test_gpu_state_without_nvidia_smi(self) -> None:
        with patch.object(environment.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")):
            state = environment.gpu_state("start", "GPU-1")
        self.assertEqual(state["label"], "start")
        self.assertIn("FileNotFoundError", state["error"])

    def test_gpu_log_keeps_the_selected_device_if_nvidia_smi_rejects_it(self) -> None:
        def run(command: list[str], **_: object) -> subprocess.CompletedProcess:
            if "--id=GPU-1" in command:
                raise subprocess.CalledProcessError(6, command, stderr="Unknown GPU")
            return _completed(self.STATE)

        with (
            patch.object(environment, "gpu_query_id", return_value="GPU-1"),
            patch.object(environment.subprocess, "run", side_effect=run),
        ):
            log = environment.GpuStateLog()
            log("start")

        self.assertEqual(log.gpu_id, "GPU-1")
        self.assertNotIn("clocks.sm", log.records[0])
        self.assertIn("Unknown GPU", log.records[0]["error"])

    def test_gpu_state_rejects_ambiguous_device(self) -> None:
        with patch.object(environment.subprocess, "run", return_value=_completed(self.STATE * 2)):
            state = environment.gpu_state("after")
        self.assertIn("error", state)
        self.assertNotIn("clocks.sm", state)

    def test_gpu_state_falls_back_to_throttle_reasons_and_parses_values(self) -> None:
        commands = []

        def run(command: list[str], **_: object) -> subprocess.CompletedProcess:
            commands.append(command)
            if "clocks_event_reasons.active" in command[1]:
                raise subprocess.CalledProcessError(2, command, stderr="Field is not a valid field to query.")
            return _completed(self.STATE)

        with patch.object(environment.subprocess, "run", side_effect=run):
            state = environment.gpu_state("after", "GPU-1")

        self.assertEqual(len(commands), 2)
        self.assertTrue(all("--id=GPU-1" in command for command in commands))
        self.assertEqual((state["clocks.sm"], state["power.draw"], state["pstate"]), (585, 27.31, "P0"))
        self.assertEqual(state["clocks_throttle_reasons.active"], "0x0000000000000004")
        self.assertNotIn("errors", state)

    def test_gpu_state_records_unsupported_fields_as_none(self) -> None:
        def run(command: list[str], **_: object) -> subprocess.CompletedProcess:
            fields = command[1].split("=", 1)[1].split(",")
            if len(fields) > 1 or fields == ["power.draw"]:
                raise subprocess.CalledProcessError(6, command, stderr="Field is not supported.")
            return _completed("[N/A]\n" if fields == ["clocks.max.mem"] else "7\n")

        with patch.object(environment.subprocess, "run", side_effect=run):
            state = environment.gpu_state("end")

        self.assertIsNone(state["power.draw"])
        self.assertIsNone(state["clocks.max.mem"])
        self.assertEqual(state["temperature.gpu"], 7)
        self.assertEqual(state["clocks_event_reasons.active"], 7)
        self.assertEqual(list(state["errors"]), ["power.draw"])

    def test_collect_environment_limits_metadata_and_hides_home(self) -> None:
        home = os.path.expanduser("~")
        with (
            patch.object(environment.subprocess, "run", side_effect=FileNotFoundError("git")),
            patch.object(torch.cuda, "get_device_properties", side_effect=RuntimeError("no GPU")),
            patch.dict(os.environ, {"TRITON_CACHE_DIR": f"{home}/.triton/cache", "TRITON_API_KEY": "test"}),
        ):
            env = environment.collect_environment()
            log = environment.GpuStateLog()
            log("start")

        self.assertEqual(env["git"], {"commit": None, "branch": None, "dirty": None})
        self.assertIsNone(env["gpu"]["name"])
        self.assertIsNone(env["gpu"]["driver"])
        self.assertEqual(env["env"]["TRITON_CACHE_DIR"], "~/.triton/cache")
        self.assertNotIn("TRITON_API_KEY", env["env"])
        self.assertNotIn(home, json.dumps(env))
        self.assertIsNone(log.gpu_id)
        self.assertEqual(log.records[0]["label"], "start")


def _timing(p50: float, host: float) -> GemmTiming:
    return GemmTiming(CudaLatency(p50, p50 + 1), host)


class ReportHelperTests(unittest.TestCase):
    def test_calibration_samples_both_train_windows_with_the_course_seed(self) -> None:
        # 513 tokens give exactly two possible 512-token windows, starting at 0 and 1.
        with patch("benchmarks.model.wikitext_ids", return_value=torch.arange(513)[None]) as load:
            samples = calibration_ids(sentinel.tokenizer)

        load.assert_called_once_with(sentinel.tokenizer, "train")
        starts = torch.randint(2, (128, 1), generator=torch.Generator().manual_seed(0))
        torch.testing.assert_close(samples, starts + torch.arange(512))

    def test_gemm_case_reports_medians_and_individual_repeats(self) -> None:
        timings = {
            "dense": [_timing(30.0, 40.0), _timing(20.0, 35.0), _timing(25.0, 38.0)],
            "w4a16": [_timing(10.0, 50.0), _timing(12.0, 60.0), _timing(11.0, 55.0)],
        }

        case = benchmark_cli._gemm_case(1, timings, (0.5, 1e-3))

        self.assertEqual((case["regime"], case["size_class"]), ("gemv", "small_m"))
        self.assertEqual(case["dense_latency"], {"p50_us": 25.0, "p90_us": 26.0})
        self.assertEqual(case["w4a16_latency"], {"p50_us": 11.0, "p90_us": 12.0})
        self.assertAlmostEqual(case["speedup_vs_dense"], 25.0 / 11.0)
        self.assertEqual((case["w4a16_max_abs_error"], case["w4a16_relative_l2_error"]), (0.5, 1e-3))
        self.assertEqual(case["kernel_error"]["relative_l2"], 1e-3)
        self.assertEqual((case["dense_host_us"], case["w4a16_host_us"]), (38.0, 55.0))
        self.assertEqual(case["repeats"]["w4a16_p50_us"], [10.0, 12.0, 11.0])
        self.assertEqual(case["repeats"]["speedup_vs_dense"], [3.0, 20.0 / 12.0, 25.0 / 11.0])
        self.assertEqual(case["stats"]["w4a16_p50_us"]["min"], 10.0)
        self.assertAlmostEqual(case["stats"]["w4a16_p50_us"]["cv"], 1.0 / 11.0)

        dense_only = benchmark_cli._gemm_case(512, {"dense": timings["dense"][:1]}, None)
        self.assertEqual((dense_only["regime"], dense_only["size_class"]), ("gemm", "course"))
        self.assertNotIn("speedup_vs_dense", dense_only)
        self.assertNotIn("kernel_error", dense_only)
        self.assertIsNone(dense_only["stats"]["dense_p50_us"]["std"])

    def test_time_interleaved_alternates_operations(self) -> None:
        calls = []

        def fake_cuda(operation: Any, *, device: object) -> CudaLatency:
            calls.append(("cuda", operation()))
            return CudaLatency(1.0, 2.0)

        def fake_host(operation: Any, *, device: object) -> float:
            calls.append(("host", operation()))
            return 3.0

        with (
            patch("benchmarks.gemm.time_cuda", side_effect=fake_cuda),
            patch("benchmarks.gemm.time_host", side_effect=fake_host),
        ):
            timings = time_interleaved({"dense": lambda: "d", "w4a16": lambda: "w"}, device=None, repeats=2)

        self.assertEqual([name for kind, name in calls if kind == "cuda"], ["d", "w", "d", "w"])
        self.assertEqual(timings["w4a16"], [GemmTiming(CudaLatency(1.0, 2.0), 3.0)] * 2)

    def test_combine_rounds_takes_median_timings_and_max_bytes(self) -> None:
        rounds = [
            {"ttft_ms_p50": 1.0, "peak_allocated_bytes": 10},
            {"ttft_ms_p50": 3.0, "peak_allocated_bytes": 12},
            {"ttft_ms_p50": 2.0, "peak_allocated_bytes": 11},
        ]

        combined = benchmark_cli._combine_rounds(rounds)

        self.assertEqual((combined["ttft_ms_p50"], combined["peak_allocated_bytes"]), (2.0, 12))
        self.assertEqual(combined["repeats"]["ttft_ms_p50"], [1.0, 3.0, 2.0])
        self.assertEqual(combined["stats"]["ttft_ms_p50"]["std"], 1.0)
        self.assertNotIn("peak_allocated_bytes", combined["stats"])

    def test_weight_breakdown_by_role_counts_tied_storage_once(self) -> None:
        model = _tied_model("cpu", bias=torch.zeros(16, dtype=torch.float16))
        layer = model.projection
        model.scalar = W4Linear(layer.packed.clone(), layer.scales.clone(), 8, group_size=8)

        breakdown = benchmark_cli._weight_breakdown(model)

        self.assertEqual(breakdown, {
            "packed_bytes": 128, "scales_bytes": 64, "zero_points_bytes": 16, "bias_bytes": 32,
            "other_bytes": 256, "total_bytes": 496,
        })

    def test_quantization_error_uses_the_fp16_equivalent_weight(self) -> None:
        rng = torch.Generator().manual_seed(0)
        weight = torch.randn((6, 8), generator=rng).half()
        x = torch.randn((5, 8), generator=rng).half()
        input_scale = torch.rand(8, generator=rng) + 0.5
        output_scale = torch.rand(6, generator=rng) + 0.5
        # AWQ stores diag(1 / output_scale) @ W @ diag(input_scale).
        stored = (weight.float() / output_scale[:, None] * input_scale[None, :]).half()

        exact = benchmark_cli._quantization_error(weight, stored, x, input_scale, output_scale)
        self.assertLess(exact["weight_relative_l2"], 2e-3)
        self.assertLess(exact["output_relative_l2"], 2e-3)
        self.assertEqual(exact["tokens"], 5)

        off = benchmark_cli._quantization_error(weight, (weight.float() * 1.1).half(), x, None, None)
        self.assertAlmostEqual(off["weight_relative_l2"], 0.1, places=3)
        self.assertAlmostEqual(off["output_relative_l2"], 0.1, places=3)
        expected_max = (F.linear(x.float(), weight.float()) * 0.1).abs().max().item()
        self.assertAlmostEqual(off["output_max_abs"], expected_max, delta=2e-2)

    def test_layer0_inputs_capture_projection_inputs(self) -> None:
        torch.manual_seed(0)
        model = _tiny_llama()
        ids = torch.arange(6)[None]
        inputs = benchmark_cli._layer0_inputs(model, ids)

        self.assertEqual(set(inputs), set(benchmark_cli.PROJECTIONS))
        self.assertEqual(tuple(inputs["self_attn.q_proj"].shape), (6, 32))
        self.assertEqual(tuple(inputs["mlp.down_proj"].shape), (6, 64))
        torch.testing.assert_close(inputs["self_attn.q_proj"], inputs["self_attn.k_proj"])
        self.assertFalse(model.model.layers[0].self_attn.q_proj._forward_pre_hooks)

    def test_generation_memory_covers_timed_requests_only(self) -> None:
        events = []

        def request(_model: nn.Module, _prompt: Tensor, _new_tokens: int) -> tuple[float, float, float]:
            events.append("request")
            return 10.0, 127.0, 137.0

        with (
            patch("benchmarks.model._time_generation", side_effect=request),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "empty_cache", side_effect=lambda: events.append("empty_cache")),
            patch.object(torch.cuda, "reset_peak_memory_stats", side_effect=lambda *_: events.append("reset")),
            patch.object(torch.cuda, "memory_allocated", return_value=100),
            patch.object(torch.cuda, "max_memory_allocated", return_value=150),
            patch.object(torch.cuda, "max_memory_reserved", return_value=200),
        ):
            metrics = benchmark_generation(
                nn.Identity(), torch.zeros((1, 4), dtype=torch.long), warmup=2, repeats=3
            )

        self.assertEqual(events, ["request"] * 2 + ["empty_cache", "reset"] + ["request"] * 3)
        self.assertEqual(
            (metrics["allocated_before_bytes"], metrics["peak_allocated_bytes"], metrics["peak_reserved_bytes"]),
            (100, 150, 200),
        )
        self.assertAlmostEqual(metrics["ttft_ms_p50"], 10.0)
        self.assertAlmostEqual(metrics["prefill_tokens_per_s"], 400.0)
        self.assertAlmostEqual(metrics["tpot_ms_p50"], 1.0)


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

        self.assertEqual(kernel_error(layer, x, w_hat), (0.0, 0.0))
        timings = time_interleaved(
            {"dense": lambda: F.linear(x, dense_weight), "w4a16": lambda: layer(x)}, device=x.device, repeats=2
        )

        for samples in timings.values():
            self.assertEqual(len(samples), 2)
            for sample in samples:
                self.assertGreater(sample.latency.p50_us, 0)
                self.assertGreaterEqual(sample.latency.p90_us, sample.latency.p50_us)
                self.assertGreater(sample.host_us, 0)

    def test_weight_bytes_counts_tied_parameters_and_packed_metadata(self) -> None:
        breakdown = benchmark_cli._weight_breakdown(_tied_model("cuda"))
        self.assertEqual(breakdown["total_bytes"], 16 * (8 * 2 + 4 + 2 + 1))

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
        model = _tiny_llama().cuda().half()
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
        self.assertGreaterEqual(metrics["peak_allocated_bytes"], metrics["allocated_before_bytes"])
        self.assertGreaterEqual(metrics["peak_reserved_bytes"], metrics["peak_allocated_bytes"])
