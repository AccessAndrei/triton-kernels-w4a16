"""Summarise benchmark JSON reports as Markdown tables.

    python -m benchmarks.summary results/*.json [--json summary.json]

Standard library only, so it runs without torch. The benchmark CLI reuses the
helpers here for the statistics it writes into every report.
"""

import argparse
import json
import math
import statistics
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

COURSE_ROWS = (128, 512, 2048)  # assignment sizes
SMALL_M = 128  # smaller M is "small_m": decode and small batches
SPEEDUP_CLASSES = ("course", "small_m", "all")
LABELS = {"dense": "Dense FP16", "rtn": "Symmetric RTN", "rtn_asym": "Asymmetric RTN", "awq": "AWQ"}
GEMM_CONFIG_KEYS = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "GROUP_M", "SPLIT_K", "PACKED_LOAD", "num_warps", "num_stages")
GEMV_CONFIG_KEYS = ("BLOCK_N", "BLOCK_K", "SPLIT_K", "REDUCE", "num_warps")


# ----------------------------- statistics shared with the benchmark CLI -----------------------------
def size_class(m: int) -> str:
    """'course' for M = 128, 512, 2048, 'small_m' for M < 128, 'other' for the remaining M."""
    if m in COURSE_ROWS:
        return "course"
    return "small_m" if m < SMALL_M else "other"


def _numbers(values: Iterable) -> list[float]:
    return [
        float(value) for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    ]


def geomean(values: Iterable) -> float | None:
    """Geometric mean of the positive finite values, None if there are none."""
    positive = [value for value in _numbers(values) if value > 0]
    return statistics.geometric_mean(positive) if positive else None


def spread(values: Iterable) -> dict[str, float | None] | None:
    """Mean, sample std, min, max and cv = std / mean. std and cv need two values."""
    values = _numbers(values)
    if not values:
        return None
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else None
    cv = std / mean if std is not None and mean else None
    return {"mean": mean, "std": std, "min": min(values), "max": max(values), "cv": cv}


def aggregate(values: Iterable) -> dict[str, float | int | None] | None:
    """Across runs: median, mean, std, min, max, cv and n."""
    values = _numbers(values)
    if not values:
        return None
    return {"median": statistics.median(values), **spread(values), "n": len(values)}


def sanitize(value: object) -> object:
    """Replace NaN and infinities with None recursively, as json.dumps(allow_nan=False) requires."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value


def gemm_geomean_speedup(gemm: Iterable[dict]) -> dict[str, float | None]:
    """Geometric mean of speedup_vs_dense over the GEMM cases of each size class and over all cases."""
    speedups = {name: [] for name in SPEEDUP_CLASSES}
    for entry in gemm:
        for case in entry.get("cases", []):
            if case.get("speedup_vs_dense") is None:
                continue
            for name in (size_class(case["m"]), "all"):
                if name in speedups:
                    speedups[name].append(case["speedup_vs_dense"])
    return {name: geomean(values) for name, values in speedups.items()}


def _zero_point(report: dict, entry: dict) -> str | None:
    # Reports from before the zero_point key: the gemm mode only had the scalar zero point.
    return entry.get("zero_point") or ("scalar" if report.get("mode") == "gemm" else None)


def report_summary(report: dict) -> dict:
    """The "summary" block of a report."""
    gemm = report.get("gemm", [])
    summary = {"gemm_geomean_speedup": gemm_geomean_speedup(gemm)}
    if report.get("mode") == "gemm":
        formats = dict.fromkeys(_zero_point(report, entry) for entry in gemm)
        summary["gemm_geomean_speedup_by_zero_point"] = {
            name: gemm_geomean_speedup(entry for entry in gemm if _zero_point(report, entry) == name)
            for name in formats
        }
    return summary


# ----------------------------- across reports -----------------------------
def _get(data: object, *path: str) -> object:
    for key in path:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def _sum(*values: object) -> float | None:
    return None if any(value is None for value in values) else sum(values)


def _version(report: dict) -> str | None:
    """Short commit, marked +dirty for uncommitted changes to tracked files."""
    git = _get(report, "environment", "git") or {}
    if not git.get("commit"):
        return None
    return git["commit"][:12] + ("+dirty" if git.get("dirty") else "")


def _groups(reports: list[tuple[str, dict]]) -> dict[tuple[str, str | None], list[tuple[str, dict]]]:
    groups: dict[tuple[str, str | None], list[tuple[str, dict]]] = {}
    for name, report in reports:
        groups.setdefault((report.get("mode", "course"), report.get("method")), []).append((name, report))
    return groups


def _group_label(mode: str, method: str | None) -> str:
    return "Synthetic GEMM" if mode == "gemm" else LABELS.get(method, str(method))


def _mib(value: float) -> str:
    return f"{value / 2**20:.1f}"


def _fixed(digits: int) -> Callable[[float], str]:
    return lambda value: f"{value:.{digits}f}"


def _sci(value: float) -> str:
    return f"{value:.2e}"


MetricValue = Callable[[dict, dict, str], object]  # (report, model metrics, variant) -> value
MODEL_METRICS: tuple[tuple[str, str, Callable[[float], str], MetricValue], ...] = (
    ("ppl", "WikiText-2 PPL", _fixed(3), lambda r, m, v: _get(m, "wikitext2_perplexity", "ppl")),
    ("weight_bytes", "Weights total, MiB", _mib, lambda r, m, v: m.get("weight_bytes")),
    ("packed_bytes", "Packed INT4, MiB", _mib, lambda r, m, v: _get(m, "weight_breakdown", "packed_bytes")),
    ("metadata_bytes", "Scales + zero points, MiB", _mib, lambda r, m, v: _sum(
        _get(m, "weight_breakdown", "scales_bytes"), _get(m, "weight_breakdown", "zero_points_bytes"))),
    ("resident_allocated_bytes", "Resident allocated, MiB", _mib,
     lambda r, m, v: _get(m, "memory", "resident_allocated_bytes")),
    ("generation_peak_allocated_bytes", "Generation peak allocated, MiB", _mib,
     lambda r, m, v: _get(m, "memory", "generation_peak_allocated_bytes")),
    ("perplexity_peak_allocated_bytes", "Perplexity peak allocated, MiB", _mib,
     lambda r, m, v: _get(m, "memory", "perplexity_peak_allocated_bytes")),
    ("ttft_ms_p50", "TTFT p50, ms", _fixed(2), lambda r, m, v: _get(m, "generation", "ttft_ms_p50")),
    ("tpot_ms_p50", "TPOT p50, ms", _fixed(2), lambda r, m, v: _get(m, "generation", "tpot_ms_p50")),
    ("e2e_ms_p50", "E2E p50, ms", _fixed(1), lambda r, m, v: _get(m, "generation", "e2e_ms_p50")),
    ("prefill_tokens_per_s", "Prefill, tokens/s", _fixed(0), lambda r, m, v: _get(m, "generation", "prefill_tokens_per_s")),
    ("decode_tokens_per_s", "Decode, tokens/s", _fixed(1), lambda r, m, v: _get(m, "generation", "decode_tokens_per_s")),
    ("output_tokens_per_s", "Output, tokens/s", _fixed(1), lambda r, m, v: _get(m, "generation", "output_tokens_per_s")),
    ("gemm_geomean_speedup_course", "GEMM geomean speedup, M = 128/512/2048", _fixed(3),
     lambda r, m, v: None if v == "dense" else gemm_geomean_speedup(r.get("gemm", []))["course"]),
    ("gemm_geomean_speedup_small_m", "GEMM geomean speedup, M < 128", _fixed(3),
     lambda r, m, v: None if v == "dense" else gemm_geomean_speedup(r.get("gemm", []))["small_m"]),
)

CaseValue = Callable[[dict, dict], object]  # (case, gemm entry) -> value
GEMM_VALUES: tuple[tuple[str, str, Callable[[float], str], CaseValue], ...] = (
    ("w4a16_p50_us", "W4A16 p50, µs", _fixed(1), lambda c, e: _get(c, "w4a16_latency", "p50_us")),
    ("dense_p50_us", "FP16 p50, µs", _fixed(1), lambda c, e: _get(c, "dense_latency", "p50_us")),
    ("speedup_vs_dense", "Speedup", _fixed(2), lambda c, e: c.get("speedup_vs_dense")),
    ("kernel_relative_l2", "Kernel rel. L2", _sci, lambda c, e: (
        _get(c, "kernel_error", "relative_l2") if "kernel_error" in c else c.get("w4a16_relative_l2_error"))),
    ("quantization_weight_relative_l2", "Quant. W rel. L2", _sci,
     lambda c, e: _get(e, "quantization_error", "weight_relative_l2")),
    ("quantization_output_relative_l2", "Quant. output rel. L2", _sci,
     lambda c, e: _get(e, "quantization_error", "output_relative_l2")),
)


def model_comparison(reports: list[tuple[str, dict]]) -> dict[str, dict]:
    """Model metrics per variant. Dense FP16 comes from model.dense of every course report."""
    runs: dict[str, list[tuple[str, dict, dict]]] = {variant: [] for variant in LABELS}
    for name, report in reports:
        model = report.get("model") or {}
        if report.get("mode", "course") != "course":
            continue
        if "dense" in model:
            runs["dense"].append((name, report, model["dense"]))
        if "w4a16" in model and report.get("method") != "dense":
            runs.setdefault(report.get("method"), []).append((name, report, model["w4a16"]))
    return {
        variant: {
            "label": LABELS.get(variant, str(variant)),
            "reports": [name for name, _, _ in items],
            "metrics": {
                key: aggregate(value(report, metrics, variant) for _, report, metrics in items)
                for key, _, _, value in MODEL_METRICS
            },
        }
        for variant, items in runs.items() if items
    }


def _case_values(members: list[tuple[str, dict]]) -> dict[tuple, dict[str, list]]:
    cells: dict[tuple, dict[str, list]] = {}
    for _, report in members:
        for entry in report.get("gemm", []):
            for case in entry.get("cases", []):
                key = (entry.get("projection"), _zero_point(report, entry), case["m"])
                values = cells.setdefault(key, {name: [] for name, *_ in GEMM_VALUES})
                for name, _, _, value in GEMM_VALUES:
                    values[name].append(value(case, entry))
    return cells


def gemm_tables(reports: list[tuple[str, dict]]) -> list[dict]:
    """Per (mode, method): GEMM values per projection, zero point and M, aggregated across runs."""
    tables = []
    for (mode, method), members in _groups(reports).items():
        rows = [
            {"projection": projection, "zero_point": zero_point, "m": m,
             **{name: aggregate(values[name]) for name, *_ in GEMM_VALUES}}
            for (projection, zero_point, m), values in _case_values(members).items()
        ]
        speedups = [gemm_geomean_speedup(report.get("gemm", [])) for _, report in members]
        tables.append({
            "mode": mode,
            "method": method,
            "label": _group_label(mode, method),
            "reports": [name for name, _ in members],
            "versions": list(dict.fromkeys(_version(report) for _, report in members)),
            "gemm_geomean_speedup": {
                name: aggregate(speedup[name] for speedup in speedups) for name in SPEEDUP_CLASSES
            },
            "rows": rows,
        })
    return tables


def ab_comparisons(reports: list[tuple[str, dict]]) -> list[dict]:
    """W4A16 p50 before/after between gemm-mode reports of consecutive versions (ordered by run start)."""
    versions: dict[str, list[tuple[str, dict]]] = {}
    for name, report in reports:
        version = _version(report)
        if report.get("mode") == "gemm" and version is not None:
            versions.setdefault(version, []).append((name, report))
    order = sorted(
        versions, key=lambda version: min(_get(r, "run", "started_utc") or "" for _, r in versions[version])
    )
    comparisons = []
    for old, new in zip(order, order[1:]):
        old_cells, new_cells = _case_values(versions[old]), _case_values(versions[new])
        rows = []
        for key in old_cells:
            if key not in new_cells:
                continue
            medians = {
                f"{side}_{value}": _get(aggregate(cells[key][f"{value}_p50_us"]), "median")
                for side, cells in (("old", old_cells), ("new", new_cells)) for value in ("w4a16", "dense")
            }
            if medians["old_w4a16"] is None or medians["new_w4a16"] is None:
                continue
            projection, zero_point, m = key
            rows.append({
                "projection": projection, "zero_point": zero_point, "m": m,
                "old_w4a16_p50_us": medians["old_w4a16"],
                "new_w4a16_p50_us": medians["new_w4a16"],
                "ratio": medians["new_w4a16"] / medians["old_w4a16"],
                # Control: the FP16 baseline does not depend on the kernel change.
                "dense_ratio": (medians["new_dense"] / medians["old_dense"]
                                if medians["old_dense"] and medians["new_dense"] else None),
            })
        geomean_ratio = {
            name: geomean(row["ratio"] for row in rows if name == "all" or size_class(row["m"]) == name)
            for name in SPEEDUP_CLASSES
        }
        comparisons.append({
            "old": {"version": old, "reports": [name for name, _ in versions[old]]},
            "new": {"version": new, "reports": [name for name, _ in versions[new]]},
            "rows": rows,
            "geomean_ratio": geomean_ratio,
            "dense_geomean_ratio": geomean(row["dense_ratio"] for row in rows),
        })
    return comparisons


def _tuning_choices(report: dict) -> dict[str, str]:
    """Kernel key -> chosen config from kernel_tuning."""
    tuning = report.get("kernel_tuning") or {}
    choices = {}
    for config in _get(tuning, "gemm", "autotuned") or []:
        dtypes = "/".join(str(dtype).replace("torch.", "") for dtype in config.get("arg_dtypes", []))
        key = f"gemm M_BUCKET={config.get('M_BUCKET')} N={config.get('N')} K={config.get('K')} {dtypes}"
        choices[key.strip()] = " ".join(f"{name}={config[name]}" for name in GEMM_CONFIG_KEYS if name in config)
    for shape, config in (_get(tuning, "gemv", "tuned") or {}).items():
        chosen = " ".join(f"{name}={config[name]}" for name in GEMV_CONFIG_KEYS if name in config)
        choices[f"gemv {shape}"] = chosen or f"error: {config.get('error')}"
    return choices


def autotune_differences(reports: list[tuple[str, dict]]) -> list[dict]:
    """Kernel keys whose chosen config differs between reports of the same (mode, method)."""
    differences = []
    for (mode, method), members in _groups(reports).items():
        choices = {name: _tuning_choices(report) for name, report in members if report.get("kernel_tuning")}
        if len(choices) < 2:
            continue
        for kernel in dict.fromkeys(key for chosen in choices.values() for key in chosen):
            configs = {name: chosen[kernel] for name, chosen in choices.items() if kernel in chosen}
            if len(set(configs.values())) > 1:
                differences.append({"mode": mode, "method": method, "kernel": kernel, "configs": configs})
    return differences


def summarize(reports: list[tuple[str, dict]]) -> dict:
    return {
        "reports": [
            {"file": name, "mode": report.get("mode", "course"), "method": report.get("method"),
             "version": _version(report), "started_utc": _get(report, "run", "started_utc")}
            for name, report in reports
        ],
        "models": model_comparison(reports),
        "gemm": gemm_tables(reports),
        "ab": ab_comparisons(reports),
        "autotune_differences": autotune_differences(reports),
    }


# ----------------------------- Markdown -----------------------------
def _cell(stats: dict | None, fmt: Callable[[float], str]) -> str:
    if not stats:
        return "—"
    if stats["n"] > 1 and stats["std"] is not None:
        return f"{fmt(stats['median'])} ± {fmt(stats['std'])}"
    return fmt(stats["median"])


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _ratio(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def render_markdown(summary: dict) -> str:
    lines = ["Медиана по запускам; `± std` при n > 1.", ""]
    models = summary["models"]
    if models:
        header = ["Metric", *(f"{v['label']} (n={len(v['reports'])})" for v in models.values())]
        rows = [
            [label, *(_cell(variant["metrics"][key], fmt) for variant in models.values())]
            for key, label, fmt, _ in MODEL_METRICS
        ]
        lines += ["## Model comparison", "", *_table(header, rows), ""]

    for table in summary["gemm"]:
        rows = table["rows"]
        columns = [(name, label, fmt) for name, label, fmt, _ in GEMM_VALUES if any(row[name] for row in rows)]
        show_zero_point = any(row["zero_point"] for row in rows)
        order = {projection: index for index, projection in enumerate(dict.fromkeys(r["projection"] for r in rows))}
        rows = sorted(rows, key=lambda r: (r["zero_point"] or "", order[r["projection"]], r["m"]))
        header = ["Projection", *(["Zero point"] if show_zero_point else []), "M", *(label for _, label, _ in columns)]
        body = [
            [str(row["projection"]), *([str(row["zero_point"])] if show_zero_point else []), str(row["m"]),
             *(_cell(row[name], fmt) for name, _, fmt in columns)]
            for row in rows
        ]
        versions = [version or "unknown" for version in table["versions"]]
        lines += [f"## GEMM: {table['label']} (n={len(table['reports'])})", ""]
        if len(versions) > 1:
            lines += [f"Смешаны версии кода {', '.join(versions)}: сравнение версий — в разделе A/B.", ""]
        lines += _table(header, body)
        speedup = table["gemm_geomean_speedup"]
        if any(speedup.values()):
            lines += ["", "Geomean speedup: " + ", ".join(
                f"{name} {_cell(speedup[name], _fixed(3))}" for name in SPEEDUP_CLASSES)]
        lines.append("")

    for comparison in summary["ab"]:
        old, new = comparison["old"], comparison["new"]
        lines += [
            f"## A/B: `{old['version']}` (n={len(old['reports'])}) → `{new['version']}` (n={len(new['reports'])})",
            "",
            *_table(
                ["Projection", "Zero point", "M", "Old W4A16 p50, µs", "New W4A16 p50, µs", "New / old",
                 "FP16 new / old"],
                [[str(r["projection"]), str(r["zero_point"]), str(r["m"]), f"{r['old_w4a16_p50_us']:.1f}",
                  f"{r['new_w4a16_p50_us']:.1f}", _ratio(r["ratio"]), _ratio(r["dense_ratio"])]
                 for r in comparison["rows"]],
            ),
            "",
            "Geomean new / old (< 1: быстрее): " + ", ".join(
                f"{name} {_ratio(comparison['geomean_ratio'][name])}" for name in SPEEDUP_CLASSES
            ) + f"; FP16 control {_ratio(comparison['dense_geomean_ratio'])}",
            "",
        ]

    if summary["autotune_differences"]:
        lines += ["## Autotune differences", ""]
        for difference in summary["autotune_differences"]:
            configs = "; ".join(f"`{name}`: {config}" for name, config in difference["configs"].items())
            lines.append(f"- {_group_label(difference['mode'], difference['method'])}, {difference['kernel']}: {configs}")
        lines.append("")
    return "\n".join(lines)


def load_reports(paths: Iterable[Path]) -> list[tuple[str, dict]]:
    """Read benchmark reports; skip files that are not one (e.g. an earlier --json output)."""
    reports = []
    for path in paths:
        try:
            report = json.loads(Path(path).read_text())
        except (OSError, ValueError) as error:
            print(f"skipping {path}: {error}", file=sys.stderr)
            continue
        if not isinstance(report, dict) or not {"mode", "gemm"} <= report.keys():
            print(f"skipping {path}: not a benchmark report", file=sys.stderr)
            continue
        reports.append((str(path), report))
    return reports


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarise benchmark JSON reports as Markdown tables.")
    parser.add_argument("reports", nargs="+", type=Path, help="JSON reports of python -m benchmarks")
    parser.add_argument("--json", type=Path, help="also write the aggregated numbers to this JSON file")
    args = parser.parse_args(argv)
    summary = summarize(load_reports(args.reports))
    print(render_markdown(summary))
    if args.json is not None:
        args.json.write_text(json.dumps(sanitize(summary), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
