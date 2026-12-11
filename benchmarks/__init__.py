"""Command-line benchmarks for W4A16 inference."""

import argparse


def positive_int(text: str) -> int:
    """Parse a positive count for benchmark and profiler commands."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {text!r}")
    return value
