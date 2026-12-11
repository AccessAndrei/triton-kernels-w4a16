"""Collect benchmark metadata and GPU snapshots without recording personal paths."""

import os
import platform
import re
import subprocess
from contextlib import suppress
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("torch", "triton", "transformers", "datasets", "numpy")
ENV_VARS = (
    "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "CUBLAS_WORKSPACE_CONFIG",
    "TRITON_ALWAYS_COMPILE", "TRITON_CACHE_DIR", "TRITON_INTERPRET",
)
GPU_FIELDS = (
    "clocks.sm", "clocks.mem", "clocks.max.sm", "clocks.max.mem", "temperature.gpu", "power.draw",
    "power.limit", "enforced.power.limit", "pstate", "utilization.gpu", "memory.used",
)
# Newer drivers renamed clocks_throttle_reasons to clocks_event_reasons. Bitmask, e.g. 0x4 = SW power cap.
REASON_FIELDS = ("clocks_event_reasons.active", "clocks_throttle_reasons.active")
TIMEOUT_S = 10
COMMAND_ERRORS = (OSError, subprocess.SubprocessError, ValueError)
CUDA_ERRORS = (AssertionError, AttributeError, RuntimeError)


def utc_now() -> str:
    """Current UTC time, ISO 8601."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _scrub(text: str) -> str:
    """Hide the home directory and the user name."""
    home = os.path.expanduser("~")
    if len(home) > 1:
        text = text.replace(home, "~")
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or os.environ.get("USERNAME")
    if user:
        text = re.sub(rf"(?<![\w.-]){re.escape(user)}(?![\w.-])", "<user>", text)
    return text


def _error(error: Exception) -> str:
    lines = (getattr(error, "stderr", None) or str(error)).strip().splitlines()
    return _scrub(f"{type(error).__name__}: {lines[0] if lines else ''}")[:200]


def _run(command: list[str]) -> str:
    return subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=TIMEOUT_S, cwd=REPO_ROOT
    ).stdout.strip()


def git_info() -> dict[str, str | bool | None]:
    """Commit, branch and dirty flag. Untracked files (e.g. fresh results) do not make the tree dirty."""
    commands = {
        "commit": ["git", "rev-parse", "HEAD"],
        "branch": ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        "dirty": ["git", "status", "--porcelain", "--untracked-files=no"],
    }
    info: dict[str, str | bool | None] = {}
    for key, command in commands.items():
        try:
            output = _run(command)
        except COMMAND_ERRORS:
            info[key] = None
        else:
            info[key] = bool(output) if key == "dirty" else output
    return info


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except (PackageNotFoundError, OSError):
        return None


def _parse(value: str) -> int | float | str | None:
    value = value.strip()
    if not value or value == "N/A" or value.startswith("["):  # [N/A], [Not Supported]
        return None
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def nvidia_smi(fields: tuple[str, ...], gpu_id: str | None = None) -> list[int | float | str | None]:
    """Read exactly one GPU, even if CUDA did not supply a UUID."""
    command = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    if gpu_id:
        command.append(f"--id={gpu_id}")
    (line,) = _run(command).splitlines()
    values = line.split(",")
    if len(values) != len(fields):
        raise ValueError(f"expected {len(fields)} values, got {line!r}")
    return [_parse(value) for value in values]


def gpu_query_id(device: torch.device | None = None) -> str | None:
    """Identify the CUDA device by UUID since GPU indices can differ across tools."""
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid)
    except CUDA_ERRORS:
        return None
    return uuid if uuid.startswith(("GPU-", "MIG-")) else f"GPU-{uuid}"


def _gpu_metrics(gpu_id: str | None) -> dict:
    for reasons in REASON_FIELDS:
        fields = (*GPU_FIELDS, reasons)
        try:
            return dict(zip(fields, nvidia_smi(fields, gpu_id)))
        except subprocess.CalledProcessError:
            continue

    # Check that the selected GPU exists before isolating unsupported fields.
    if gpu_id:
        nvidia_smi(("name",), gpu_id)
    record: dict = {}
    errors = {}
    for names in [(field,) for field in GPU_FIELDS] + [REASON_FIELDS]:
        for field in names:
            try:
                record[field] = nvidia_smi((field,), gpu_id)[0]
                break
            except subprocess.CalledProcessError as error:
                message = _error(error)
        else:
            record[names[0]] = None
            errors[names[0]] = message
    if errors:
        record["errors"] = errors
    return record


def gpu_state(label: str, gpu_id: str | None = None) -> dict:
    """Keep the measurement label and timestamp even when telemetry is unavailable."""
    record = {"label": label, "utc": utc_now()}
    try:
        record.update(_gpu_metrics(gpu_id))
    except COMMAND_ERRORS as error:
        record["error"] = _error(error)
    return record


class GpuStateLog:
    """Record snapshots of the same CUDA device throughout a benchmark."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.gpu_id = gpu_query_id(device)
        self.records: list[dict] = []

    def __call__(self, label: str) -> None:
        self.records.append(gpu_state(label, self.gpu_id))


def collect_environment(device: torch.device | None = None) -> dict:
    """Code version, software and GPU of this run."""
    gpu: dict = dict.fromkeys(("name", "capability", "sm_count", "total_memory_bytes", "driver"))
    with suppress(*CUDA_ERRORS):
        props = torch.cuda.get_device_properties(device)
        gpu.update(
            name=props.name, capability=[props.major, props.minor],
            sm_count=props.multi_processor_count, total_memory_bytes=props.total_memory,
        )
    with suppress(*COMMAND_ERRORS):
        gpu["driver"] = nvidia_smi(("driver_version",), gpu_query_id(device))[0]
    cudnn = None
    with suppress(RuntimeError, OSError):
        cudnn = torch.backends.cudnn.version()
    return {
        "git": git_info(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _package_version(name) for name in PACKAGES},
        "cuda": torch.version.cuda,
        "cudnn": cudnn,
        "gpu": gpu,
        "env": {key: _scrub(os.environ[key]) for key in ENV_VARS if key in os.environ},
    }
