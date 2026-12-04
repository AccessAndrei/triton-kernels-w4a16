"""Record the code version, software, hardware and GPU clock state of a benchmark run.

Nothing here raises: what cannot be determined is recorded as None. Reports
must not identify people, so no user names, hostnames, home paths, emails or
git remotes are recorded.
"""

import os
import platform
import re
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("torch", "triton", "transformers", "datasets", "numpy")
ENV_VARS = ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "CUBLAS_WORKSPACE_CONFIG")  # and TRITON_*
GPU_FIELDS = (
    "clocks.sm", "clocks.mem", "clocks.max.sm", "clocks.max.mem", "temperature.gpu", "power.draw",
    "power.limit", "enforced.power.limit", "pstate", "utilization.gpu", "memory.used",
)
# Newer drivers renamed clocks_throttle_reasons to clocks_event_reasons. Bitmask, e.g. 0x4 = SW power cap.
REASON_FIELDS = ("clocks_event_reasons.active", "clocks_throttle_reasons.active")
TIMEOUT_S = 10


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
        except Exception:
            info[key] = None
        else:
            info[key] = bool(output) if key == "dirty" else output
    return info


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except Exception:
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
    """Query nvidia-smi for one GPU. Raises if nvidia-smi is missing or rejects a field."""
    command = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    if gpu_id:
        command.append(f"--id={gpu_id}")
    line = _run(command).splitlines()[0]
    values = line.split(",")
    if len(values) != len(fields):
        raise ValueError(f"expected {len(fields)} values, got {line!r}")
    return [_parse(value) for value in values]


def gpu_query_id(device: torch.device | None = None) -> str | None:
    """nvidia-smi --id of the GPU torch uses. The UUID, because CUDA and nvidia-smi may number GPUs differently."""
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid)
    except Exception:
        return None
    return uuid if uuid.startswith(("GPU-", "MIG-")) else f"GPU-{uuid}"


def gpu_state(label: str, gpu_id: str | None = None) -> dict:
    """One labelled nvidia-smi snapshot. A field nvidia-smi cannot report is None, its reason goes to "errors"."""
    record: dict = {"label": label, "utc": utc_now()}
    for reasons in REASON_FIELDS:
        fields = (*GPU_FIELDS, reasons)
        try:
            record.update(zip(fields, nvidia_smi(fields, gpu_id)))
            return record
        except (OSError, subprocess.TimeoutExpired) as error:  # no usable nvidia-smi
            record["error"] = _error(error)
            return record
        except Exception:
            pass
    # This driver rejects some field: ask for one field at a time.
    errors = {}
    for field in GPU_FIELDS:
        try:
            record[field] = nvidia_smi((field,), gpu_id)[0]
        except Exception as error:
            record[field], errors[field] = None, _error(error)
    for field in REASON_FIELDS:
        try:
            record[field] = nvidia_smi((field,), gpu_id)[0]
            break
        except Exception as error:
            reason_error = _error(error)
    else:
        record[REASON_FIELDS[0]], errors[REASON_FIELDS[0]] = None, reason_error
    if errors:
        record["errors"] = errors
    return record


class GpuStateLog:
    """Callable that appends labelled gpu_state() snapshots of one GPU to .records."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.gpu_id = gpu_query_id(device)
        if self.gpu_id is not None:
            try:
                nvidia_smi(("name",), self.gpu_id)
            except Exception:  # nvidia-smi does not know this id: let it pick its first GPU
                self.gpu_id = None
        self.records: list[dict] = []

    def __call__(self, label: str) -> None:
        self.records.append(gpu_state(label, self.gpu_id))


def collect_environment(device: torch.device | None = None) -> dict:
    """Code version, software and GPU of this run."""
    gpu: dict = dict.fromkeys(("name", "capability", "sm_count", "total_memory_bytes", "driver"))
    try:
        props = torch.cuda.get_device_properties(device)
        gpu.update(
            name=props.name, capability=[props.major, props.minor],
            sm_count=props.multi_processor_count, total_memory_bytes=props.total_memory,
        )
    except Exception:
        pass
    try:
        gpu["driver"] = nvidia_smi(("driver_version",))[0]
    except Exception:
        pass
    try:
        cudnn = torch.backends.cudnn.version()
    except Exception:
        cudnn = None
    return {
        "git": git_info(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _package_version(name) for name in PACKAGES},
        "cuda": torch.version.cuda,
        "cudnn": cudnn,
        "gpu": gpu,
        "env": {
            key: _scrub(value) for key, value in sorted(os.environ.items())
            if key in ENV_VARS or key.startswith("TRITON_")
        },
    }
