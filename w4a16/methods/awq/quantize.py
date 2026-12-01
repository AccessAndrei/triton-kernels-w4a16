"""Model-level entry point for AWQ."""

from torch import Tensor, nn


def quantize_model(
    model: nn.Module, *, group_size: int, calibration_ids: Tensor
) -> None:
    """Calibrate with token IDs and replace Llama projections in place."""
    raise NotImplementedError("Implement model calibration and quantization for AWQ")
