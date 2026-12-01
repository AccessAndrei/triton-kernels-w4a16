"""Method-specific weight preparation before inference.

Methods choose their own inputs, codes, and parameters. Packed weights use
the shared layout defined in w4a16.kernels.quantize_pack.
"""

from torch import Tensor, nn

from .awq import quantize as _awq_quantize
from .rtn import quantize as _rtn_quantize


_CALIBRATED_METHODS = {"awq": _awq_quantize}
METHODS = ("rtn", *_CALIBRATED_METHODS)


def quantize_model(
    model: nn.Module,
    *,
    method: str,
    group_size: int = 128,
    calibration_ids: Tensor | None = None,
) -> nn.Module:
    """Prepare a fresh FP16 CUDA Llama once and replace its projections in place.

    Return the same model. AWQ receives CPU torch.long IDs of shape
    [samples, tokens] and moves calibration batches to the model's device.
    RTN uses the projection weights directly.
    """
    if method == "rtn":
        _rtn_quantize.quantize_model(model, group_size=group_size)
    else:
        prepare = _CALIBRATED_METHODS.get(method)
        if prepare is None:
            raise ValueError(f"unknown quantization method: {method!r}")
        if calibration_ids is None:
            raise ValueError(f"{method} requires calibration_ids")
        prepare.quantize_model(
            model, group_size=group_size, calibration_ids=calibration_ids
        )
    return model
