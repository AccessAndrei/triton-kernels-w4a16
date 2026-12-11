"""Method-specific weight preparation before inference.

Methods choose their own inputs, codes, and parameters. Packed weights use
the shared layout defined in w4a16.kernels.quantize_pack.
"""

from torch import Tensor, nn

METHOD_LABELS = {"rtn": "Symmetric RTN", "rtn_asym": "Asymmetric RTN", "awq": "AWQ"}
METHODS = tuple(METHOD_LABELS)


def quantize_model(
    model: nn.Module,
    *,
    method: str,
    group_size: int = 128,
    calibration_ids: Tensor | None = None,
    info: dict | None = None,
) -> nn.Module:
    """Prepare a fresh FP16 CUDA Llama once and replace its projections in place.

    Return the same model. AWQ receives CPU torch.long IDs of shape
    [samples, tokens] and moves calibration batches to the model's device.
    RTN (symmetric "rtn", asymmetric "rtn_asym") uses the projection weights
    directly. If info is a dict, it receives the method, the group size and,
    for AWQ, the applied scales (input_scales / output_scales per projection
    path) and the per-layer search log.
    """
    details: dict = {}
    if method == "rtn":
        from .rtn.quantize import quantize_model as quantize_rtn

        quantize_rtn(model, group_size=group_size)
    elif method == "rtn_asym":
        from .rtn.quantize import quantize_model_asymmetric

        quantize_model_asymmetric(model, group_size=group_size)
    elif method == "awq":
        if calibration_ids is None:
            raise ValueError(f"{method} requires calibration_ids")
        from .awq.quantize import quantize_model as quantize_awq

        details = quantize_awq(model, group_size=group_size, calibration_ids=calibration_ids)
    else:
        raise ValueError(f"unknown quantization method: {method!r}")

    if info is not None:
        info.update(method=method, group_size=group_size, **details)
    return model
