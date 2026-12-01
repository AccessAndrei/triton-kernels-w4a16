"""Select the decoder projections in a Llama causal language model."""

from torch import nn


_LAYER_PREFIX = "model.layers"
_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def llama_projection_paths(model: nn.Module) -> tuple[str, ...]:
    """Return the seven expected projection paths per decoder layer."""
    return tuple(
        f"{_LAYER_PREFIX}.{index}.{projection}"
        for index in range(len(model.model.layers))
        for projection in _PROJECTIONS
    )
