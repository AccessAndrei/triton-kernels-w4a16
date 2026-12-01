"""Symmetric round-to-nearest quantization for the shared INT4 layout."""

from torch import Tensor, nn, no_grad

from w4a16.linear import W4Linear
from w4a16.llama import llama_projection_paths


def quantize_pack_symmetric(
    weight: Tensor, group_size: int
) -> tuple[Tensor, Tensor, int]:
    """Quantize a contiguous CUDA FP16 weight [N, K] in symmetric groups along K.

    G divides K, and K must be divisible by 8. For each nonzero group,
    store absmax/7 as an FP16 scale, bounded to [2**-24, 9352] so both the
    scale and the reconstructed weights fit in FP16. Divide by the stored
    scale in FP32, round ties to even, and clamp signed codes to [-7, 7].
    Use scale 1 and signed code 0 for an all-zero group.

    Add 8 to the signed codes and use the layout in kernels/quantize_pack.py.
    Return contiguous packed int32 [K/8, N], contiguous FP16 scales [K/G, N],
    and the Python scalar offset 8.
    """
    raise NotImplementedError("Implement the Triton symmetric quantize+pack kernel")


@no_grad()
def quantize_model(model: nn.Module, *, group_size: int) -> None:
    """Prepare symmetric RTN weights and replace the Llama projections in place."""
    replacements: dict[str, W4Linear] = {}
    for path in llama_projection_paths(model):
        linear = model.get_submodule(path)
        packed, scales, zeros = quantize_pack_symmetric(linear.weight, group_size)
        replacements[path] = W4Linear(
            packed, scales, zeros, group_size, bias=linear.bias
        ).train(linear.training)

    for path, replacement in replacements.items():
        model.set_submodule(path, replacement)
