"""Use a W4A16 GEMM as a PyTorch layer."""

from collections.abc import Callable

from torch import Tensor, nn

from .kernels.gemm import linear_w4a16

MatmulKernel = Callable[[Tensor, Tensor, Tensor, int | Tensor, int], Tensor]


class W4Linear(nn.Module):
    """Apply prepacked weights to activations [*, K] and return [*, N]."""

    zeros: int | Tensor
    bias: Tensor | None

    def __init__(
        self,
        packed: Tensor,
        scales: Tensor,
        zeros: int | Tensor,
        group_size: int,
        *,
        kernel: MatmulKernel = linear_w4a16,
        bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = 8 * packed.shape[0]
        self.out_features = packed.shape[1]
        self.group_size = group_size
        self.kernel = kernel
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        if isinstance(zeros, Tensor):
            self.register_buffer("zeros", zeros)
        else:
            self.zeros = zeros
        self.register_buffer("bias", bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.size(-1) != self.in_features:
            raise ValueError(f"W4Linear expects input K={self.in_features}, got {x.size(-1)}")
        flat_x = x.reshape(-1, self.in_features).contiguous()
        y = self.kernel(flat_x, self.packed, self.scales, self.zeros, self.group_size)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.out_features)

    # state_dict saves tensor buffers automatically. These hooks save a Python int zero point.
    def get_extra_state(self) -> int | None:
        return self.zeros if isinstance(self.zeros, int) else None

    def set_extra_state(self, state: int | None) -> None:
        if state is not None:
            self.zeros = state
