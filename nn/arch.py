from collections.abc import Sequence

from torch import Tensor, nn

from .layers import Activation, BoundaryMode, PointwiseLinearConv3d, ResidualLayer3d


class ResNet3d(nn.Module):
    """Pointwise lift, residual blocks of two 3x3x3 convolutions with zero (AIRBOX) padding, pointwise
    projection; the mask zeroes padded cells inside every block."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dilations: Sequence[int],
        kernel_size: int,
        activation: Activation,
        use_norm: bool,
        zero_projection_layer: bool,
    ) -> None:
        super().__init__()
        self.lifting = PointwiseLinearConv3d(
            in_channels=in_channels,
            out_channels=hidden_channels,
            bias=False,
        )

        self.hidden = nn.ModuleList(
            [
                ResidualLayer3d(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    boundary_mode=BoundaryMode.AIRBOX,
                    use_norm=use_norm,
                    activation=activation,
                )
                for dilation in dilations
            ]
        )

        self.projection = PointwiseLinearConv3d(
            in_channels=hidden_channels,
            out_channels=out_channels,
            bias=False,
        )
        if zero_projection_layer:
            # the output starts at 0
            nn.init.zeros_(self.projection.weight)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        x = self.lifting(x)  # no bias: padded cells stay 0
        for block in self.hidden:
            x = block(x, mask)
        return self.projection(x)
