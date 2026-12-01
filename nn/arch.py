from .layers import (
    CUBE_ORDER,
    Activation,
    BoundaryMode,
    PointwiseLinearConv3d,
    TiedLiftingConv3d,
    residual_constructor_3d,
    tied_residual_constructor_3d,
)


from torch import Tensor, nn


class ResNet3d(nn.Module):
    """Pointwise lift, residual blocks of two 3x3x3 convolutions with zero (AIRBOX) padding, pointwise
    projection; the mask zeroes padded cells inside every block."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_hidden_layers: int,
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

        residuals = residual_constructor_3d(
            kernel_size=kernel_size,
            use_norm=use_norm,
            activation=activation,
            boundary_mode=BoundaryMode.AIRBOX,
        )
        self.hidden = nn.ModuleList(
            [
                residuals(hidden_channels, hidden_channels)
                for _ in range(num_hidden_layers)
            ]
        )

        self.projection = PointwiseLinearConv3d(
            in_channels=hidden_channels,
            out_channels=out_channels,
            bias=False,
        )
        if zero_projection_layer:
            # the energy starts at 0: training starts from coarse physics
            nn.init.zeros_(self.projection.weight)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        x = self.lifting(x)  # no bias: padded cells stay 0
        for block in self.hidden:
            x = block(x, mask)
        return self.projection(x)


class TiedResNet3d(nn.Module):
    """ResNet3d for a vector field (B, 3, X, Y, Z) on a cubic grid, with the symmetry built in: the
    output is unchanged when grid, vector components and mask are turned together by any of the 48
    rotations and reflections of the cube, and when the vector field changes sign.

    The same layout as ResNet3d, with tied layers (layers.py) of hidden_fields * 48 channels: a k x k x k
    lift whose even activation removes the sign (after a stencil, so that the relative sign of
    neighbouring cells survives; a pointwise lift would lose it), residual blocks of two convolutions
    with zero (AIRBOX) padding, a sum over the 48 orientations and a pointwise projection."""

    def __init__(
        self,
        hidden_fields: int,
        out_channels: int,
        num_hidden_layers: int,
        kernel_size: int,
        activation: Activation,
        zero_projection_layer: bool,
    ) -> None:
        super().__init__()
        self.lifting = TiedLiftingConv3d(
            out_fields=hidden_fields,
            kernel_size=kernel_size,
            boundary_mode=BoundaryMode.AIRBOX,
        )

        residuals = tied_residual_constructor_3d(
            kernel_size=kernel_size,
            activation=activation,
            boundary_mode=BoundaryMode.AIRBOX,
        )
        self.hidden = nn.ModuleList(
            [
                residuals(hidden_fields, hidden_fields)
                for _ in range(num_hidden_layers)
            ]
        )

        self.projection = PointwiseLinearConv3d(
            in_channels=hidden_fields,
            out_channels=out_channels,
            bias=False,
        )
        if zero_projection_layer:
            # the energy starts at 0: training starts from coarse physics
            nn.init.zeros_(self.projection.weight)

        self.activation = activation

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        x = self.lifting(x)  # no bias: odd in x, and padded cells stay 0
        x = self.activation(x) + self.activation(-x)  # even in x
        if mask is not None:
            x = x * mask
        for block in self.hidden:
            x = block(x, mask)
        x = x.unflatten(1, (-1, CUBE_ORDER)).sum(dim=2)  # over the 48 orientations
        return self.projection(x)
