from collections.abc import Sequence

import torch
from neuralop.models import LocalNO
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import (
    Activation,
    BoundaryMode,
    PointwiseLinearConv3d,
    ResidualLayer3d,
    ResidualLayerTranspose3d,
)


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


class UNet3d(nn.Module):
    """ResNet3d's residual blocks on several grids. hidden_channels gives the channels of every level,
    finest first; each further level halves the grid. On the way down every level has a block on its
    grid and a strided block to the next level; the coarsest level has one block; on the way up a
    transposed block doubles the grid, its output is joined with that level's output on the way down,
    and a block follows. Pointwise lift and projection, as ResNet3d.

    A grid that is not a multiple of the total stride, 2 ** (len(hidden_channels) - 1), is padded
    with air at the high-index ends up to the next multiple, and the result is cropped. The mask of a
    coarser level is the finer mask at the cells its strided convolutions are centred on. A padded
    magnet therefore gets the same result as alone if it starts at a multiple of the total stride
    (data.StoredStates pads at the high-index ends: it starts at 0)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: Sequence[int],
        out_channels: int,
        kernel_size: int,
        activation: Activation,
        use_norm: bool,
        zero_projection_layer: bool,
    ) -> None:
        super().__init__()
        self.lifting = PointwiseLinearConv3d(
            in_channels=in_channels,
            out_channels=hidden_channels[0],
            bias=False,
        )

        block = dict(
            kernel_size=kernel_size,
            boundary_mode=BoundaryMode.AIRBOX,
            use_norm=use_norm,
            activation=activation,
        )
        # the channels of every pair of neighbouring levels, finest first
        steps = list(zip(hidden_channels[:-1], hidden_channels[1:]))
        self.encoder = nn.ModuleList(
            [
                ResidualLayer3d(in_channels=fine, out_channels=fine, **block)
                for fine, _ in steps
            ]
        )
        self.down = nn.ModuleList(
            [
                ResidualLayer3d(in_channels=fine, out_channels=coarse, stride=2, **block)
                for fine, coarse in steps
            ]
        )
        self.bottleneck = ResidualLayer3d(
            in_channels=hidden_channels[-1], out_channels=hidden_channels[-1], **block
        )
        self.up = nn.ModuleList(
            [
                ResidualLayerTranspose3d(
                    in_channels=coarse, out_channels=fine, stride=2, **block
                )
                for fine, coarse in steps
            ]
        )
        self.decoder = nn.ModuleList(  # its input: the upsampled features and the level's skip
            [
                ResidualLayer3d(in_channels=2 * fine, out_channels=fine, **block)
                for fine, _ in steps
            ]
        )

        self.projection = PointwiseLinearConv3d(
            in_channels=hidden_channels[0],
            out_channels=out_channels,
            bias=False,
        )
        if zero_projection_layer:
            # the output starts at 0
            nn.init.zeros_(self.projection.weight)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """x (B, in_channels, X, Y, Z) -> (B, out_channels, X, Y, Z); mask (B, 1, X, Y, Z)."""
        stride = 2 ** len(self.down)
        grid = x.shape[2:]
        air = [-n % stride for n in grid]  # cells up to the next multiple of the total stride
        if any(air):
            if mask is None:
                mask = x.new_ones(x.shape[0], 1, *grid)
            padding = (0, air[2], 0, air[1], 0, air[0])
            x, mask = F.pad(x, padding), F.pad(mask, padding)
        masks = [mask]  # of every level, finest first
        for _ in self.down:
            masks.append(None if mask is None else masks[-1][..., ::2, ::2, ::2])

        x = self.lifting(x)  # no bias: padded cells stay 0
        skips = []
        for level, (block, down) in enumerate(zip(self.encoder, self.down)):
            x = block(x, masks[level])
            skips.append(x)
            x = down(x, masks[level + 1])
        x = self.bottleneck(x, masks[-1])
        for level in reversed(range(len(self.up))):
            x = self.up[level](x, masks[level])
            x = self.decoder[level](torch.cat([x, skips[level]], dim=1), masks[level])
        return self.projection(x)[..., : grid[0], : grid[1], : grid[2]]


class LocalNO3d(nn.Module):
    """neuralop's LocalNO on a 3D grid, with ResNet3d's call. Its Fourier layers see the whole grid
    (n_modes modes kept along x, y, z); next to them it has finite-difference convolutions, here with
    zero padding (the library's local integral layers exist in 2D only). The Fourier layers are
    periodic, so the grid is padded with air, a quarter of its size on every side.

    The mask only zeroes the output: the Fourier layers mix all cells, so a padded
    magnet does not get the result it gets alone."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        n_modes: Sequence[int],
        zero_projection_layer: bool,
    ) -> None:
        super().__init__()
        self.net = LocalNO(
            n_modes=tuple(n_modes),
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
            # used only to scale the differences, by default_in_shape[0] / Z: about 1 for Z = 2 n_modes[2]
            default_in_shape=(2 * n_modes[2],) * 3,
            disco_layers=False,
            conv_padding_mode="zeros",
            domain_padding=0.25,
        )
        if zero_projection_layer:
            # the output starts at 0
            nn.init.zeros_(self.net.projection.fcs[-1].weight)
            nn.init.zeros_(self.net.projection.fcs[-1].bias)

    def state_dict(self, *args, **kwargs) -> dict:
        """Tensors only: neuralop adds its constructor arguments as "_metadata", which torch.load refuses."""
        state = super().state_dict(*args, **kwargs)
        state.pop("_metadata", None)
        return state

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        with torch.autocast(x.device.type, enabled=False):  # torch's FFT has no bfloat16
            x = self.net(x.float())
        return x if mask is None else x * mask
