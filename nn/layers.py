from collections.abc import Callable
from typing import Literal

import torch.nn as nn
from torch import Tensor
from enum import Enum

type Activation = Callable[[Tensor], Tensor]  # must have a second derivative

type PaddingMode = Literal["zeros", "reflect", "replicate", "circular"]


class BoundaryMode(Enum):
    AIRBOX = "airbox"  # vacuum outside: zero ghost cells, as DIRICHLET (m = 0 outside the magnet)
    NEUMANN = "neumann"  # zero normal derivative on a cell-centred grid: ghost cells copy the edge
    DIRICHLET = "dirichlet"  # homogeneous: zero ghost cells
    PERIODIC = "periodic"


PADDING_MODES: dict[BoundaryMode, PaddingMode] = {
    BoundaryMode.AIRBOX: "zeros",
    BoundaryMode.NEUMANN: "replicate",
    BoundaryMode.DIRICHLET: "zeros",
    BoundaryMode.PERIODIC: "circular",
}


def _padding(
    boundary_mode: BoundaryMode, kernel_size: int, dilation: int | tuple[int, int, int]
) -> tuple[PaddingMode, int | tuple[int, int, int]]:
    """Padding mode and width that keep the grid size (at stride 1): dilation * (kernel_size // 2)."""
    assert kernel_size % 2 == 1, (
        "odd kernel sizes only: even ones need asymmetric padding"
    )
    if isinstance(dilation, int):
        padding = dilation * (kernel_size // 2)
    else:
        half = kernel_size // 2
        padding = (dilation[0] * half, dilation[1] * half, dilation[2] * half)
    return PADDING_MODES[boundary_mode], padding


class PhysicsConv3d(nn.Conv3d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int | tuple[int, int, int] = 1,
        dilation: int | tuple[int, int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        zero_bias_init: bool = False,
        boundary_mode: BoundaryMode = BoundaryMode.NEUMANN,
        device=None,
        dtype=None,
    ) -> None:
        """
        Thin wrapper around torch's Conv3d which handles BCs in the padding
        """
        padding_mode, padding = _padding(boundary_mode, kernel_size, dilation)

        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
            device,
            dtype,
        )

        if bias and zero_bias_init:
            assert self.bias is not None
            nn.init.zeros_(self.bias)


class PhysicsConvTranspose3d(nn.ConvTranspose3d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int | tuple[int, int, int] = 1,
        dilation: int | tuple[int, int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        zero_bias_init: bool = False,
        boundary_mode: BoundaryMode = BoundaryMode.AIRBOX,
        device=None,
        dtype=None,
    ) -> None:
        """
        Thin wrapper around torch's ConvTranspose3d: the padding of the matching PhysicsConv3d, and
        an output grid of stride times the input grid
        """
        padding_mode, padding = _padding(boundary_mode, kernel_size, dilation)
        assert padding_mode == "zeros", (
            "torch's ConvTranspose3d pads with zeros only: AIRBOX or DIRICHLET"
        )
        # with this padding the output grid is (n - 1) * stride + 1 + output_padding
        if isinstance(stride, int):
            output_padding = stride - 1
        else:
            output_padding = (stride[0] - 1, stride[1] - 1, stride[2] - 1)

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )

        if bias and zero_bias_init:
            assert self.bias is not None
            nn.init.zeros_(self.bias)


class PointwiseLinearConv3d(nn.Conv3d):
    def __init__(
        self, in_channels: int, out_channels: int, bias: bool, stride: int = 1
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=stride,
            dilation=1,
            padding=0,
            bias=bias,
        )


class ResidualLayer3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        zero_bias_init: bool = False,
        boundary_mode: BoundaryMode = BoundaryMode.NEUMANN,
        use_norm=False,
        activation: Activation = nn.functional.gelu,
    ):
        super().__init__()
        self.conv1 = PhysicsConv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            zero_bias_init=zero_bias_init,
            boundary_mode=boundary_mode,
        )
        self.conv2 = (
            PhysicsConv3d(  # stride 1: conv1 alone downsamples, as the bypass does
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=1,
                dilation=dilation,
                groups=groups,
                bias=bias,
                zero_bias_init=zero_bias_init,
                boundary_mode=boundary_mode,
            )
        )

        if use_norm:
            self.norm1 = nn.GroupNorm(num_groups=1, num_channels=out_channels)
            self.norm2 = nn.GroupNorm(num_groups=1, num_channels=out_channels)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()

        if in_channels == out_channels and stride == 1:
            self.bypass_conv = nn.Identity()
        else:  # match the channels and the downsampling of the main path
            self.bypass_conv = PointwiseLinearConv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                bias=False,
                stride=stride,
            )

        self.activation = activation

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """mask (B, 1, X, Y, Z), 1 inside the domain and 0 in padding (stride 1 only): the padded
        cells are zeroed after every activation, so a padded domain gives the same result as the
        domain alone with zero (AIRBOX) padding."""
        skip = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        if mask is not None:
            x = x * mask
        x = self.conv2(x)
        x = self.norm2(x)
        skip = self.bypass_conv(skip)
        x = self.activation(x + skip)
        return x if mask is None else x * mask


class ResidualLayerTranspose3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        zero_bias_init: bool = False,
        boundary_mode: BoundaryMode = BoundaryMode.AIRBOX,
        use_norm=False,
        activation: Activation = nn.functional.gelu,
    ):
        """ResidualLayer3d with transposed convolutions: stride multiplies the grid."""
        super().__init__()
        self.conv1 = PhysicsConvTranspose3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            zero_bias_init=zero_bias_init,
            boundary_mode=boundary_mode,
        )
        # stride 1: conv1 alone upsamples, as the bypass does
        self.conv2 = PhysicsConvTranspose3d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=1,
            dilation=dilation,
            groups=groups,
            bias=bias,
            zero_bias_init=zero_bias_init,
            boundary_mode=boundary_mode,
        )

        if use_norm:
            self.norm1 = nn.GroupNorm(num_groups=1, num_channels=out_channels)
            self.norm2 = nn.GroupNorm(num_groups=1, num_channels=out_channels)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()

        if in_channels == out_channels and stride == 1:
            self.bypass_conv = nn.Identity()
        else:  # match the channels and the upsampling of the main path
            self.bypass_conv = nn.Sequential(
                nn.Upsample(scale_factor=stride, mode="nearest"),
                PointwiseLinearConv3d(
                    in_channels=in_channels, out_channels=out_channels, bias=False
                ),
            )

        self.activation = activation

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """mask (B, 1, X, Y, Z) on the output grid, 1 inside the domain and 0 in padding: the padded
        cells are zeroed after every activation."""
        skip = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        if mask is not None:
            x = x * mask
        x = self.conv2(x)
        x = self.norm2(x)
        skip = self.bypass_conv(skip)
        x = self.activation(x + skip)
        return x if mask is None else x * mask
