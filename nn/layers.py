import itertools
import math
from collections.abc import Callable
from typing import Literal

import torch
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
        boundary_mode: BoundaryMode = BoundaryMode.NEUMANN,
        device=None,
        dtype=None,
    ) -> None:
        """
        Thin wrapper around torch's Conv3d which handles BCs in the padding
        """
        padding_mode, padding = _padding(boundary_mode, kernel_size, dilation)

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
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
        boundary_mode: BoundaryMode = BoundaryMode.NEUMANN,
        use_norm=False,
        activation: Activation = nn.functional.gelu,
    ):
        super().__init__()
        # stride 1: conv1 alone upsamples, as the bypass does
        self.conv1 = PhysicsConvTranspose3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=1,
            dilation=dilation,
            groups=groups,
            bias=bias,
            zero_bias_init=zero_bias_init,
            boundary_mode=boundary_mode,
        )

        self.conv2 = PhysicsConvTranspose3d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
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


def residual_constructor_3d(
    kernel_size: int,
    dilation: int = 1,
    groups: int = 1,
    bias: bool = True,
    zero_bias_init: bool = False,
    boundary_mode: BoundaryMode = BoundaryMode.NEUMANN,
    use_norm: bool = False,
    activation: Activation = nn.functional.gelu,
) -> Callable[[int, int, int], ResidualLayer3d]:
    return lambda i, o, s: ResidualLayer3d(
        in_channels=i,
        out_channels=o,
        kernel_size=kernel_size,
        stride=s,
        dilation=dilation,
        groups=groups,
        bias=bias,
        zero_bias_init=zero_bias_init,
        boundary_mode=boundary_mode,
        use_norm=use_norm,
        activation=activation,
    )


# Weight tying under the symmetries of the cube.
#
# The 48 rotations and reflections of the cube are the signed permutation matrices R. On a cubic grid
# they act on a scalar field as (g.f)(x) = f(R^-1 x), on a vector field as (g.v)(x) = R v(R^-1 x), and
# on tied features, which have 48 channels per field, one per R, as (g.f)_h(x) = f_{g^-1 h}(R^-1 x):
# they permute the channels. A tied kernel is one kernel in its 48 orientations, so a tied layer is an
# ordinary convolution that commutes with all 48 operations, and a pointwise activation keeps that.


def _cube_group() -> Tensor:
    """The 48 signed permutation matrices: (48, 3, 3)."""
    matrices = []
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product([1.0, -1.0], repeat=3):
            R = torch.zeros(3, 3)
            R[[0, 1, 2], list(axes)] = torch.tensor(signs)
            matrices.append(R)
    return torch.stack(matrices)


CUBE_GROUP = _cube_group()
CUBE_ORDER = len(CUBE_GROUP)  # 48
# _INVERSE_TIMES[g, h] is the index of g^-1 h (R^-1 = R^T)
_INVERSE_TIMES = torch.tensor(
    [
        [int((CUBE_GROUP == g.T @ h).all(dim=(1, 2)).nonzero()) for h in CUBE_GROUP]
        for g in CUBE_GROUP
    ]
)


def turn(field: Tensor, R: Tensor) -> Tensor:
    """(g.f)(x) = f(R^-1 x) on the last three axes, about the grid centre."""
    source = (
        R.abs().argmax(dim=1).tolist()
    )  # x'_a = +-x_source[a]: new axis a is old axis source[a]
    first = field.ndim - 3
    field = field.permute(*range(first), *[first + s for s in source])
    return field.flip([first + a for a in range(3) if R[a, source[a]] < 0])


class _OrientedConv3d(PhysicsConv3d):
    """A PhysicsConv3d that convolves with its weight in the 48 orientations of the cube
    (oriented_weight, defined by the subclass), so it has 48 times out_channels output channels.
    In eval mode the oriented weight is built once and kept, as a relaxation evaluates it thousands
    of times: call eval() again after loading weights. In train mode it is built at every call,
    unless keep_weight() was called: see there."""

    kept: Tensor | None = None

    def reset_parameters(self) -> None:
        # the initialisation the tied networks were trained with: normal weights, zero bias
        fan_in = self.in_channels * math.prod(self.kernel_size)
        nn.init.normal_(self.weight, std=1 / math.sqrt(fan_in))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def oriented_weight(self) -> Tensor:
        raise NotImplementedError

    def train(self, mode: bool = True):
        self.kept = None  # the weight may change
        return super().train(mode)

    def keep_weight(self) -> None:
        """Build the oriented weight now and use it until the next keep_weight() or train()/eval(),
        with its graph when gradients are on: for training through a relaxation, which evaluates the
        network thousands of times per optimizer step (call it again after every step)."""
        self.kept = self.oriented_weight()

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            weight = self.oriented_weight() if self.kept is None else self.kept
        else:
            if (
                self.kept is None
                or self.kept.dtype != self.weight.dtype
                or self.kept.device != self.weight.device
            ):
                self.kept = self.oriented_weight().detach()
            weight = self.kept
        # one bias per field, shared by its 48 channels
        bias = None if self.bias is None else self.bias.repeat_interleave(CUBE_ORDER)
        return self._conv_forward(x, weight, bias)


class TiedLiftingConv3d(_OrientedConv3d):
    """Vector field (B, 3, X, Y, Z) -> tied features (B, out_fields * 48, X, Y, Z). No bias, so the
    output is odd in the vector field."""

    def __init__(
        self,
        out_fields: int,
        kernel_size: int,
        boundary_mode: BoundaryMode = BoundaryMode.NEUMANN,
    ) -> None:
        super().__init__(
            in_channels=3,
            out_channels=out_fields,
            kernel_size=kernel_size,
            bias=False,
            boundary_mode=boundary_mode,
        )

    def oriented_weight(self) -> Tensor:
        # (g.w)[a, d] = sum_b R[a, b] w[b, R^-1 d]: turn the stencil, then the components
        oriented = [
            torch.einsum("ab,fbxyz->faxyz", R, turn(self.weight, R))
            for R in CUBE_GROUP.to(self.weight)
        ]
        return torch.stack(oriented, dim=1).flatten(
            0, 1
        )  # (out_fields * 48, 3, k, k, k)


class TiedConv3d(_OrientedConv3d):
    """Tied features (B, in_fields * 48, X, Y, Z) -> (B, out_fields * 48, X, Y, Z). The weight is the
    kernel of the first orientation: (out_fields, in_fields * 48, k, k, k)."""

    def __init__(
        self,
        in_fields: int,
        out_fields: int,
        kernel_size: int,
        bias: bool = True,
        boundary_mode: BoundaryMode = BoundaryMode.NEUMANN,
    ) -> None:
        super().__init__(
            in_channels=in_fields * CUBE_ORDER,
            out_channels=out_fields,
            kernel_size=kernel_size,
            bias=bias,
            boundary_mode=boundary_mode,
        )

    def oriented_weight(self) -> Tensor:
        # (g.w)[h, d] = w[g^-1 h, R^-1 d]: permute the orientation channels, then turn the stencil
        weight = self.weight.unflatten(1, (-1, CUBE_ORDER))  # (out, in, 48, k, k, k)
        oriented = [
            turn(weight[:, :, _INVERSE_TIMES[g]], R) for g, R in enumerate(CUBE_GROUP)
        ]
        return (
            torch.stack(oriented, dim=1).flatten(2, 3).flatten(0, 1)
        )  # (out * 48, in * 48, k, k, k)


class TiedResidualLayer3d(nn.Module):
    """ResidualLayer3d for tied features: two TiedConv3d's, no normalisation."""

    def __init__(
        self,
        in_fields: int,
        out_fields: int,
        kernel_size: int,
        bias: bool = True,
        boundary_mode: BoundaryMode = BoundaryMode.NEUMANN,
        activation: Activation = nn.functional.gelu,
    ):
        super().__init__()
        self.conv1 = TiedConv3d(
            in_fields=in_fields,
            out_fields=out_fields,
            kernel_size=kernel_size,
            bias=bias,
            boundary_mode=boundary_mode,
        )
        self.conv2 = TiedConv3d(
            in_fields=out_fields,
            out_fields=out_fields,
            kernel_size=kernel_size,
            bias=bias,
            boundary_mode=boundary_mode,
        )

        if in_fields == out_fields:
            self.bypass_conv = nn.Identity()
        else:  # match the fields of the main path
            self.bypass_conv = TiedConv3d(
                in_fields=in_fields,
                out_fields=out_fields,
                kernel_size=1,
                bias=False,
                boundary_mode=boundary_mode,
            )

        self.activation = activation

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """mask (B, 1, X, Y, Z), as in ResidualLayer3d."""
        skip = x
        x = self.conv1(x)
        x = self.activation(x)
        if mask is not None:
            x = x * mask
        x = self.conv2(x)
        skip = self.bypass_conv(skip)
        x = self.activation(x + skip)
        return x if mask is None else x * mask


def tied_residual_constructor_3d(
    kernel_size: int,
    bias: bool = True,
    boundary_mode: BoundaryMode = BoundaryMode.NEUMANN,
    activation: Activation = nn.functional.gelu,
) -> Callable[[int, int], TiedResidualLayer3d]:
    return lambda i, o: TiedResidualLayer3d(
        in_fields=i,
        out_fields=o,
        kernel_size=kernel_size,
        bias=bias,
        boundary_mode=boundary_mode,
        activation=activation,
    )
