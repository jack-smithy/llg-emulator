"""The learned correction: a wall energy E_theta[m] = Kd V sum_cells mask * rho_theta(m), added to coarse
exchange, with field h_theta = -dE_theta/dm / (mu0 Ms V).

Outside the magnet is air: zero padding, and in padded grids (data.StoredStates) the padded cells are
zeroed after every layer and left out of the sum. A magnet padded into a larger grid therefore has
exactly the energy it has alone on its own grid. mask is (B, X, Y, Z), or None for no padding.

NextState is the other model: a network that predicts the next state of a field sweep directly,
without the coarse physics.
"""

import json
from pathlib import Path

import torch
from magnumnp.common.constants import mu_0
from torch import Tensor, nn
from torch.nn import functional as F

from nn.arch import ResNet3d, TiedResNet3d
from nn.layers import Activation, BoundaryMode, ResidualLayer3d

H_SCALE = 0.2 / mu_0  # [A/m] the largest applied field of the stored loops (200 mT)


class NextState(nn.Module):
    """The next state of a field sweep from the present one and the next applied field:
    m_next = normalise(m + cnn(m, h_ext_next / H_SCALE)), the field as three constant channels.

    The cnn is a ResNet3d with one residual block per entry of dilations: a block of two 3x3x3
    convolutions with dilation d sees 2 d cells further in every direction, so each cell sees
    2 * sum(dilations) cells. The default is the energy model's size (4 cells); (1, 2, 4, 8, 4, 2, 1)
    sees 44 cells, more than the longest training magnet (40 cells at 100 nm). The zero projection
    makes the untrained model the identity, m_next = m."""

    def __init__(self, hidden_channels: int = 32, dilations: tuple[int, ...] = (1, 1)):
        super().__init__()
        self.cnn = ResNet3d(
            in_channels=6,
            hidden_channels=hidden_channels,
            out_channels=3,
            num_hidden_layers=0,  # ResNet3d's own blocks have no dilation: they are set below
            kernel_size=3,
            activation=F.gelu,
            use_norm=False,
            zero_projection_layer=True,
        )
        self.cnn.hidden = nn.ModuleList(
            ResidualLayer3d(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                kernel_size=3,
                dilation=dilation,
                boundary_mode=BoundaryMode.AIRBOX,
                use_norm=False,
                activation=F.gelu,
            )
            for dilation in dilations
        )

    def forward(
        self, m: Tensor, h_ext_next: Tensor, mask: Tensor | None = None
    ) -> Tensor:
        """m (B, X, Y, Z, 3), h_ext_next (B, 3) [A/m] -> m_next (B, X, Y, Z, 3), 0 in the padding."""
        h = (h_ext_next / H_SCALE)[:, None, None, None, :].expand_as(m)
        if mask is not None:
            h = (
                h * mask[..., None]
            )  # no field in the padding, so that the padded cells stay 0
        x = torch.cat([m, h], dim=-1).permute(0, 4, 1, 2, 3)
        correction = self.cnn(x, None if mask is None else mask[:, None])
        m_next = F.normalize(m + correction.permute(0, 2, 3, 4, 1), dim=-1)
        # the mask stops the gradient in the padding: normalize has the slope 1 / eps = 1e12 at the
        # zero vectors there, which overflows to NaN over the steps of an unrolled training
        return m_next if mask is None else m_next * mask[..., None]


def load_next_state(run_dir: Path, device) -> NextState:
    """The trained NextState of a train.py run, results/RUN/{args.json, model.pt}, in eval mode."""
    args = json.loads((run_dir / "args.json").read_text())
    # runs before 2026-12-03 have no size in their args: the default network
    model = NextState(args.get("hidden_channels", 32), args.get("dilations", (1, 1)))
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    return model.to(device).eval()


class WallEnergy(nn.Module):
    """The energy density is a ResNet3d: a pointwise lift, residual blocks of two 3x3x3 convolutions
    (local stencils like exchange's; with the default 2 blocks each cell's density sees 4 cells in every
    direction) and a pointwise projection, zero at the start so training starts from coarse physics.
    GELU, a smooth activation, because training differentiates the field h = -dE/dm once more (ReLU has
    no second derivative)."""

    def __init__(
        self,
        Kd: float,
        V: float,
        Ms: float,
        hidden_channels: int = 32,
        hidden_layers: int = 2,
        kernel_size: int = 3,
        activation: Activation = F.gelu,
        tied: bool = False,
        hidden_fields: int = 1,
    ):
        """tied: the weight-tied TiedResNet3d with hidden_fields * 48 channels instead of ResNet3d, so
        that the energy has the symmetry of the coarse physics (cube rotations and reflections, m -> -m)."""
        super().__init__()
        if tied:
            self.cnn = TiedResNet3d(
                hidden_fields=hidden_fields,
                out_channels=1,
                num_hidden_layers=hidden_layers,
                kernel_size=kernel_size,
                activation=activation,
                zero_projection_layer=True,
            )
        else:
            self.cnn = ResNet3d(
                in_channels=3,
                hidden_channels=hidden_channels,
                out_channels=1,
                num_hidden_layers=hidden_layers,
                kernel_size=kernel_size,
                activation=activation,  # smooth: training differentiates h = -dE/dm once more
                use_norm=False,  # GroupNorm over all cells would make the energy non-local
                zero_projection_layer=True,
            )
        self.Kd = Kd
        self.V = V
        self.Ms = Ms

    def density(self, m: Tensor, mask: Tensor | None) -> Tensor:
        """Energy density in units of Kd (dimensionless): m (B, X, Y, Z, 3) -> (B, X, Y, Z)."""
        u = self.cnn(m.permute(0, 4, 1, 2, 3), None if mask is None else mask[:, None])
        return u[:, 0]

    def energy(self, m: Tensor, mask: Tensor | None = None) -> Tensor:
        """m (B, X, Y, Z, 3) -> E (B,) [J]."""
        density = self.density(m, mask)
        if mask is not None:
            density = density * mask
        return self.Kd * self.V * density.sum(dim=(1, 2, 3))

    def field(self, m: Tensor, mask: Tensor | None = None) -> Tensor:
        """h_theta = -dE/dm / (mu0 Ms V): m (B, X, Y, Z, 3) -> (B, X, Y, Z, 3) [A/m]."""
        # the field keeps its graph only when gradients are on, i.e. when training
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            if not m.requires_grad:
                m = m.detach().requires_grad_()

            (dE_dm,) = torch.autograd.grad(
                outputs=self.energy(m, mask).sum(),
                inputs=m,
                create_graph=create_graph,
            )

        return -dE_dm / (mu_0 * self.Ms * self.V)

    def forward(self, m: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.field(m=m, mask=mask)


class LegacyWallEnergy(nn.Module):
    """The learned energy before the ResNet3d refactor (commit fff0851): three 3x3x3 convolutions with
    replicate padding and SiLU, a pointwise projection. Runs trained with it (results/<run>/args.json
    with "legacy": true, e.g. the G1 50 nm run g1_base_50nm) load into this class. No padding mask:
    use it only on unpadded grids (rollouts, big domains), not in train.py."""

    def __init__(self, Kd: float, V: float, Ms: float):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv3d(32, 1, kernel_size=1, bias=False),
        )
        self.Kd = Kd
        self.V = V
        self.Ms = Ms

    def field(self, m: Tensor, mask: Tensor | None = None) -> Tensor:
        """h_theta = -dE/dm / (mu0 Ms V): m (B, X, Y, Z, 3) -> (B, X, Y, Z, 3) [A/m]."""
        assert mask is None, "LegacyWallEnergy has no padding mask"
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            if not m.requires_grad:
                m = m.detach().requires_grad_()
            energy = self.Kd * self.V * self.cnn(m.permute(0, 4, 1, 2, 3)).sum()
            (dE_dm,) = torch.autograd.grad(
                outputs=energy, inputs=m, create_graph=create_graph
            )
        return -dE_dm / (mu_0 * self.Ms * self.V)
