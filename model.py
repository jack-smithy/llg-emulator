"""NextState: a network that predicts the next state of a quasi-static field sweep directly from the
present state and the next applied field, without the coarse physics.

The network works on (B, 3, X, Y, Z), torch's layout; the stored loops and the physics are (X, Y, Z, 3).
Outside the magnet is air: zero padding, and in padded grids (data.StoredStates) the padded cells are
zeroed after every layer, so a magnet padded into a larger grid gets exactly the prediction it gets
alone on its own grid. mask is (B, X, Y, Z), or None for no padding.
"""

import json
from pathlib import Path

import torch
from magnumnp.common.constants import mu_0
from torch import Tensor, nn
from torch.nn import functional as F

from nn.arch import ResNet3d

H_SCALE = 0.2 / mu_0  # [A/m] the largest applied field of the stored loops (200 mT)


class NextState(nn.Module):
    """The next state of a field sweep from the present one and the next applied field:
    m_next = normalise(m + cnn(m, h_ext_next / H_SCALE)), the field as three constant channels.

    The cnn is a ResNet3d with one residual block per entry of dilations: a block of two 3x3x3
    convolutions with dilation d sees 2 d cells further in every direction, so each cell sees
    2 * sum(dilations) cells. The default sees 4 cells; (1, 2, 4, 8, 4, 2, 1) sees 44 cells, more than
    the longest training magnet (40 cells at 100 nm). The zero projection makes the untrained model the
    identity, m_next = m."""

    def __init__(self, hidden_channels: int = 32, dilations: tuple[int, ...] = (1, 1)):
        super().__init__()
        self.cnn = ResNet3d(
            in_channels=6,
            hidden_channels=hidden_channels,
            out_channels=3,
            dilations=dilations,
            kernel_size=3,
            activation=F.gelu,
            use_norm=False,
            zero_projection_layer=True,
        )

    def forward(
        self, m: Tensor, h_ext_next: Tensor, mask: Tensor | None = None
    ) -> Tensor:
        """m (B, 3, X, Y, Z), h_ext_next (B, 3) [A/m] -> m_next (B, 3, X, Y, Z), 0 in the padding."""
        h = (h_ext_next / H_SCALE)[:, :, None, None, None].expand_as(m)
        if mask is not None:
            mask = mask[:, None]  # (B, 1, X, Y, Z)
            h = h * mask  # no field in the padding, so that the padded cells stay 0
        correction = self.cnn(torch.cat([m, h], dim=1), mask)
        m_next = F.normalize(m + correction, dim=1)
        # the mask stops the gradient in the padding: normalize has the slope 1 / eps = 1e12 at the
        # zero vectors there, which overflows to NaN over the steps of an unrolled training
        return m_next if mask is None else m_next * mask


def load_next_state(run_dir: Path, device) -> NextState:
    """The trained NextState of a train.py run, results/RUN/{args.json, model.pt}, in eval mode."""
    args = json.loads((run_dir / "args.json").read_text())
    # runs before 2026-12-03 have no size in their args: the default network
    model = NextState(args.get("hidden_channels", 32), args.get("dilations", (1, 1)))
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    return model.to(device).eval()
