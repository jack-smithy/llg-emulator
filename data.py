"""The stored truth on the coarse grid. One HDF5 file per loop, <datasets>/<split>/<geometry>_loop_NN.h5
(datagen.save_loop): m (T, X, Y, Z, 3), block averages on the stored grid; B (T, 3) [T]; attributes
dx, fine_dx, Ms, A, axis; optionally dm_max (T,), the solver's last |dm/dt| per step. A split mixes
geometries, so loops can have different grids, but every loop has the same stored cell size. On the
coarse grid every cell is block-averaged by a factor and renormalised to |m| = 1."""

from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import torch
from magnumnp.common.constants import mu_0
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset

from physics import DEVICE

MAX_DM = 100  # StoredStates keeps the windows whose stored dm_max (the solver's last step) is at most this


def loop_files(datasets: str | Path, split: str) -> list[Path]:
    return sorted(Path(datasets, split).glob("*.h5"))


def coarse_grid(path: Path, factor: int) -> tuple[list[int], list[float]]:
    """Cells and cell size [m] of a loop's grid after block-averaging the stored data by factor."""
    with h5py.File(path) as f:
        n, dx = list(f["m"].shape[1:4]), float(f.attrs["dx"])  # type: ignore
    assert all(k % factor == 0 for k in n), (
        f"{factor} does not divide the stored grid {n} of {path}"
    )
    return [k // factor for k in n], [dx * factor] * 3


def coarsen(m: Tensor, factor: int) -> Tensor:
    """Block-average m (B, X, Y, Z, 3) over factor^3 cells and renormalise to |m| = 1."""
    m = F.avg_pool3d(m.permute(0, 4, 1, 2, 3), factor).permute(0, 2, 3, 4, 1)
    return F.normalize(m, dim=-1)


def random_field_symmetry(sample: dict[str, Tensor]) -> dict[str, Tensor]:
    """A transform for StoredStates: a random symmetry of the magnet that leaves the window's applied
    field as it is, so that the result is another valid sweep at the same fields.

    Mirroring the grid along an axis reverses that component of m and of the field, and reversing m
    and the field together is a symmetry too. So the axes along which the field has a component are
    mirrored together or not at all, with a reversal that restores the field, and every other axis is
    mirrored on its own. For an in-plane field that is one of four: nothing, the mirror in z, the
    rotation by 180 degrees about z, the inversion. Demag, exchange and Zeeman energy keep their
    value under each, and the truth was relaxed by a minimiser (no precession)."""
    m, mask, h_ext = sample["m"], sample["mask"], sample["h_ext"]  # (T, 3, X, Y, Z), (X, Y, Z), (T, 3)
    along = (h_ext != 0).any(dim=0)  # (3,) the components the field has
    mirrored = torch.rand(3) < 0.5  # x, y, z
    mirrored[along] = torch.rand(()) < 0.5
    reverse = mirrored[along].any()
    signs = torch.where(mirrored != reverse, -1.0, 1.0)  # (3,) per component of m, +1 along the field
    axes = mirrored.nonzero().flatten().tolist()
    return {
        "m": m.flip(dims=[axis + 2 for axis in axes]) * signs[:, None, None, None],
        "mask": mask.flip(dims=axes),  # the padding moves with the magnet
        "h_ext": h_ext,
    }


class StoredStates(Dataset):
    """Every window of steps + 1 consecutive stored states of every loop of a split, on the coarse
    grid, padded with m = 0 at the high-index ends to the largest grid among them, so that batches
    can mix geometries. A sample: {"m": (steps + 1, 3, X, Y, Z), "mask": (X, Y, Z), 1 in the magnet
    and 0 in the padding, "h_ext": (steps + 1, 3) [A/m]}: the relaxed fine states of steps
    t ... t + steps at their applied fields, each relaxed from the one before. Windows with a stored
    dm_max above max_dm in any state are left out. transform is applied to every sample, as in
    torchvision's datasets (random_field_symmetry for training)."""

    def __init__(
        self,
        datasets: str | Path,
        split: str,
        factor: int,
        steps: int = 1,
        max_dm: float = MAX_DM,
        transform: Callable[[dict[str, Tensor]], dict[str, Tensor]] | None = None,
    ):
        self.factor = factor
        self.steps = steps
        self.transform = transform
        self.states = []  # (file, step t): the window of steps t ... t + steps
        shapes, dxs = [], []
        for path in loop_files(datasets, split):
            with h5py.File(path) as f:
                relaxed = np.ones(f["m"].shape[0], bool)  # type: ignore
                if "dm_max" in f:  # skip the states the solver did not relax
                    relaxed = f["dm_max"][:] <= max_dm  # type: ignore
            windows = np.lib.stride_tricks.sliding_window_view(
                relaxed, steps + 1
            )  # (T - steps, steps + 1)
            self.states += [(path, int(t)) for t in np.flatnonzero(windows.all(axis=1))]
            n, dx = coarse_grid(path, factor)
            shapes.append(n)
            dxs.append(dx)
        assert self.states, f"no loops in {Path(datasets, split)}"

        self.shape = np.max(shapes, axis=0).tolist()
        assert all(np.allclose(d, dxs[0], rtol=1e-9) for d in dxs), (
            "the loops have different cell sizes"
        )  # up to float rounding
        self.dx = dxs[0]  # coarse cell size [m] along x, y, z

    def __len__(self):
        return len(self.states)

    def __getitem__(self, index):
        path, t = self.states[index]
        # the states of steps t ... t + steps: (steps + 1, X, Y, Z, 3), (steps + 1, 3)
        m, h_ext, _ = load_fields(
            path=path, t=slice(t, t + self.steps + 1), device=None
        )
        m = coarsen(m, self.factor)
        px, py, pz = [p - k for p, k in zip(self.shape, m.shape[1:4])]
        mask = F.pad(torch.ones(m.shape[1:4]), (0, pz, 0, py, 0, px))
        m = F.pad(m, (0, 0, 0, pz, 0, py, 0, px))
        sample = {"m": torch.permute(m, (0, 4, 1, 2, 3)), "mask": mask, "h_ext": h_ext}
        return sample if self.transform is None else self.transform(sample)


def load_fields(
    path: str | Path, t: int | slice, device
) -> tuple[Tensor, Tensor, np.ndarray]:
    """The stored m and applied field h_ext [A/m] at step(s) t, and the loop's field axis (3,).
    t an int: m (X, Y, Z, 3), h_ext (3,); t a slice: m (T, X, Y, Z, 3), h_ext (T, 3). float32, as
    the model: a float64 field would turn m float64 in the relaxation."""
    with h5py.File(path) as f:
        m = torch.as_tensor(f["m"][t], device=device)  # type: ignore
        h_ext = torch.as_tensor(f["B"][t] / mu_0, dtype=torch.float32, device=device)  # type: ignore
        axis = np.array(f.attrs["axis"])
    return m, h_ext, axis


def load_loop(path: Path, factor: int) -> dict:
    """One whole loop, unpadded: {"name", "m": coarse (T, X, Y, Z, 3), "fields": (T, 3) [A/m],
    "axis": (3,)}. Loops from a random start have fewer steps than loops from saturation."""
    m, h_ext, axis = load_fields(path=path, t=slice(None), device=DEVICE)
    return {"name": path.stem, "m": coarsen(m, factor), "fields": h_ext, "axis": axis}
