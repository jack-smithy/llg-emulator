"""How fast do truth states drift away under relaxation? Relax every state of one loop from the truth at its own
field (no grad, batched) and print the mean over magnet cells of 1 - cos(m, truth) after k BB steps.

    python scripts/hold_drift.py LOOP_FILE RUN [RUN ...]
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from data import coarse_grid, load_loop
from physics import DM_TOL, MAX_RELAX_STEPS, TAU_MAX, TAU_MIN, TAU_START, effective_field, midpoint
from rollout import coarse_terms, load_run

CHECKPOINTS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, MAX_RELAX_STEPS]

loop_file, runs = Path(sys.argv[1]), sys.argv[2:]
loop = load_loop(loop_file, factor=2)
truth, fields = loop["m"], loop["fields"]
magnet = truth[0].norm(dim=-1) > 0.5
demag_field, exchange_field = coarse_terms(*coarse_grid(loop_file, 2))
dims = (1, 2, 3, 4)

for run in runs:
    model = load_run(Path("results", run))[0]
    with torch.no_grad():  # relax() without the convergence stop, to see the drift at every checkpoint
        m = truth.clone()
        tau = torch.full((m.shape[0], 1, 1, 1), TAU_START, device=m.device)
        h = effective_field(model, demag_field, exchange_field, m, fields)
        torque = torch.linalg.cross(m, torch.linalg.cross(m, h))
        drift = {}
        for i in range(1, MAX_RELAX_STEPS + 1):
            converged = torque.abs().amax(dims) < DM_TOL
            m_new = torch.where(converged[:, None, None, None, None], m, midpoint(m, h, tau))
            h = effective_field(model, demag_field, exchange_field, m_new, fields)
            torque_new = torch.linalg.cross(m_new, torch.linalg.cross(m_new, h))
            s, y = m_new - m, torque_new - torque
            tau = (s * s).sum(dims) / (s * y).sum(dims) if i % 2 == 1 else (s * y).sum(dims) / (y * y).sum(dims)
            tau = torch.where(torch.isfinite(tau), tau, TAU_START).abs().clamp(TAU_MIN, TAU_MAX)[:, None, None, None]
            m, torque = m_new, torque_new
            if i in CHECKPOINTS:
                drift[i] = (1 - (m * truth).sum(-1)[:, magnet].mean(1)).cpu().numpy()
    final = drift[MAX_RELAX_STEPS]
    bad = np.flatnonzero(final > 0.1)
    print(f"== {run}: {len(bad)} states end > 0.1 from the truth: {bad.tolist()}")
    print("k     " + "  ".join(f"{k:>6d}" for k in CHECKPOINTS))
    for name, rows in (("bad median", bad), ("bad max", bad), ("good median", np.flatnonzero(final <= 0.1))):
        stat = np.max if "max" in name else np.median
        print(f"{name:12s}" + "  ".join(f"{stat(drift[k][rows]):6.3f}" for k in CHECKPOINTS))
