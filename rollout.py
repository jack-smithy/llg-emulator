"""Whole hysteresis loops on the coarse grid: each field step relaxed from the model's own previous state,
compared with the stored truth. Errors can accumulate and switching can happen at the wrong field.

    python rollout.py RUN [--split test] [--states]                     a trained run (results/RUN)
    python rollout.py coarse --coarsen 2 [--split test] [--states]      coarse physics alone
    python rollout.py RUN|coarse ... --next-state NEXT                  predicted, then relaxed

With --next-state, the network of the train.py run NEXT (model.NextState) predicts every state from
the previous one, and RUN's energy (or coarse physics) relaxes that prediction instead of the previous
state; the report is then results/NEXT/rollout_<split>_relaxed_<RUN>.json.

All read the loops of <datasets>/<split> (--datasets, default the run's). Writes
results/RUN/rollout_<split>.json (loop error per loop: mean |<m>_model - <m>_truth| along the field
axis, per geometry, the prefix of the loop's file name, and their mean) and, with --states,
results/RUN/rollout_<split>.npz with every coarse state; coarse physics writes to
results/coarse_<cell size>nm/.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from data import coarse_grid, load_loop, loop_files
from datagen import A, Ms
from model import LegacyWallEnergy, WallEnergy, load_next_state
from physics import DEVICE, KD, DemagField, ExchangeField, NoCorrection, relax


def coarse_terms(n: list[int], dx: list[float]) -> tuple[DemagField, ExchangeField]:
    """Demag and exchange on a coarse grid of n cells of size dx [m]."""
    return DemagField(n=n, dx=dx, Ms=Ms, device=DEVICE), ExchangeField(
        dx=dx, A=A, Ms=Ms
    )


def rollout(
    model, demag_field, exchange_field, m0: torch.Tensor, fields: torch.Tensor, next_state=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Relax step by step from m0 (X, Y, Z, 3) through fields (T, 3): states (T, X, Y, Z, 3), converged (T,).
    next_state: a model.NextState whose prediction is relaxed at every step, not the previous state."""
    states, converged = [m0], [True]
    m = m0[None]
    for h in fields[1:]:
        if next_state is not None:
            with torch.no_grad():
                m = next_state(m, h[None])
        m, ok = relax(model, demag_field, exchange_field, m, h[None])
        states.append(m[0])
        converged.append(bool(ok[0]))
    return torch.stack(states), torch.tensor(converged)


def cosine_per_step(states: torch.Tensor, truth: torch.Tensor) -> np.ndarray:
    """Mean over the magnet's cells of cos(m, m_truth) at every step: (T, X, Y, Z, 3) twice -> (T,).
    The magnet is where the truth is a unit vector (coarse cells of air average to 0)."""
    magnet = truth[0].norm(dim=-1) > 0.5
    return (states.float() * truth.float()).sum(-1)[:, magnet].mean(-1).cpu().numpy()


def mean_along(states: torch.Tensor, axis: np.ndarray) -> np.ndarray:
    """<m> along the field axis at every step: states (T, X, Y, Z, 3) -> (T,)."""
    return states.float().mean(dim=(1, 2, 3)).cpu().numpy() @ axis


def evaluate(
    model, datasets: str | Path, factor: int, split: str, keep_states: bool = False, next_state=None
) -> tuple[dict, dict]:
    """Roll out every loop of the split: a report (loop errors, cosines, convergence, the curves) and,
    with keep_states, the states as float16 arrays keyed by loop. Per loop, loop_error is the mean
    |<m>_model - <m>_truth| along the field axis and cosine the mean over steps and cells of
    cos(m_model, m_truth). loop_error_<G> and cosine_<G> are the means over the loops of geometry G
    (the file name's prefix), loop_error and cosine the means over geometries, so that every geometry
    weighs equally, however many loops it has."""
    report: dict = {"loops": {}}
    states, errors, cosines, terms = {}, {}, {}, {}
    for path in loop_files(datasets, split):
        n, dx = coarse_grid(path, factor)
        if tuple(n) not in terms:  # one demag tensor per grid
            terms[tuple(n)] = coarse_terms(n, dx)
        demag_field, exchange_field = terms[tuple(n)]
        loop = load_loop(path, factor)
        predicted, converged = rollout(
            model, demag_field, exchange_field, loop["m"][0], loop["fields"], next_state
        )
        truth_curve = mean_along(loop["m"], loop["axis"])
        model_curve = mean_along(predicted, loop["axis"])
        error = float(np.abs(model_curve - truth_curve).mean())
        cosine = cosine_per_step(predicted, loop["m"])
        geometry = path.stem.split("_")[0]
        errors.setdefault(geometry, []).append(error)
        cosines.setdefault(geometry, []).append(float(cosine.mean()))
        report["loops"][loop["name"]] = {
            "loop_error": error,
            "cosine": float(cosine.mean()),
            "cosine_per_step": cosine.tolist(),
            "converged": float(converged.float().mean()),
            "field_along_axis": (loop["fields"].cpu().numpy() @ loop["axis"]).tolist(),  # [A/m]
            "truth": truth_curve.tolist(),
            "model": model_curve.tolist(),
        }
        if keep_states:
            states[loop["name"]] = predicted.cpu().numpy().astype(np.float16)
    for name, per_geometry in (("loop_error", errors), ("cosine", cosines)):
        for geometry, values in sorted(per_geometry.items()):
            report[f"{name}_{geometry}"] = float(np.mean(values))
        report[name] = float(np.mean([np.mean(values) for values in per_geometry.values()]))
    return report, states


def load_run(run_dir: Path) -> tuple[WallEnergy | LegacyWallEnergy, dict]:
    """A trained run's model (model.pt) and its arguments (args.json); runs marked "legacy" in
    args.json load into the pre-refactor network."""
    args = json.loads((run_dir / "args.json").read_text())
    _, dx = coarse_grid(loop_files(args["datasets"], "train")[0], args["coarsen"])
    if args.get("legacy"):
        model = LegacyWallEnergy(Kd=KD, V=math.prod(dx), Ms=Ms)
    else:
        model = WallEnergy(Kd=KD, V=math.prod(dx), Ms=Ms, tied=args.get("model") == "tied")
    model = model.to(DEVICE)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=DEVICE))
    return model.eval(), args


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "run", help="a run name under results/, or 'coarse' for coarse physics alone"
    )
    parser.add_argument("--datasets", help="default: the run's; for coarse: datasets")
    parser.add_argument(
        "--coarsen", type=int, help="needed for coarse; default: the run's"
    )
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--states", action="store_true", help="also save every rolled-out state"
    )
    parser.add_argument("--next-state", help="a train.py run: relax its network's predictions")
    args = parser.parse_args()

    if args.run == "coarse":
        assert args.coarsen is not None, "coarse physics needs --coarsen"
        model, factor = NoCorrection(), args.coarsen
        datasets = args.datasets or "datasets"
        _, dx = coarse_grid(loop_files(datasets, args.split)[0], factor)
        run_dir = Path("results", f"coarse_{dx[0] * 1e9:.0f}nm")
    else:
        run_dir = Path("results", args.run)
        model, run_args = load_run(run_dir)
        factor = args.coarsen or run_args["coarsen"]
        datasets = args.datasets or run_args["datasets"]
    name, next_state = f"rollout_{args.split}", None
    if args.next_state:
        run_dir, name = Path("results", args.next_state), f"{name}_relaxed_{args.run}"
        next_state = load_next_state(run_dir, DEVICE)
    run_dir.mkdir(parents=True, exist_ok=True)

    report, states = evaluate(model, datasets, factor, args.split, args.states, next_state)
    (run_dir / f"{name}.json").write_text(json.dumps(report))
    if args.states:
        np.savez(
            run_dir / f"{name}.npz", **states,
        )
    print({k: round(v, 4) for k, v in report.items() if k != "loops"})


if __name__ == "__main__":
    main()
