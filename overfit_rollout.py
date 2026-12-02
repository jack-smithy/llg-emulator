"""Overfit one loop as overfit.py does, but train also from the model's own rolled-out states (DAgger).

With teacher forcing alone (overfit.py), every relaxation starts from a truth state. A free rollout
soon starts from its own, slightly wrong states, which training never showed it, and from there it can
land in another minimum and stay on a wrong branch: on G1_loop_12 one teacher-forced step reached
cos ~ 0.99 while the rollout stayed at 0.72-0.81 (2026-12-02). Here every epoch first rolls the loop
out with the current model (no gradient), and trains on both

    truth[t - 1]  relaxed at B[t]  ->  truth[t]       (teacher forcing, as overfit.py)
    m_model[t - 1] relaxed at B[t] ->  truth[t]       (the model's own state: return to the truth)

so that the learned energy also leads the states the rollout actually visits back to the truth.
Epochs cost twice overfit.py's plus one rollout.

    python overfit_rollout.py RUN INIT     (sbatch -J RUN scripts/overfit.slrm RUN INIT overfit_rollout.py)

INIT: a train.py run on a one-loop datasets folder, or an overfit run (e.g. a teacher-forced one).
Writes results/RUN as overfit.py does.
"""

import argparse

import torch

from overfit import fit
from rollout import rollout


def teacher_forced_and_own(model, terms, truth, fields, transitions) -> tuple[torch.Tensor, torch.Tensor]:
    """The training pairs of one epoch: every transition t twice, from truth[t - 1] and from the
    current model's rolled-out state at t - 1."""
    model.eval()
    with torch.no_grad():
        predicted, _ = rollout(model, *terms, truth[0], fields)
    starts = torch.cat([truth[transitions - 1], predicted[transitions - 1]])
    return starts, torch.cat([transitions, transitions])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run name: writes results/RUN")
    parser.add_argument("init", help="the run to start from (its train split: one loop)")
    args = parser.parse_args()
    fit(args.run, args.init, teacher_forced_and_own)


if __name__ == "__main__":
    main()
