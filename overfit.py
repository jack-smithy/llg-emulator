"""Overfit the switching of one loop: train the learned energy so that the coarse relaxation reproduces the
loop's states, judged by the cosine similarity of rolled-out and true states.

train.py makes every stored state a stable equilibrium (torque + stability). That is not enough for a
rollout: a truth state can be a weak minimum that the relaxation still leaves, and from the previous
state the relaxation can land in another minimum (results of the one-loop overfit test, 2026-12-02).
Here the relaxation itself is trained, with teacher forcing: from each truth state m[t-1], relaxed at
the next field B[t] by the coarse model,

    L = mean over transitions and the magnet's cells of 1 - cos(relax(m[t-1], B[t]), m[t]),

backpropagated through the whole relaxation path (physics.relax_differentiable), so that the gradient
also sees the early steps that decide which minimum the path ends in. Transitions from or to a state
the solver did not relax (stored dm_max > data.MAX_DM) are left out of the loss.

The run starts from INIT, a train.py run on a datasets folder whose train split holds exactly one loop
(or another overfit run), and fine-tunes it on that loop. Every ROLLOUT_EVERY epochs the loop is rolled
out freely from its first state (rollout.rollout); model.pt keeps the weights with the best rollout
cosine, the metric that counts. fit() is shared with overfit_rollout.py, which also trains from the
model's own rolled-out states.

    python overfit.py RUN INIT          (scripts/overfit.slrm: a chain of <= 3 h jobs)

Writes results/RUN/{args.json (INIT's, plus "init"), log.json, model.pt}; rollout.py RUN --split train
then works as for any run. After every epoch, state.pt holds what a restart needs: an interrupted run
started again with the same arguments goes on from its last epoch, and one that has done EPOCHS epochs
exits at once.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from data import MAX_DM, coarse_grid, load_loop, loop_files
from physics import DEVICE, relax_differentiable
from rollout import coarse_terms, cosine_per_step, load_run, rollout

EPOCHS = 100
BATCH_SIZE = 16  # transitions per step; memory grows with batch size x relaxation steps
LR = 1e-4  # fine-tuning from INIT: an order below train.py's 1e-3
MAX_GRAD_NORM = 1.0  # a path near a bifurcation can give huge gradients
ROLLOUT_EVERY = 5


def transition_loss(model, demag_field, exchange_field, previous, fields, targets) -> tuple[torch.Tensor, torch.Tensor]:
    """Relax previous at fields: the mean over samples and the magnet's cells of 1 - cos(relaxed, target),
    and the fraction of relaxations that converged."""
    relaxed, converged = relax_differentiable(model, demag_field, exchange_field, previous, fields)
    magnet = targets[0].norm(dim=-1) > 0.5
    return (1 - (relaxed * targets).sum(-1))[:, magnet].mean(), converged.float().mean()


def keep_oriented_weights(model) -> None:
    """Tied networks: build their 48 oriented weights once for this optimizer step instead of at every
    field evaluation of the relaxation (nn.layers _OrientedConv3d.keep_weight); nothing for plain ones."""
    for module in model.modules():
        if hasattr(module, "keep_weight"):
            module.keep_weight()


def teacher_forced(model, terms, truth, fields, transitions) -> tuple[torch.Tensor, torch.Tensor]:
    """The training pairs of one epoch: start states (N, X, Y, Z, 3) and the steps t they are relaxed to
    (N,). Teacher forcing: every transition starts from the truth, truth[t - 1]."""
    return truth[transitions - 1], transitions


def fit(run: str, init: str, training_pairs) -> None:
    """Fine-tune the run INIT on its one training loop into results/RUN: every epoch, the pairs
    training_pairs(model, terms, truth, fields, transitions) gives (start state, step t) are relaxed
    at fields[t] and compared with truth[t] (transition_loss), in shuffled batches."""
    run_dir = Path("results", run)
    model, init_args = load_run(Path("results", init))
    (path,) = loop_files(init_args["datasets"], "train")  # exactly one loop
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(init_args | {"run": run, "init": init}, indent=1))

    factor = init_args["coarsen"]
    loop = load_loop(path, factor)
    truth, fields = loop["m"], loop["fields"]
    with h5py.File(path) as f:
        relaxed_truth = f["dm_max"][:] <= MAX_DM if "dm_max" in f else np.ones(len(fields), bool)  # type: ignore
    # transition t: from truth[t - 1] at fields[t] to truth[t], both relaxed states of the solver
    transitions = torch.tensor([t for t in range(1, len(fields)) if relaxed_truth[t - 1] and relaxed_truth[t]])
    terms = coarse_terms(*coarse_grid(path, factor))
    print(f"{loop['name']}: {len(transitions)} of {len(fields) - 1} transitions, from {init}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    log, best_cosine, first_epoch = [], -np.inf, 0  # epoch 0: INIT as it is
    if (run_dir / "state.pt").exists():  # go on from the last finished epoch
        state = torch.load(run_dir / "state.pt", map_location=DEVICE)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best_cosine, first_epoch = state["best_cosine"], state["epoch"] + 1
        log = json.loads((run_dir / "log.json").read_text())[:first_epoch]
        print(f"resuming after epoch {state['epoch']}", flush=True)

    for epoch in range(first_epoch, EPOCHS + 1):
        if epoch > 0:
            starts, targets = training_pairs(model, terms, truth, fields, transitions)
            model.train()  # tied layers keep a detached weight in eval mode
            losses, converged = [], []
            for batch in torch.randperm(len(targets)).split(BATCH_SIZE):
                keep_oriented_weights(model)
                t = targets[batch]
                loss, ok = transition_loss(model, *terms, starts[batch], fields[t], truth[t])
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                losses.append(loss.item())
                converged.append(ok.item())
            entry = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_converged": float(np.mean(converged))}
        else:
            entry = {"epoch": 0}

        if epoch % ROLLOUT_EVERY == 0:
            model.eval()
            with torch.no_grad():
                predicted, rollout_converged = rollout(model, *terms, truth[0], fields)
            cosine = cosine_per_step(predicted, truth)
            entry |= {"rollout_cosine": float(cosine.mean()), "rollout_converged": rollout_converged.float().mean().item()}
            if entry["rollout_cosine"] > best_cosine:
                best_cosine = entry["rollout_cosine"]
                torch.save(model.state_dict(), run_dir / "model.pt")
            entry["best_rollout_cosine"] = best_cosine

        log.append(entry)
        print(entry, flush=True)
        (run_dir / "log.json").write_text(json.dumps(log, indent=1))
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "best_cosine": best_cosine}
        torch.save(state, run_dir / "state.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run name: writes results/RUN")
    parser.add_argument("init", help="the run to start from (its train split: one loop)")
    args = parser.parse_args()
    fit(args.run, args.init, teacher_forced)


if __name__ == "__main__":
    main()
