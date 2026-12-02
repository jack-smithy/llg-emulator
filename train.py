"""Train the learned wall energy so that the stored truth states are stable equilibria of the coarse model.

Every stored state is a relaxed state of the fine physics at its applied field. On the coarse grid,
coarse demag + exchange + applied field leave a torque on the block-averaged state; the learned energy
E_theta (model.py) must cancel it, and every state must be a minimum, not a saddle:

    L = mean |P h_eff(m)|^2 / Ms^2  +  lambda_stability * mean relu(-kappa / Ms)^2,

kappa the softest curvature of the coarse energy at m (physics.softest_curvature), both averaged over
the magnet's cells. Batches mix the loops of DATASETS/train, whatever their geometry: every state is
padded with air to the largest grid (data.StoredStates), which changes nothing in the physics or the
learned energy. No relaxation is needed to train, except for the optional hold term (--lambda-hold):
from each truth state, at its own field, --hold-steps BB steps of the coarse model (the last
--hold-grad-steps backpropagated), adding lambda_hold * mean(1 - cos(m_relaxed, m)), so that
relaxations keep the truth states rather than drifting off to another one. Every --val-every epochs, and at the last epoch, the
same loss is measured on DATASETS/valid; the weights with the lowest validation loss are model.pt.
Rollouts of whole loops are separate: `rollout.py RUN --split test`.

    python train.py RUN --coarsen 2 --epochs 15 --seed 0          (one long job: scripts/train.slrm)
    python train.py debug --datasets datasets-debug --epochs 2    (a quick check: scripts/train_debug.slrm)

Writes results/RUN/{args.json, log.json (one entry per epoch), model.pt (the best weights)}.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from data import MAX_DM, StoredStates
from datagen import Ms
from model import WallEnergy
from physics import DEVICE, KD, effective_field, relax_unrolled, softest_curvature, tangent
from rollout import coarse_terms

WARMUP_STEPS = 100


def torque_loss(model, demag_field, exchange_field, m, h_ext, mask):
    """Mean |P h_eff|^2 / Ms^2 over the magnet's cells, per sample (B,)."""
    h = effective_field(model, demag_field, exchange_field, m, h_ext, mask)
    return (tangent(m, h) ** 2).sum(dim=(1, 2, 3, 4)) / mask.sum(dim=(1, 2, 3)) / Ms**2


def hold_loss(model, demag_field, exchange_field, m, h_ext, mask, steps, grad_steps):
    """How far the relaxation carries a truth state away at its own field: mean over the magnet's
    cells of 1 - cos(m_relaxed, m) after `steps` BB steps, per sample (B,)."""
    relaxed = relax_unrolled(model, demag_field, exchange_field, m, h_ext, mask, steps, grad_steps)
    return ((1 - (relaxed * m).sum(-1)) * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3))


def compute_losses(model, demag_field, exchange_field, batch, weights) -> dict[str, torch.Tensor]:
    """L = L_torque + lambda_stability * L_stability (+ lambda_hold * L_hold) on one batch, and its parts."""
    m, mask, h_ext = (batch[key].to(DEVICE) for key in ("m", "mask", "h_ext"))
    torque = torque_loss(model, demag_field, exchange_field, m, h_ext, mask).mean()
    kappa = softest_curvature(model, demag_field, exchange_field, m, h_ext, mask) / Ms
    instability = (torch.relu(-kappa) ** 2).mean()
    losses = {
        "loss": torque + weights["lambda_stability"] * instability,
        "torque_loss": torque,
        "instability": instability,
        "unstable_fraction": (kappa < 0).float().mean(),
    }
    if weights["lambda_hold"] > 0:
        hold = hold_loss(
            model, demag_field, exchange_field, m, h_ext, mask, weights["hold_steps"], weights["hold_grad_steps"]
        ).mean()
        losses["loss"] = losses["loss"] + weights["lambda_hold"] * hold
        losses["hold"] = hold
    return losses


def train_step(model, optimizer, scheduler, demag_field, exchange_field, batch, weights):
    losses = compute_losses(model, demag_field, exchange_field, batch, weights)
    optimizer.zero_grad()
    losses["loss"].backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    return {name: value.detach() for name, value in losses.items()}


@torch.no_grad()  # the model and the curvature switch grad on for their own derivatives
def validate(model, demag_field, exchange_field, loader, weights) -> dict[str, float]:
    """The losses averaged over the batches of the loader."""
    model.eval()
    losses = [compute_losses(model, demag_field, exchange_field, batch, weights) for batch in loader]
    model.train()
    return {name: torch.stack([b[name] for b in losses]).mean().item() for name in losses[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run name: writes results/RUN")
    parser.add_argument("--datasets", default="datasets", help="reads DATASETS/{train,valid}")
    parser.add_argument("--coarsen", type=int, default=2)
    parser.add_argument("--model", choices=["plain", "tied"], default="plain", help="tied: the symmetric TiedResNet3d")
    parser.add_argument("--epochs", type=int, default=15, help="passes over DATASETS/train (~660 steps each at batch 16)")
    parser.add_argument("--val-every", type=int, default=4, help="epochs between validation losses")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-stability", type=float, default=1.0)
    parser.add_argument("--lambda-hold", type=float, default=0.0, help="weight of the hold loss (0: off)")
    parser.add_argument("--hold-steps", type=int, default=500, help="BB steps of the hold relaxation")
    parser.add_argument("--hold-grad-steps", type=int, default=50, help="of them, the last ones backpropagated")
    parser.add_argument("--max-dm", type=float, default=MAX_DM, help="leave out stored states with a larger dm_max (inf: keep all)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = Path("results", args.run)
    if (run_dir / "log.json").exists():
        print(f"{run_dir} already exists", flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=1))

    torch.manual_seed(args.seed)
    train_set = StoredStates(args.datasets, "train", args.coarsen, args.max_dm)
    valid_set = StoredStates(args.datasets, "valid", args.coarsen, args.max_dm)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=3, pin_memory=True
    )
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size, num_workers=3, pin_memory=True)
    print(
        f"{len(train_set)} train states padded to {train_set.shape}, "
        f"{len(valid_set)} valid states padded to {valid_set.shape}",
        flush=True,
    )
    # the two splits can be padded to different grids, but have the same coarse cell size
    train_terms = coarse_terms(train_set.shape, train_set.dx)
    valid_terms = coarse_terms(valid_set.shape, valid_set.dx)

    model = WallEnergy(Kd=KD, V=math.prod(train_set.dx), Ms=Ms, tied=args.model == "tied").to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = args.epochs * len(train_loader)
    scheduler = SequentialLR(
        optimizer,
        [
            LinearLR(optimizer, start_factor=0.01, total_iters=WARMUP_STEPS),
            CosineAnnealingLR(optimizer, T_max=max(1, steps - WARMUP_STEPS)),
        ],
        milestones=[WARMUP_STEPS],
    )

    weights = {
        key: getattr(args, key) for key in ("lambda_stability", "lambda_hold", "hold_steps", "hold_grad_steps")
    }
    log = []
    best_val, best_epoch = math.inf, None
    for epoch in range(1, args.epochs + 1):
        train = [
            train_step(model, optimizer, scheduler, *train_terms, batch, weights)
            for batch in train_loader
        ]
        entry = {"epoch": epoch, "lr": scheduler.get_last_lr()[0]}
        entry |= {f"train_{name}": torch.stack([t[name] for t in train]).mean().item() for name in train[0]}

        if epoch % args.val_every == 0 or epoch == args.epochs:
            val = validate(model, *valid_terms, valid_loader, weights)
            entry |= {f"val_{name}": value for name, value in val.items()}
            if val["loss"] < best_val:  # NaN never counts as best
                best_val, best_epoch = val["loss"], epoch
                torch.save(model.state_dict(), run_dir / "model.pt")
            entry["best_epoch"] = best_epoch

        log.append(entry)
        print(entry, flush=True)
        (run_dir / "log.json").write_text(json.dumps(log, indent=1))

    if best_epoch is None:  # every validation loss was NaN: keep the last weights rather than none
        print("no finite validation loss: model.pt holds the last weights", flush=True)
        torch.save(model.state_dict(), run_dir / "model.pt")
    print(f"best weights at epoch {best_epoch}: validation loss {best_val:.4g}", flush=True)


if __name__ == "__main__":
    main()
