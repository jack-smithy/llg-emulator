"""Train a network to predict the next state of a field sweep: m[t + 1] from m[t] and the applied field
of step t + 1 (model.NextState), with no coarse physics.

Training unrolls the model: from a true state m[t] it steps through the next --unroll fields with its
own states m'[t + k] = model(m'[t + k - 1], h[t + k]), m'[t] = m[t], and

    L = mean over k = 1 ... unroll of mean (m'[t + k] - m[t + k])^2

over the windows of consecutive stored states of DATASETS/train (data.StoredStates); --unroll 1 is
one-step training, every step from the truth. All stored states are used, also the ones the solver did
not relax (stored dm_max above data.MAX_DM): they sit where the loop switches, and a rollout has to
pass through them. With --augment every train window is turned by a random symmetry of the magnet that
leaves its applied field as it is (data.random_field_symmetry; the runs before 2026-12-09 drew from all
16 symmetries, which also turn the field). The training steps run the network in bfloat16
(torch.autocast), the valid rollouts in float32. Every --val-every epochs, and at the last epoch, every
loop of DATASETS/valid is rolled out from its first state with the model's own states; the weights with
the best mean cosine between rolled-out and true states are model.pt.

    python train.py RUN --datasets datasets-loop12 --epochs 3000 --val-every 100 --unroll 8    (overfit one loop)
    python train.py RUN --datasets datasets-restricted --epochs 100 --val-every 4 --unroll 8 --hidden-channels 64 --dilations 1 2 4 8 4 2 1 --lr 3e-4 --augment
                                    (the restricted dataset, a network that sees the whole magnet; at the
                                    default --lr 1e-3 this network stays at the identity, 128 channels need 1e-4)
    python train.py debug --datasets datasets-debug --epochs 2 --val-every 1        (scripts/train_debug.slrm)

Writes results/RUN/{args.json, log.json (one entry per epoch), model.pt (the best weights)}.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from data import StoredStates, load_loop, loop_files, random_field_symmetry
from model import NextState
from physics import DEVICE
from rollout import cosine_per_step

WARMUP_STEPS = 100


def train_step(model, optimizer, scheduler, batch) -> torch.Tensor:
    # windows of K + 1 states: m (B, K + 1, 3, X, Y, Z), h_ext (B, K + 1, 3)
    m, mask, h_ext = (batch[key].to(DEVICE) for key in ("m", "mask", "h_ext"))
    state, loss = m[:, 0], 0.0
    # bfloat16 inside the network's convolutions: 9x faster than exact float32 (physics.py switches
    # TF32 off), with a state error of ~3e-3 after 8 steps; states and loss stay float32
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(
            1, m.shape[1]
        ):  # from the true first state on, the model's own states
            state = model(state, h_ext[:, k], mask)
            loss = loss + F.mse_loss(state, m[:, k])
    loss = loss / (m.shape[1] - 1)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    return loss.detach()


@torch.no_grad()
def rollout_cosine(model, datasets: str, factor: int) -> float:
    """Every loop of DATASETS/valid, from its first state through its fields with the model's own
    states: the mean over loops, steps and cells of cos(m_model, m_truth)."""
    model.eval()
    cosines = []
    for path in loop_files(datasets, "valid"):
        loop = load_loop(path, factor)  # (T, X, Y, Z, 3); the network works on (3, X, Y, Z)
        states = [loop["m"][0].permute(3, 0, 1, 2)]
        for h in loop["fields"][1:]:
            states.append(model(states[-1][None], h[None])[0])
        states = torch.stack(states).permute(0, 2, 3, 4, 1)
        cosines.append(float(cosine_per_step(states, loop["m"]).mean()))
    model.train()
    return sum(cosines) / len(cosines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", help="run name: writes results/RUN")
    parser.add_argument(
        "--datasets", default="datasets", help="reads DATASETS/{train,valid}"
    )
    parser.add_argument("--coarsen", type=int, default=2)
    parser.add_argument(
        "--epochs", type=int, default=15, help="passes over DATASETS/train"
    )
    parser.add_argument(
        "--val-every", type=int, default=4, help="epochs between valid rollouts"
    )
    parser.add_argument(
        "--unroll",
        type=int,
        default=1,
        help="steps the model is unrolled from a true state",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="a random symmetry of the magnet that keeps the field, per train window",
    )
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument(
        "--network",
        choices=["resnet", "unet", "localno"],
        default="resnet",
        help="unet: nn.arch.UNet3d, localno: neuralop's LocalNO, in place of the ResNet (--dilations is not used)",
    )
    parser.add_argument(
        "--dilations",
        type=int,
        nargs="+",
        default=[1, 1],
        help="one residual block each: a cell sees 2 * sum cells",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = Path("results", args.run)
    if (run_dir / "log.json").exists():
        print(f"{run_dir} already exists", flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=1))

    if args.network == "localno":
        # LocalNO runs in float32 (nn.arch.LocalNO3d): with TF32 convolutions, which physics.py
        # switches off for the relaxation that training does not use, a step is 2.4x faster
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    torch.manual_seed(args.seed)
    train_set = StoredStates(
        args.datasets,
        "train",
        args.coarsen,
        steps=args.unroll,
        max_dm=math.inf,
        transform=random_field_symmetry if args.augment else None,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=3,
        pin_memory=True,
        persistent_workers=True,
    )
    print(f"{len(train_set)} train windows padded to {train_set.shape}", flush=True)

    model = NextState(args.hidden_channels, args.dilations, args.network).to(DEVICE)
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

    log = []
    best_cosine, best_epoch = -1.0, None
    for epoch in range(1, args.epochs + 1):
        losses = [
            train_step(model, optimizer, scheduler, batch) for batch in train_loader
        ]
        entry = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "train_loss": torch.stack(losses).mean().item(),
        }

        if epoch % args.val_every == 0 or epoch == args.epochs:
            entry["rollout_cosine"] = rollout_cosine(model, args.datasets, args.coarsen)
            if entry["rollout_cosine"] > best_cosine:
                best_cosine, best_epoch = entry["rollout_cosine"], epoch
                torch.save(model.state_dict(), run_dir / "model.pt")
            entry["best_epoch"] = best_epoch

        log.append(entry)
        print(entry, flush=True)
        (run_dir / "log.json").write_text(json.dumps(log, indent=1))

    print(
        f"best weights at epoch {best_epoch}: rollout cosine {best_cosine:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
