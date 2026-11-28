"""Train the 3D U-Net with masked BCE, early-stop on validation loss, then pick tau on validation.

LOCAL:
PYTORCH_ENABLE_MPS_FALLBACK=1 python ml/train.py --data data --out checkpoints

VPS:
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy pandas scipy

tmux new -s train
source .venv/bin/activate
python ml/train.py --data data --out checkpoints --workers 4

tmux ls
tmux attach -t train

tmux detach-client -s train
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import C_IN, TumorPairs, split_runs
from metrics import dice_per_sample
from unet3d import UNet3D


def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"


def progress(phase, i, n, t0, loss=None):
    """One self-overwriting status line: phase, batch i/n, elapsed, ETA, running loss."""
    el = time.time() - t0
    eta = el / i * (n - i)
    msg = f"\r  {phase:5s} batch {i:4d}/{n} ({100 * i / n:5.1f}%) | {fmt(el)} elapsed, ETA {fmt(eta)}"
    if loss is not None:
        msg += f" | avg loss {loss:.5f}"
    print(msg, end="", flush=True)
    if i == n:
        print(flush=True)


def masked_bce(logits, y, mask):
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * mask).sum() / mask.sum()


@torch.no_grad()
def collect_probs(model, loader, device):
    model.eval()
    ps, ys, ms, dts = [], [], [], []
    t0 = time.time()
    for i, (x, y, m, dt) in enumerate(loader, 1):
        p = torch.sigmoid(model(x.to(device))).float().cpu()
        ps.append(p); ys.append(y); ms.append(m); dts.append(dt)
        progress("tau", i, len(loader), t0)
    return torch.cat(ps), torch.cat(ys), torch.cat(ms), torch.cat(dts)


def select_tau(p, y, m, grid=np.round(np.arange(0.05, 0.951, 0.025), 3)):
    """Single global threshold maximising mean Dice over all validation pairs."""
    scores = {float(t): dice_per_sample((p > t).float() * m, y * m).mean().item() for t in grid}
    best = max(scores, key=scores.get)
    return best, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    split = split_runs(args.data, seed=args.seed)
    (out / "split.json").write_text(json.dumps(split, indent=1))
    train_ds = TumorPairs(args.data, split["train"], augment=True)
    val_ds = TumorPairs(args.data, split["val"])
    print(f"runs train/val/test = {len(split['train'])}/{len(split['val'])}/{len(split['test'])}, "
          f"pairs train/val = {len(train_ds)}/{len(val_ds)}, device = {device}")

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, pin_memory=device == "cuda", drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers)

    model = UNet3D(c_in=C_IN, base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val, bad, history = float("inf"), 0, []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        print(f"epoch {epoch}/{args.epochs}", flush=True)
        t_ep = time.time()
        model.train()
        tr_loss, seen = 0.0, 0
        for i, (x, y, m, _) in enumerate(train_dl, 1):
            x, y, m = x.to(device), y.to(device), m.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=use_amp):
                logits = model(x)
            loss = masked_bce(logits.float(), y, m)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item() * x.size(0)
            seen += x.size(0)
            progress("train", i, len(train_dl), t_ep, tr_loss / seen)
        tr_loss /= seen   # drop_last=True: average over the samples actually used

        model.eval()
        va_loss, t_va = 0.0, time.time()
        with torch.no_grad():
            for i, (x, y, m, _) in enumerate(val_dl, 1):
                x, y, m = x.to(device), y.to(device), m.to(device)
                va_loss += masked_bce(model(x).float(), y, m).item() * x.size(0)
                progress("val", i, len(val_dl), t_va)
        va_loss /= len(val_ds)
        sched.step(va_loss)
        history.append({"epoch": epoch, "train_bce": tr_loss, "val_bce": va_loss})
        improved = va_loss < best_val - 1e-6
        if improved:
            best_val, bad = va_loss, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
        ep_time = time.time() - t_ep
        print(f"  -> train {tr_loss:.5f}  val {va_loss:.5f}  lr {opt.param_groups[0]['lr']:.1e}  "
              f"| epoch {fmt(ep_time)}, total {fmt(time.time() - t_start)}  "
              + ("| best so far, saved" if improved else f"| no improvement {bad}/{args.patience}"),
              flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=1))  # readable while training
        if not improved and bad >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break

    print(f"training finished in {fmt(time.time() - t_start)}; selecting tau on validation set", flush=True)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    p, y, m, _ = collect_probs(model, val_dl, device)
    tau, scores = select_tau(p, y, m)
    print(f"selected tau = {tau}  (val mean Dice {scores[tau]:.4f})")
    (out / "train_log.json").write_text(json.dumps({
        "args": vars(args), "best_val_bce": best_val, "tau": tau,
        "val_dice_by_tau": scores, "history": history}, indent=1))


if __name__ == "__main__":
    main()