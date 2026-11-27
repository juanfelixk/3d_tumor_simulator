"""Train the 3D U-Net with masked BCE, early-stop on validation loss, then pick tau on validation.

  python ml/train.py --data data --out checkpoints
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import C_IN, TumorPairs, split_runs
from metrics import dice_per_sample
from unet3d import UNet3D


def masked_bce(logits, y, mask):
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * mask).sum() / mask.sum()


@torch.no_grad()
def collect_probs(model, loader, device):
    model.eval()
    ps, ys, ms, dts = [], [], [], []
    for x, y, m, dt in loader:
        p = torch.sigmoid(model(x.to(device))).float().cpu()
        ps.append(p); ys.append(y); ms.append(m); dts.append(dt)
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y, m, _ in train_dl:
            x, y, m = x.to(device), y.to(device), m.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=use_amp):
                logits = model(x)
            loss = masked_bce(logits.float(), y, m)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item() * x.size(0)
        tr_loss /= len(train_dl.dataset)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for x, y, m, _ in val_dl:
                x, y, m = x.to(device), y.to(device), m.to(device)
                va_loss += masked_bce(model(x).float(), y, m).item() * x.size(0)
        va_loss /= len(val_ds)
        sched.step(va_loss)
        history.append({"epoch": epoch, "train_bce": tr_loss, "val_bce": va_loss})
        print(f"epoch {epoch:3d}  train {tr_loss:.5f}  val {va_loss:.5f}  lr {opt.param_groups[0]['lr']:.1e}")

        if va_loss < best_val - 1e-6:
            best_val, bad = va_loss, 0
            torch.save(model.state_dict(), out / "best.pt")
        elif (bad := bad + 1) >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    p, y, m, _ = collect_probs(model, val_dl, device)
    tau, scores = select_tau(p, y, m)
    print(f"selected tau = {tau}  (val mean Dice {scores[tau]:.4f})")
    (out / "train_log.json").write_text(json.dumps({
        "args": vars(args), "best_val_bce": best_val, "tau": tau,
        "val_dice_by_tau": scores, "history": history}, indent=1))


if __name__ == "__main__":
    main()