"""Use after stopping train.py early (Ctrl+C): pick tau from checkpoints/best.pt and write train_log.json.

  PYTORCH_ENABLE_MPS_FALLBACK=1 python ml/finalize.py --data data --ckpt checkpoints
Then run evaluate.py as usual.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import C_IN, TumorPairs
from train import collect_probs, select_tau
from unet3d import UNet3D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--base", type=int, default=16)   # must match the value used in train.py
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    ck = Path(args.ckpt)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    split = json.loads((ck / "split.json").read_text())
    history = json.loads((ck / "history.json").read_text()) if (ck / "history.json").exists() else []
    val_dl = DataLoader(TumorPairs(args.data, split["val"]), batch_size=args.batch)

    model = UNet3D(c_in=C_IN, base=args.base).to(device)
    model.load_state_dict(torch.load(ck / "best.pt", map_location=device))
    p, y, m, _ = collect_probs(model, val_dl, device)
    tau, scores = select_tau(p, y, m)
    best_val = min((h["val_bce"] for h in history), default=None)
    print(f"selected tau = {tau}  (val mean Dice {scores[tau]:.4f})  best val BCE {best_val}")
    (ck / "train_log.json").write_text(json.dumps({
        "args": {"base": args.base, "stopped_early_manually": True},
        "best_val_bce": best_val, "tau": tau,
        "val_dice_by_tau": scores, "history": history}, indent=1))


if __name__ == "__main__":
    main()