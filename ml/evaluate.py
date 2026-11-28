"""Evaluate the trained model on the held-out test runs and report metrics as a function of dt.

  python ml/evaluate.py --data data --ckpt checkpoints

Writes checkpoints/test_pairs.csv (one row per pair) and checkpoints/test_by_dt.csv.

Baseline (persistence): predict that the tumor at t+dt occupies exactly the voxels it occupies
at t. It needs no training; the U-Net should beat it, by more as dt grows.
Predicted volume is reported two ways: expected count (sum of probabilities) and the
binarised count at tau. The true volume is the simulated tumor cell count.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import C_IN, TumorPairs
from metrics import brier_per_sample, dice_per_sample
from unet3d import UNet3D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    ck = Path(args.ckpt)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    split = json.loads((ck / "split.json").read_text())
    log = json.loads((ck / "train_log.json").read_text())
    tau = log["tau"]

    ds = TumorPairs(args.data, split["test"])
    dl = DataLoader(ds, batch_size=args.batch)
    model = UNet3D(c_in=C_IN, base=log["args"]["base"]).to(device)
    model.load_state_dict(torch.load(ck / "best.pt", map_location=device))
    model.eval()

    rows, k = [], 0
    with torch.no_grad():
        for x, y, m, dt in dl:
            p = torch.sigmoid(model(x.to(device))).float().cpu()
            b = (p > tau).float() * m
            brier = brier_per_sample(p, y, m)
            dice = dice_per_sample(b, y * m)
            vol_true = (y * m).sum((1, 2, 3, 4))
            vol_exp = (p * m).sum((1, 2, 3, 4))
            vol_bin = b.sum((1, 2, 3, 4))
            # persistence baseline: tumor at t (channels 1-3 = proliferating, quiescent, necrotic)
            pb = x[:, 1:4].sum(1, keepdim=True).clamp(max=1) * m
            brier_pb = brier_per_sample(pb, y, m)
            dice_pb = dice_per_sample(pb, y * m)
            vol_pb = pb.sum((1, 2, 3, 4))
            for i in range(x.size(0)):
                ri, a, bb = ds.pairs[k]
                meta = ds.runs[ri]["meta"]
                rows.append({
                    "run": meta["run"], "A": meta["aggressiveness"],
                    "vessel_density": round(meta["vesselDensityTarget"], 4),
                    "t": meta["times"][a], "dt": float(dt[i]),
                    "brier": float(brier[i]), "dice": float(dice[i]),
                    "vol_true": int(vol_true[i]), "vol_expected": float(vol_exp[i]),
                    "vol_binary": int(vol_bin[i]),
                    "brier_persist": float(brier_pb[i]), "dice_persist": float(dice_pb[i]),
                    "vol_persist": int(vol_pb[i]),
                })
                k += 1

    with open(ck / "test_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    by_dt = defaultdict(list)
    for r in rows:
        by_dt[r["dt"]].append(r)
    summary = []
    for dt in sorted(by_dt):
        g = by_dt[dt]
        vt = np.array([r["vol_true"] for r in g], float)
        ve = np.array([r["vol_expected"] for r in g], float)
        vp = np.array([r["vol_persist"] for r in g], float)
        summary.append({
            "dt": dt, "n_pairs": len(g),
            "brier_mean": np.mean([r["brier"] for r in g]),
            "dice_mean": np.mean([r["dice"] for r in g]),
            "dice_std": np.std([r["dice"] for r in g]),
            "vol_rel_err_mean": float(np.mean(np.abs(ve - vt) / np.maximum(vt, 1))),
            "brier_persist_mean": np.mean([r["brier_persist"] for r in g]),
            "dice_persist_mean": np.mean([r["dice_persist"] for r in g]),
            "dice_persist_std": np.std([r["dice_persist"] for r in g]),
            "vol_rel_err_persist_mean": float(np.mean(np.abs(vp - vt) / np.maximum(vt, 1))),
        })
    with open(ck / "test_by_dt.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)

    print(f"tau = {tau}   test pairs = {len(rows)}")
    print(f"{'':11}| {'U-Net':^33} | {'Persistence baseline':^33}")
    print(f"{'dt[h]':>6} {'n':>4} | {'Brier':>8} {'Dice':>14} {'|dV|/V':>8} | "
          f"{'Brier':>8} {'Dice':>14} {'|dV|/V':>8}")
    for s in summary:
        print(f"{s['dt']:6.0f} {s['n_pairs']:4d} | {s['brier_mean']:8.5f} "
              f"{s['dice_mean']:7.3f}±{s['dice_std']:.3f} {s['vol_rel_err_mean']:8.3f} | "
              f"{s['brier_persist_mean']:8.5f} {s['dice_persist_mean']:7.3f}±{s['dice_persist_std']:.3f} "
              f"{s['vol_rel_err_persist_mean']:8.3f}")
    m = lambda key: np.mean([r[key] for r in rows])
    print(f"overall U-Net:       Brier {m('brier'):.5f}  Dice {m('dice'):.4f}")
    print(f"overall persistence: Brier {m('brier_persist'):.5f}  Dice {m('dice_persist'):.4f}")


if __name__ == "__main__":
    main()