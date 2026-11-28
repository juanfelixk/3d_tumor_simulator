"""Evaluate the trained model on the held-out test runs and report metrics as a function of dt.

  python ml/evaluate.py --data data --ckpt checkpoints

Compares the U-Net with two baselines (see baselines.py):
  persistence  tumor at t+dt = tumor at t
  isotropic    tumor at t grown uniformly by a radius fitted per (A, dt) on the training runs
The fitted radii are saved to <ckpt>/dilation_radii.json (refit with --refit-radii).

Writes <ckpt>/test_pairs.csv (one row per pair) and <ckpt>/test_by_dt.csv.
U-Net volume = expected count (sum of probabilities); baselines are 0/1 maps, so their Brier
equals the fraction of mismatched voxels.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines import binary_metrics, dist_to_tumor, fit_radii, key
from dataset import C_IN, TumorPairs
from metrics import brier_per_sample, dice_per_sample
from unet3d import UNet3D

METHODS = [("unet", "U-Net"), ("persist", "Persistence"), ("iso", "Isotropic growth")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--refit-radii", action="store_true")
    args = ap.parse_args()
    ck = Path(args.ckpt)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    split = json.loads((ck / "split.json").read_text())
    log = json.loads((ck / "train_log.json").read_text())
    tau = log["tau"]

    # isotropic-growth baseline: fit radii on the training runs only
    radii_path = ck / "dilation_radii.json"
    if args.refit_radii or not radii_path.exists():
        print("fitting isotropic-growth radii on training runs ...", flush=True)
        tr = TumorPairs(args.data, split["train"])
        radii = fit_radii(tr.runs, tr.pairs)
        radii_path.write_text(json.dumps(radii, indent=1))
        del tr
    radii = json.loads(radii_path.read_text())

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
            for i in range(x.size(0)):
                ri, a, bb = ds.pairs[k]
                run = ds.runs[ri]
                meta = run["meta"]
                occ = run["states"][a] != 0
                yt = run["states"][bb] != 0
                mask = run["vessel"] == 0
                d = dist_to_tumor(occ)
                r = radii[key(meta["aggressiveness"], float(dt[i]))]
                br_p, di_p, vo_p = binary_metrics(occ, yt, mask)
                br_i, di_i, vo_i = binary_metrics(d <= r, yt, mask)
                rows.append({
                    "run": meta["run"], "A": meta["aggressiveness"],
                    "vessel_density": round(meta["vesselDensityTarget"], 4),
                    "t": meta["times"][a], "dt": float(dt[i]), "vol_true": int(vol_true[i]),
                    "brier_unet": float(brier[i]), "dice_unet": float(dice[i]),
                    "vol_unet": float(vol_exp[i]), "vol_unet_binary": int(b[i].sum()),
                    "brier_persist": br_p, "dice_persist": di_p, "vol_persist": vo_p,
                    "brier_iso": br_i, "dice_iso": di_i, "vol_iso": vo_i, "iso_radius": r,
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
        s = {"dt": dt, "n_pairs": len(g)}
        for mk, _ in METHODS:
            vp = np.array([r[f"vol_{mk}"] for r in g], float)
            s[f"brier_{mk}"] = float(np.mean([r[f"brier_{mk}"] for r in g]))
            s[f"dice_{mk}"] = float(np.mean([r[f"dice_{mk}"] for r in g]))
            s[f"dice_{mk}_std"] = float(np.std([r[f"dice_{mk}"] for r in g]))
            s[f"volerr_{mk}"] = float(np.mean(np.abs(vp - vt) / np.maximum(vt, 1)))
        summary.append(s)
    with open(ck / "test_by_dt.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)

    print(f"tau = {tau}   test pairs = {len(rows)}")
    for mk, name in METHODS:
        print(f"\n{name}")
        print(f"{'dt[h]':>6} {'n':>4} {'Brier':>9} {'Dice':>14} {'|dV|/V':>8}")
        for s in summary:
            print(f"{s['dt']:6.0f} {s['n_pairs']:4d} {s[f'brier_{mk}']:9.5f} "
                  f"{s[f'dice_{mk}']:7.3f}±{s[f'dice_{mk}_std']:.3f} {s[f'volerr_{mk}']:8.3f}")
    print("\noverall")
    for mk, name in METHODS:
        print(f"  {name:17s} Brier {np.mean([r[f'brier_{mk}'] for r in rows]):.5f}  "
              f"Dice {np.mean([r[f'dice_{mk}'] for r in rows]):.4f}")
    print(f"\nisotropic radii (voxels) per A|dt: {radii}")


if __name__ == "__main__":
    main()