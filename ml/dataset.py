"""Loads simulator runs and builds (snapshot t, snapshot t+dt) training pairs.

Input channels (C_IN = 8), all shaped (D, H, W) = (Nz, Ny, Nx):
  0-3  one-hot cell state at t: empty, proliferating, quiescent, necrotic
  4    vessel map (binary)
  5    aggressiveness A, scaled to [0, 1] over {0.6, 1.1, 2.0}
  6    vessel density target, scaled to [0, 1] over [1%, 4%]
  7    dt, scaled to [0, 1] over [0, 450] h
Target: 1 where the voxel holds any tumor cell (proliferating, quiescent or necrotic) at t+dt.
Mask:   1 on non-vessel voxels (loss and metrics ignore vessel voxels).

CTL density is constant in this dataset (10%), so it is not an input channel.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

A_MIN, A_MAX = 0.6, 2.0
VD_MIN, VD_MAX = 0.01, 0.04
DT_MAX = 450.0
C_IN = 8


def load_run(path_json: Path) -> dict:
    meta = json.loads(path_json.read_text())
    nx, ny, nz = meta["grid"]
    n = nx * ny * nz
    s = meta["snapshots"]
    raw = np.fromfile(path_json.with_suffix(".bin"), dtype=np.uint8)
    assert raw.size == (s + 1) * n, f"{path_json}: unexpected file size"
    # simulator index = i + Nx*(j + Ny*k)  ->  C-order reshape gives [k, j, i]
    states = raw[: s * n].reshape(s, nz, ny, nx)
    vessel = raw[s * n:].reshape(nz, ny, nx)
    return {"meta": meta, "states": states, "vessel": vessel}


def split_runs(data_dir: str, seed: int = 0, ratios=(0.70, 0.15, 0.15)) -> dict:
    """Run-level 70/15/15 split, stratified by aggressiveness so every split has all three levels."""
    metas = [json.loads(p.read_text()) for p in sorted(Path(data_dir).glob("run_*.json"))]
    by_a: dict[float, list[int]] = {}
    for m in metas:
        by_a.setdefault(m["aggressiveness"], []).append(m["run"])
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for runs in by_a.values():
        rng.shuffle(runs)
        n_tr = round(len(runs) * ratios[0])
        n_va = round(len(runs) * ratios[1])
        out["train"] += runs[:n_tr]
        out["val"] += runs[n_tr:n_tr + n_va]
        out["test"] += runs[n_tr + n_va:]
    return {k: sorted(v) for k, v in out.items()}


class TumorPairs(Dataset):
    def __init__(self, data_dir: str, run_ids: list[int], augment: bool = False):
        self.runs = [load_run(Path(data_dir) / f"run_{r:03d}.json") for r in run_ids]
        self.augment = augment
        self.pairs = []  # (run index, snapshot a, snapshot b)
        for ri, run in enumerate(self.runs):
            s = run["meta"]["snapshots"]
            for a in range(s):
                for b in range(a + 1, s):
                    self.pairs.append((ri, a, b))

    def __len__(self):
        return len(self.pairs)

    def dt_hours(self, idx: int) -> float:
        ri, a, b = self.pairs[idx]
        t = self.runs[ri]["meta"]["times"]
        return float(t[b] - t[a])

    def __getitem__(self, idx):
        ri, a, b = self.pairs[idx]
        run = self.runs[ri]
        meta = run["meta"]
        s_t = torch.from_numpy(run["states"][a].astype(np.int64))
        vessel = torch.from_numpy(run["vessel"].astype(np.float32))
        dt = float(meta["times"][b] - meta["times"][a])

        x = torch.empty((C_IN, *s_t.shape), dtype=torch.float32)
        x[0:4] = torch.nn.functional.one_hot(s_t, 4).permute(3, 0, 1, 2).float()
        x[4] = vessel
        x[5] = (meta["aggressiveness"] - A_MIN) / (A_MAX - A_MIN)
        x[6] = (meta["vesselDensityTarget"] - VD_MIN) / (VD_MAX - VD_MIN)
        x[7] = dt / DT_MAX

        y = torch.from_numpy((run["states"][b] != 0).astype(np.float32)).unsqueeze(0)
        mask = (1.0 - vessel).unsqueeze(0)

        if self.augment:
            # mirror flips are exact symmetries: isotropic diffusion, zero-flux walls
            for axis in (1, 2, 3):
                if random.random() < 0.5:
                    x, y, mask = x.flip(axis), y.flip(axis), mask.flip(axis)

        return x, y, mask, torch.tensor(dt)