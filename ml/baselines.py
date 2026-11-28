"""Non-learned baselines for the tumor prediction task (numpy + scipy, no torch).

Persistence:        tumor at t+dt = tumor at t.
Isotropic growth:   tumor at t grown equally in every direction by a radius r (in voxels).
                    One r per (aggressiveness, dt), fitted on the TRAINING runs to maximise
                    mean Dice. It knows how much tumors grow on average, but not where:
                    it ignores vessels and the oxygen field. r = 0 is persistence.
"""
from collections import defaultdict

import numpy as np
from scipy.ndimage import distance_transform_edt

RADII = np.round(np.arange(0.0, 20.001, 0.5), 2)


def dist_to_tumor(occ: np.ndarray) -> np.ndarray:
    """Euclidean distance (voxels) from every voxel to the nearest tumor voxel."""
    if not occ.any():
        return np.full(occ.shape, np.inf, dtype=np.float32)
    return distance_transform_edt(~occ).astype(np.float32)


def dice_curve(d: np.ndarray, y: np.ndarray, mask: np.ndarray, radii=RADII) -> np.ndarray:
    """Dice of the prediction {d <= r} for every r, computed in one pass via sorted distances."""
    dm = np.sort(d[mask])
    dy = np.sort(d[mask & y])
    inter = np.searchsorted(dy, radii, side="right")
    npred = np.searchsorted(dm, radii, side="right")
    denom = npred + dy.size
    return np.where(denom > 0, 2 * inter / np.maximum(denom, 1), 1.0)


def key(a_value: float, dt: float) -> str:
    return f"{a_value}|{int(round(dt))}"


def fit_radii(runs: list, pairs: list) -> dict:
    """Best radius per (A, dt) on the given (training) pairs."""
    curves = defaultdict(list)
    for ri, a, b in pairs:
        run = runs[ri]
        meta = run["meta"]
        occ = run["states"][a] != 0
        y = run["states"][b] != 0
        mask = run["vessel"] == 0
        curves[key(meta["aggressiveness"], meta["times"][b] - meta["times"][a])].append(
            dice_curve(dist_to_tumor(occ), y, mask))
    return {k: float(RADII[np.mean(v, axis=0).argmax()]) for k, v in sorted(curves.items())}


def binary_metrics(pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[float, float, int]:
    """Brier (= mismatch rate for a 0/1 prediction), Dice, predicted volume; non-vessel voxels only."""
    p, t = pred & mask, y & mask
    brier = float((p ^ t).sum() / mask.sum())
    denom = p.sum() + t.sum()
    dice = float(2 * (p & t).sum() / denom) if denom > 0 else 1.0
    return brier, dice, int(p.sum())