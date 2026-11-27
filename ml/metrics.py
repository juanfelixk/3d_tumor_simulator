import torch

def brier_per_sample(p, y, m):
    """Mean squared error between probability and outcome over non-vessel voxels (V)."""
    dims = tuple(range(1, p.dim()))
    return (((p - y) ** 2) * m).sum(dims) / m.sum(dims)

def dice_per_sample(b, y, eps=1e-8):
    """Dice = 2|b∩y| / (|b|+|y|). Both empty counts as perfect agreement (1)."""
    dims = tuple(range(1, b.dim()))
    inter = (b * y).sum(dims)
    denom = b.sum(dims) + y.sum(dims)
    return torch.where(denom > 0, 2 * inter / (denom + eps), torch.ones_like(denom))