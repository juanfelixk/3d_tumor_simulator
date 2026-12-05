import torch


def brier_per_sample(p, y, m):
    """Masked Brier score."""
    dims = tuple(range(1, p.dim()))
    return (((p - y) ** 2) * m).sum(dims) / m.sum(dims)


def dice_per_sample(b, y, eps=1e-8):
    """Dice; both empty counts as 1."""
    dims = tuple(range(1, b.dim()))
    inter = (b * y).sum(dims)
    denom = b.sum(dims) + y.sum(dims)
    return torch.where(denom > 0, 2 * inter / (denom + eps), torch.ones_like(denom))
