"""3D U-Net (Cicek et al., 2016) for voxel-wise tumor occupancy probability.

48^3 input -> 3 poolings -> 6^3 bottleneck. Each spatial size must be divisible by 2**depth
(48 and 32 both work with depth 3).
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(min(groups, c_out), c_out),   # stable at the small batch sizes 3D needs
            nn.ReLU(inplace=True),
            nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(min(groups, c_out), c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet3D(nn.Module):
    def __init__(self, c_in: int = 8, base: int = 16, depth: int = 3):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]       # 16, 32, 64, 128
        self.depth = depth
        self.enc = nn.ModuleList([DoubleConv(c_in, chs[0])] +
                                 [DoubleConv(chs[i], chs[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList([nn.ConvTranspose3d(chs[i + 1], chs[i], 2, stride=2)
                                 for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv3d(chs[0], 1, 1)

    def forward(self, x):
        """Returns logits; apply torch.sigmoid for probabilities."""
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x)
            if i < self.depth:
                skips.append(x)
                x = self.pool(x)
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)