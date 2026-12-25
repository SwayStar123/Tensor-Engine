"""A two-stage ConvNeXt (stem, block, downsample, block, head), stochastic depth off: the V23b test model."""
import torch
import torch.nn.functional as F
from torch import nn


class ChannelsFirstLN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        return self.weight[:, None, None] * ((x - u) / torch.sqrt(s + 1e-6)) + self.bias[:, None, None]


class Block(nn.Module):
    def __init__(self, c, ls_init=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.LayerNorm(c, eps=1e-6)
        self.pwconv1, self.pwconv2 = nn.Linear(c, 4 * c), nn.Linear(4 * c, c)
        self.gamma = nn.Parameter(ls_init * torch.ones(c))

    def forward(self, x):
        h = self.dwconv(x).permute(0, 2, 3, 1)
        h = self.gamma * self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
        return x + h.permute(0, 3, 1, 2)


class ConvNeXt(nn.Module):
    def __init__(self, width, classes=10, ls_init=1e-6):
        super().__init__()
        c0, c1 = width, 2 * width
        self.stem, self.stem_norm = nn.Conv2d(3, c0, 4, stride=4), ChannelsFirstLN(c0)
        self.block0 = Block(c0, ls_init)
        self.down_norm, self.down = ChannelsFirstLN(c0), nn.Conv2d(c0, c1, 2, stride=2)
        self.block1 = Block(c1, ls_init)
        self.head_norm, self.head = nn.LayerNorm(c1, eps=1e-6), nn.Linear(c1, classes)

    def forward(self, x):
        x = self.block0(self.stem_norm(self.stem(x)))
        x = self.block1(self.down(self.down_norm(x)))
        return self.head(self.head_norm(x.mean((-2, -1))))
