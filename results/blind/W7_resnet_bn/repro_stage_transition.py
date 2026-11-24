"""A residual stage whose first block is a stride-2 transition (1x1 conv shortcut) and whose further blocks are
identical (classic ResNet `_make_layer`), traced along depth = blocks per stage."""
import torch
from torch import nn
import torch.nn.functional as F

from tensor_engine import trace


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.shortcut = None if cin == cout and stride == 1 else nn.Conv2d(cin, cout, 1, stride=stride, bias=False)

    def forward(self, x):
        return F.relu(self.conv(x) + (x if self.shortcut is None else self.shortcut(x)))


class Net(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.stage = nn.Sequential(*[Block(width if i == 0 else 2 * width, 2 * width, 2 if i == 0 else 1)
                                     for i in range(depth)])
        self.fc = nn.Linear(2 * width, 10)

    def forward(self, x):
        return self.fc(self.stage(self.stem(x)).mean((2, 3)))


trace(lambda width, depth: Net(width, depth), lambda model: (torch.randn(4, 3, 8, 8),), None, {"x": "BCHW"},
      axes={"width": (32, 64), "depth": (1, 2)})
