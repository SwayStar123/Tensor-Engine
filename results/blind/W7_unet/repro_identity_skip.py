import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import trace


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.skip = nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.conv(F.silu(x))


class Net(nn.Module):
    def __init__(self, width=8, depth=1):
        super().__init__()
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        h = self.conv_in(x)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


trace(lambda width, depth: Net(width, depth), lambda m: (torch.randn(2, 3, 4, 4),), None, {"x": "BCHW"},
      axes={"width": (8, 16), "depth": (1, 2)})
print("TRACED")
