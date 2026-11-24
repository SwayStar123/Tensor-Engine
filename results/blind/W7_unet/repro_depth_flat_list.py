import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import trace


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        return x + self.conv(F.silu(x))


class Net(nn.Module):
    """improved-DDPM's flat `input_blocks` list: the blocks of every level and the downsamplers in one numbered list,
    so a deeper build renumbers the modules after the first level."""

    def __init__(self, width=8, depth=1):
        super().__init__()
        self.input_blocks = nn.ModuleList([nn.Conv2d(3, width, 3, padding=1)])
        for level in range(2):
            self.input_blocks.extend(Block(width) for _ in range(depth))
            if level == 0:
                self.input_blocks.append(nn.Conv2d(width, width, 3, stride=2, padding=1))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        for block in self.input_blocks:
            x = block(x)
        return self.out(x)


trace(lambda width, depth: Net(width, depth), lambda m: (torch.randn(2, 3, 4, 4),), None, {"x": "BCHW"},
      axes={"width": (8, 16), "depth": (1, 2)})
print("TRACED")
