"""Repro: a residual block whose forward loops over its input's runtime length (Mamba's recurrent scan) is refused by
the depth-stack check, which traces the block symbolically without inputs."""
import torch
from torch import nn

from tensor_engine import trace


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(width, width, bias=False)

    def forward(self, h):
        y = self.lin(h)
        outs = [y[:, 0]]
        for i in range(1, h.shape[1]):
            outs.append(0.5 * outs[-1] + y[:, i])
        return h + torch.stack(outs, dim=1)


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)})
print("traced")
