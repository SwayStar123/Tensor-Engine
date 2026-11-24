import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, derive_for, trace


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(4, width)
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.emb = nn.Linear(width, 2 * width)

    def forward(self, x, emb):
        scale, shift = self.emb(emb).chunk(2, dim=1)
        h = self.norm(x) * (1 + scale)[:, :, None, None] + shift[:, :, None, None]
        return x + self.conv(F.silu(h))


class Net(nn.Module):
    """A conv residual stack whose blocks read a per-sample embedding through a FiLM (scale, shift) linear."""

    def __init__(self, width=8, depth=1):
        super().__init__()
        self.cond = nn.Linear(4, width)
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x, c):
        emb = self.cond(c)
        h = self.conv_in(x)
        for block in self.blocks:
            h = block(h, emb)
        return self.out(h)


traced = trace(lambda width, depth: Net(width, depth), lambda m: (torch.randn(2, 3, 4, 4), torch.randn(2, 4)), None,
               {"x": "BCHW", "c": "BF"}, axes={"width": (8, 16), "depth": (1, 2)})
derivation = derive_for(traced.graph, ADAM)
print("DERIVED", flush=True)
print(derivation.undetermined())
