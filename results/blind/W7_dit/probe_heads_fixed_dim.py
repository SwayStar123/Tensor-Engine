"""Probe: the same block with heads grown at a fixed per-head size (model dim = heads x head_width), along head_width
and heads; and the DiT model so parameterised; trace + derive_for."""
import torch
import torch.nn as nn
import torch.nn.functional as F

import model as M
from tensor_engine import ADAM, derive_for, trace


class Block(nn.Module):
    def __init__(self, head_width=16, heads=2):
        super().__init__()
        self.heads, width = heads, heads * head_width
        self.inp = nn.Linear(16, width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width) for _ in range(4))
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        h = self.inp(x)
        b, n, c = h.shape
        q, k, v = (f(h).view(b, n, self.heads, c // self.heads).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.out(h + self.o(y))


def dit_batch(_m):
    torch.manual_seed(0)
    return M.training_batch(M.BATCH)[0]


RUNS = {
    "block/head_width+heads": (lambda **kw: Block(**kw), lambda _m: (torch.randn(2, 8, 16),), {"x": "BTF"},
                               {"head_width": (16, 32), "heads": (2, 4)}),
    "dit/head_width+depth+heads": (lambda head_width, depth, heads: M.Model(width=head_width * heads, depth=depth,
                                                                            heads=heads),
                                   dit_batch, {"x": "BCHW", "t": "B", "y": "B"},
                                   {"head_width": (16, 32), "depth": (1, 2), "heads": (2, 4)}),
}
for name, (build, example, layouts, axes) in RUNS.items():
    try:
        traced = trace(build, example, None, layouts, axes=axes)
        derive_for(traced.graph, ADAM)
        print(f"== {name}: DERIVED")
    except Exception as error:
        print(f"== {name}: {type(error).__name__}: {error}")
