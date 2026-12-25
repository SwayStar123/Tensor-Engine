"""Depth-indexed init: per-block std, GPT-2 1/sqrt(2L), zero-init of the last block only, HF _init_weights via apply."""
import sys, math, warnings
import torch
from torch import nn
from tensor_engine import ADAM, MSE, derive_for, factor_branches, parameterize, trace
warnings.filterwarnings("ignore")
X = torch.randn(32, 8)

class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.up, self.down = nn.Linear(w, w, bias=False), nn.Linear(w, w, bias=False)
    def forward(self, x):
        return x + self.down(torch.tanh(self.up(x)))

class Net(nn.Module):
    def __init__(self, width, depth, init=None):
        super().__init__()
        self.inp = nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.head = nn.Linear(width, 2, bias=False)
        if init: init(self, depth)
    def forward(self, x):
        x = self.inp(x)
        for b in self.blocks:
            x = b(x)
        return self.head(x)

def per_index(m, L):       # std grows with the block index
    for i, b in enumerate(m.blocks):
        nn.init.normal_(b.down.weight, std=0.01 * 10 ** i)
def gpt2(m, L):            # GPT-2 residual projection: 0.02 / sqrt(2 L)
    for b in m.blocks:
        nn.init.normal_(b.down.weight, std=0.02 / math.sqrt(2 * L))
def zero_last(m, L):       # only the last block's output projection is zero
    nn.init.zeros_(m.blocks[-1].down.weight)
def zero_first(m, L):
    nn.init.zeros_(m.blocks[0].down.weight)
def hf(m, L):              # HF-style _init_weights through apply
    def _init_weights(mod):
        if isinstance(mod, nn.Linear):
            mod.weight.data.normal_(mean=0.0, std=0.02)
    m.apply(_init_weights)

cases = {"per_index": per_index, "gpt2": gpt2, "zero_last": zero_last, "zero_first": zero_first, "hf": hf}
for name, init in cases.items():
    if len(sys.argv) > 1 and sys.argv[1] != name: continue
    print(f"== {name}")
    build = lambda width, depth: Net(width, depth, init)
    try:
        traced = trace(build, lambda m: (X,), None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)}, objective=MSE)
        d = derive_for(traced.graph, ADAM)
        rules = parameterize(d, ADAM)
        print("  base_init:", {k: (a, round(b, 5)) for k, (a, b) in traced.base_init.items()})
        print("  rule init:", {k: str(r.init_std) for k, r in rules.items()})
        scale = {"width": 64, "depth": 4}
        model = build(**scale)
        before = {n: round(float(p.std()), 5) for n, p in model.named_parameters()}
        traced.apply_multipliers(model, rules, scale, factors=d.factors, branches=factor_branches(d))
        out = traced.init_(model, rules, scale)
        print("  module's own std :", before)
        print("  after init_  std :", {n: round(float(p.std()), 5) for n, p in model.named_parameters() if "weight" in n})
        print("  init_ stated:", [s.name for s in out])
    except Exception as e:
        print(f"  REFUSED {type(e).__name__}: {str(e)[:500]}")
