"""Exploration (not a deliverable): the depth exponent of a pre-stack parameter the loss reads only through branches."""
import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, MUON, SHAMPOO, SOAP, derive_for, format_table, parameterize, trace
from tensor_engine import solve
from tensor_engine.onset import orders

HEADS = 2


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.gamma = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        return x + self.proj(y) * self.gamma


class Model(nn.Module):
    def __init__(self, width=32, depth=1, read="cls"):
        super().__init__()
        self.read = read
        self.emb = nn.Linear(8, width)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 10)

    def forward(self, x):
        h = self.emb(x)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.head(h[:, 0] if self.read == "cls" else h.mean(1))


def run(opt, label, read):
    start = time.time()
    print(f"===== {label} read={read}", flush=True)
    traced = trace(lambda width, depth: Model(width, depth, read), lambda model: (torch.randn(4, 4, 8),), None,
                   {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, opt)
    print(format_table(parameterize(d, opt)))
    sized = solve.eps_sized_for(d, opt)
    other = solve._at_other_scale(sized)
    run_ = orders(sized, opt, damping=False)
    for name in ("emb.weight", "emb.bias", "cls"):
        r = sized.params[name]
        print(f"  {name}: grad[training]={r.grad} grad[init]={other.params[name].grad} eps_gradient={r.eps_gradient} "
              f"onset {[str(s[name]) for s in run_.grad]} lower {[str(s[name]) for s in run_.lower.grad]}")
    print("  tensor gradients (training | init):")
    for op in traced.graph.ops:
        name = op.output.name
        print(f"    {op.kind:9s} {name:50s} {sized.grad.get(name)} | {other.grad.get(name)}  "
              f"<- {[t.name for t in op.inputs]}")
    print(f"  seconds {time.time() - start:.0f}", flush=True)


for opt, label, read in ((ADAM, "ADAM", "cls"), (ADAM, "ADAM", "mean"), (SOAP, "SOAP", "cls"), (MUON, "MUON", "cls"),
                         (SHAMPOO, "SHAMPOO", "cls")):
    try:
        run(opt, label, read)
    except Exception:
        traceback.print_exc()
