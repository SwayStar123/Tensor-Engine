"""Also: h[:, [0, 0]] selects one position twice; differencing the two copies is exactly zero."""
import torch
from torch import nn

from tensor_engine import ADAM, SGD, lint, trace
from common import show


class Twice(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):                  # x: batch x positions x features
        h = torch.tanh(self.inp(x))[:, [0, 0]]
        return self.head(h[:, 0] - h[:, 1])


x = torch.randn(16, 4, 8)
m = Twice(32)
m(x).square().mean().backward()
print("executed gradient: inp", float(m.inp.weight.grad.abs().max()), "head", float(m.head.weight.grad.abs().max()))
try:
    traced = trace(Twice, lambda m: (x,), (32, 64), {"x": "BTF"})
except Exception as e:
    print("trace refused:", type(e).__name__, str(e)[:600])
    raise SystemExit
for opt in (SGD, ADAM):
    print("==", opt.name)
    try:
        derivation, rules = show(traced, opt, stated=("",))
        print("  issues:", [str(i)[:200] for i in derivation.issues])
        print("  lint:", [str(f)[:200] for f in lint(traced, opt)])
    except Exception as e:
        print("  derive refused:", type(e).__name__, str(e)[:600])
