"""Runners-up, observed only (stated premises, emitted rules, derived against executed scales); not analysed further."""
import warnings

import torch
from torch import nn

from tensor_engine import ADAM, MSE, MUON, derive_for, format_table, parameterize, trace


class Net(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.a, self.b = nn.Linear(8, width, bias=False), nn.Linear(8, width, bias=False)
        self.mid = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.a(x)
        if self.kind == "relu(a(x) * b(x))":
            z = torch.relu(h * self.b(x))
        elif self.kind == "h * h (one tensor bound to both factors)":
            z = h * h
        elif self.kind == "relu(h) * h":
            z = torch.relu(h) * h
        else:
            z = torch.clamp(h, min=0.0) * torch.clamp(-h, min=0.0)
        return self.head(torch.tanh(self.mid(z)))


torch.manual_seed(0)
x = torch.randn(32, 8)
for kind, optimizer in (("relu(a(x) * b(x))", ADAM), ("h * h (one tensor bound to both factors)", ADAM),
                        ("relu(h) * h", MUON), ("clamp(h, 0) * clamp(-h, 0)", ADAM)):
    print(f"== {kind}, {'MUON' if optimizer is MUON else 'ADAM'}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = trace(lambda width: Net(width, kind), lambda model: (x,), widths=(4, 8), layouts={"x": "BF"},
                           objective=MSE)
            derivation = derive_for(traced.graph, optimizer)
            rules = parameterize(derivation, optimizer)
    except Exception as error:
        print("refused:", type(error).__name__, str(error)[:500])
        continue
    print(format_table(rules).split("\n+")[0])
    print("refused rules:", sorted(n for n, r in rules.items() if r.refused),
          "| refuted:", sorted(derivation.refuted_premises))
    print("stated:", sorted(s.name for s in derivation.stated))
    print("derived forward:", {n: str(derivation.forward[n]) for n, t in traced.graph.tensors.items()
                               if t.producer is not None and n in derivation.forward})
