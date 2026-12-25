"""What the shipped engine derives along a `classes` axis for an MLP behind a CE (and MSE) head."""
import sys
import warnings

import torch
from torch import nn

from tensor_engine import ADAM, CROSS_ENTROPY, MSE, derive_for, format_stated, format_table, parameterize, trace

warnings.simplefilter("ignore")


class MLP(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, classes, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


x = torch.randn(32, 8)
for name, objective in (("CROSS_ENTROPY", CROSS_ENTROPY), ("MSE", MSE)):
    print("=====", name)
    try:
        traced = trace(MLP, lambda m: (x,), None, axes={"width": (16, 32), "classes": (4, 8)}, layouts={"x": "BF"},
                       objective=objective)
        d = derive_for(traced.graph, ADAM)
        print(format_table(parameterize(d, ADAM)))
        for t in traced.graph.tensors:
            print("grad", t.name, d.grad.get(t.name) if hasattr(d.grad, "get") else None)
        if "-v" in sys.argv:
            print(format_stated(d.stated))
    except Exception as e:
        print("REFUSED/ERROR:", type(e).__name__, str(e)[:1500])
