"""Consequence of the grouped dilated-conv coverage claim: a parameter whose only entries sit at positions no window
reads has exactly zero gradient; does the engine say so, or hand it coefficients as a live parameter?"""
import sys
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MSE, derive_for, format_table, parameterize, trace
from tensor_engine.index_maps import reads

warnings.simplefilter("ignore")
DILATION = int(sys.argv[1]) if len(sys.argv) > 1 else 3


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = nn.Conv2d(3, width, 1, bias=False)
        self.b = nn.Conv2d(width, width, 2, dilation=DILATION, groups=width, bias=False)

    def forward(self, x):                                   # x: (B, 3, 1, 1)
        return self.b(F.pad(self.a(x), (2, 2, 2, 2)))         # a's output sits at the centre (2, 2) of a 5 x 5 map


x = torch.randn(4, 3, 1, 1)
model = Net(4)
model(x).square().mean().backward()
print("dilation", DILATION, "| torch grad of a.weight abs-sum:", float(model.a.weight.grad.abs().sum()))
traced = trace(Net, lambda m: (x,), widths=(4, 8), layouts={"x": "BCHW"}, objective=MSE)
graph = traced.graph
found = reads(graph)[0]
for op in graph.ops:
    r = found[op.output]
    print(f"  {op.kind:10s} {op.output.name:28s} must={None if r.must is None else sorted(r.must)} "
          f"may={None if r.may is None else sorted(r.may)} unread={r.unread}")
derivation = derive_for(graph, ADAM)
print(format_table(parameterize(derivation, ADAM)))
