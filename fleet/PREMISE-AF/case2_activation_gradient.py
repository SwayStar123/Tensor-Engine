"""(2) Activation premises the graph refutes. (a) relu(-relu(a(x))) is identically zero with zero derivative, beside a
live tanh branch: a has exactly zero gradient but its rules rest on the stated activation gradient independence.
(b) bounded_decay(tanh(a(x)) - 25): the gate's input lies in [-26, -24], on the gate's cap."""
import sys
import torch
from torch import nn
from tensor_engine import ADAM, MSE, Graph, trace
from tensor_engine.activations import bounded_decay
from tensor_engine.primitives import of
from tensor_engine.primitives.base import entry_ceiling, entry_floor
from common import grads, report


class Dead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(8, width, bias=False)
        self.b = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.relu(-torch.relu(self.a(x))) + torch.tanh(self.b(x)))


class Gate(Dead):
    def forward(self, x):
        return self.head(bounded_decay(torch.tanh(self.a(x)) - 25) * torch.tanh(self.b(x)))


def ranges(graph):
    for op in graph.ops:
        print(f"  {op.kind:8} {op.output.name:14} entry_floor={entry_floor(op.output)} "
              f"entry_ceiling={entry_ceiling(op.output)} value_bounds={of(op).value_bounds(op)}")


torch.manual_seed(0)
x = torch.randn(32, 8)
for cls in (Dead, Gate):
    print(f"=== {cls.__name__}")
    for w in (16, 256):
        print(f"width {w} max|grad|:", grads(cls(w).double(), x.double()))
    traced = trace(cls, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    print("ops:", [(o.kind, o.attrs.get("fn"), o.output.name, [t.name for t in o.inputs]) for o in traced.graph.ops])
    print("the engine's own range analysis:")
    ranges(traced.graph)
    report(traced, ADAM, names=["a.weight"], show=sys.argv[1:] or (
        "activation gradient independence", "attained gate gradient", "attained gate change",
        "symmetric activation input"))
