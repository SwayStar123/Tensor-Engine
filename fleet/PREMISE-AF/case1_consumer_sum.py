"""(1) z = h + (1 - h) is the constant 1: lin1 has exactly zero gradient, yet it gets lr/eps rules resting on the
stated consumer-sum noncancellation."""
import torch
from torch import nn
from tensor_engine import ADAM, MSE, trace
from common import grads, report


class M(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin1 = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = torch.tanh(self.lin1(x))
        return self.head(h + (1 - h))


torch.manual_seed(0)
x = torch.randn(32, 8)
for w in (16, 256):
    print(f"width {w} max|grad|:", grads(M(w), x))
traced = trace(M, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
print([(o.kind, o.output.name, [t.name for t in o.inputs]) for o in traced.graph.ops])
report(traced, ADAM, names=["lin1.weight"], show=("consumer-sum noncancellation",))
