"""(4) exp(u) * exp(-u) is identically 1: fc has zero gradient and the product never changes, yet the product's change
rule reads each term attained under the stated "change terms not anticorrelated" and fc gets lr/eps rules."""
import torch
from torch import nn
from tensor_engine import ADAM, MSE, trace
from common import grads, report


class M(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        u = torch.tanh(self.fc(x))
        return self.head(torch.exp(u) * torch.exp(-u))


torch.manual_seed(0)
x = torch.randn(32, 8, dtype=torch.float64)
for w in (16, 256):
    m = M(w).double()
    u = torch.tanh(m.fc(x))
    print(f"width {w} max|exp(u) exp(-u) - 1| = {float((torch.exp(u) * torch.exp(-u) - 1).abs().max()):.3g}",
          "max|grad|:", grads(m, x))
traced = trace(M, lambda m: (x.float(),), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
print("ops:", [(o.kind, o.attrs.get("fn"), o.output.name, [t.name for t in o.inputs]) for o in traced.graph.ops])
d, rules = report(traced, ADAM, names=["fc.weight"], show=("change terms not anticorrelated", "correlated operands"))
print("delta[mul] =", d.delta.get("mul"), " forward[mul] =", d.forward.get("mul"), " grad[tanh] =", d.grad.get("tanh"))
