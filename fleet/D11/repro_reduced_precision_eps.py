import torch
from torch import nn
import torch.nn.functional as F
from common import *
import tensor_engine as te

ex = lambda m: (X.to(next(m.parameters()).dtype),)
kw = dict(widths=(4, 8), layouts={"x": "BF"}, objective=MSE)

class FloorNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.fc2 = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        return self.fc2(self.norm(self.fc1(x) * 0.01))

def branch(t):
    d = derive_for(t.graph, ADAM)
    eps = [o.attrs["eps"] for o in t.graph.ops if o.kind == "norm"]
    return eps, [(s.name, s.statement[:230]) for s in d.stated if "floored divisor" in s.name and "branch" in s.name]
with torch.autocast("cpu", dtype=torch.bfloat16):
    tbf = trace(FloorNorm, ex, **kw)
print("E1 bf16-autocast trace:", branch(tbf))
thalf = attempt("E2 trace bf16 builds", lambda: trace(lambda w: FloorNorm(w).bfloat16(), ex, **kw))
if thalf: print("E2 bf16 builds:", branch(thalf))
print("E0 f32 trace:", branch(trace(FloorNorm, ex, **kw)))
m = FloorNorm(8)
with torch.autocast("cpu", dtype=torch.bfloat16):
    h = m.fc1(X) * 0.01
    print("executed under bf16 autocast: input dtype", h.dtype, "moment", float(h.float().square().mean()), "norm out rms", float(m.norm(h).float().square().mean().sqrt()), "(floor-bound at eps 0.0078 would give", float((h.float().square().mean() / 0.0078125).sqrt()), ")")
