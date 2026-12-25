import torch
from torch import nn
from common import *
import tensor_engine as te

def eps_attrs(traced):
    return [(o.kind, o.output.name if hasattr(o.output,'name') else o.output, {k: v for k, v in o.attrs.items() if 'eps' in k}) for o in traced.graph.ops if any('eps' in k for k in o.attrs)]

class RmsMLP(nn.Module):
    def __init__(self, width, eps=None):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=eps)
        self.fc2 = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        return self.fc2(self.norm(torch.tanh(self.fc1(x))))

ex = lambda m: (X.to(next(m.parameters()).dtype),)
kw = dict(widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
t32 = trace(RmsMLP, ex, **kw)
print("f32 eps attrs", eps_attrs(t32))
# what torch runs under autocast
m = RmsMLP(8)
for dt in (torch.bfloat16, torch.float16):
    with torch.autocast("cpu", dtype=dt):
        h = torch.tanh(m.fc1(X)); print(dt, "norm input dtype", h.dtype, "out dtype", m.norm(h).dtype, "(finfo eps, NOT executed: eps_measure.py)", torch.finfo(h.dtype).eps)
# B1: double builds
t64 = attempt("B1 trace double builds", lambda: trace(lambda w: RmsMLP(w).double(), ex, **kw))
if t64: print("f64 eps attrs", eps_attrs(t64))
# B2: f32 trace, double target
attempt("B2 f32 trace, double target", lambda: type(setup(lambda w: RmsMLP(w).double(), t32)[0]).__name__)
attempt("B2h f32 trace, half target", lambda: type(setup(lambda w: RmsMLP(w).half(), t32)[0]).__name__)
attempt("B2b f32 trace, bf16 target", lambda: type(setup(lambda w: RmsMLP(w).bfloat16(), t32)[0]).__name__)
# B3: trace inside autocast
def b3():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return trace(RmsMLP, ex, **kw)
tac = attempt("B3 trace under ambient bf16 autocast", b3)
if tac: print("autocast eps attrs", eps_attrs(tac))
# B4: setup under autocast
def b4():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return type(setup(RmsMLP, t32)[0]).__name__
attempt("B4 f32 trace, setup under bf16 autocast", b4)
# B5: f32 trace + setup, run under autocast
def b5():
    model, opt, d, r = setup(RmsMLP, t32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = torch.tanh(model.fc1(X))
        loss = model(X).float().square().mean()
    opt.zero_grad(); loss.backward(); opt.step()
    return f"ran; norm input dtype {h.dtype}; torch executes float32 eps there (eps_measure.py), the graph's {eps_attrs(t32)[0][2]}"
attempt("B5 f32 trace+setup, bf16 autocast step", b5)
def b6():
    model, opt, d, r = setup(RmsMLP, t32)
    model.double()
    opt.zero_grad(); model(X.double()).square().mean().backward(); opt.step()
    return f"ran in float64: executed eps {torch.finfo(torch.float64).eps}"
attempt("B6 f32 trace+setup, then .double()", b6)
