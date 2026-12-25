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

t32 = trace(FloorNorm, ex, **kw)
with torch.autocast("cpu", dtype=torch.bfloat16):
    tbf = attempt("C1 trace FloorNorm under bf16 autocast", lambda: trace(FloorNorm, ex, **kw))
tab = lambda t: te.format_table(parameterize(derive_for(t.graph, ADAM), ADAM)).split("\n+")[0]
print("f32 table\n" + tab(t32))
if tbf: print("bf16-autocast table\n" + tab(tbf))
def c2():
    model, opt, d, _ = setup(FloorNorm, t32, 64)
    stated = [s.statement for s in d.stated if "eps-free branch" in s.name]
    h = model.fc1(X) * 0.01
    with torch.autocast("cpu", dtype=torch.bfloat16):
        outb = model.norm(model.fc1(X) * 0.01)
        loss = model(X).float().square().mean()
    opt.zero_grad(); loss.backward(); opt.step()
    return (f"stated: {stated[0][:150]}... | executed: moment {h.square().mean():.3g} vs bf16 eps 0.0078 -> norm out rms "
            f"{outb.float().square().mean().sqrt():.3g} (f32: {model.norm(h).square().mean().sqrt():.3g}); step taken, no refusal")
attempt("C2 f32 trace+setup, bf16 autocast step on a floor-flipping norm", c2)

# D: BatchNorm mode flip after setup
class BNNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.bn = nn.BatchNorm1d(width)
        self.fc2 = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        return self.fc2(torch.relu(self.bn(self.fc1(x))))
tbn = trace(BNNet, ex, **kw)
tbe = attempt("D0 trace BN eval builds", lambda: trace(lambda w: BNNet(w).eval(), ex, **kw))
print("BN train kinds", [o.kind for o in tbn.graph.ops], "held", tbn.held_modes)
if tbe:
    print("BN eval kinds", [o.kind for o in tbe.graph.ops], "held", tbe.held_modes)
    print("train table\n" + tab(tbn)); print("eval table\n" + tab(tbe))
attempt("D1 train-trace, eval target at setup", lambda: type(setup(lambda w: BNNet(w).eval(), tbn)[0]).__name__)
def d2():
    model, opt, _, _ = setup(BNNet, tbn)
    model.eval()
    opt.zero_grad(); model(X).square().mean().backward(); opt.step()
    return "eval-mode (running statistics) step taken on a batch-statistics graph, no refusal"
attempt("D2 train-trace+setup, then eval() step (frozen-BN finetune)", d2)
