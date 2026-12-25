import torch
from torch import nn
from common import *
import tensor_engine as te

def norm_eps(traced):
    return [(o.kind if hasattr(o,'kind') else type(o).__name__, {k: v for k, v in o.attrs.items() if 'eps' in k}) for o in traced.graph.ops if any('eps' in k for k in o.attrs)]
def kinds(traced):
    return [getattr(o, 'kind', None) or getattr(o,'op',None) or type(o).__name__ for o in traced.graph.ops]

class DropMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.drop = nn.Dropout(0.5)
        self.fc2 = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        return self.fc2(self.drop(torch.tanh(self.fc1(x))))

ex = lambda m: (X,)
kw = dict(widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
t_train = trace(DropMLP, ex, **kw)
t_eval = trace(lambda w: DropMLP(w).eval(), ex, **kw)
print("train kinds", kinds(t_train)); print("eval kinds", kinds(t_eval))
o = t_train.graph.ops[0]; print(type(o), [a for a in dir(o) if not a.startswith('_')])
# A1: eval-traced, target in train at setup
attempt("A1 eval-trace, train target", lambda: type(setup(DropMLP, t_eval)[0]).__name__)
# A2: eval-traced, eval target at setup, then .train()
def a2():
    model, opt, d, r = setup(lambda w: DropMLP(w).eval(), t_eval)
    model.train()
    y1, y2 = model(X), model(X)
    opt.zero_grad(); model(X).square().mean().backward(); opt.step()
    return f"training={model.training}, stochastic forward={not torch.equal(y1, y2)}, step taken"
attempt("A2 eval-trace, eval setup, then train()", a2)
def a3():
    model, opt, d, r = setup(DropMLP, t_train)
    model.eval()
    opt.zero_grad(); model(X).square().mean().backward(); opt.step()
    return "eval step taken"
attempt("A3 train-trace, train setup, then eval() step", a3)
import tensor_engine
dt, de = derive_for(t_train.graph, ADAM), derive_for(t_eval.graph, ADAM)
print("train rules\n", te.format_table(parameterize(dt, ADAM)))
print("eval rules\n", te.format_table(parameterize(de, ADAM)))
print("stated train-only:", set(map(str, dt.stated)) - set(map(str, de.stated)))
