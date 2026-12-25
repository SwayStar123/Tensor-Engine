"""Case 1: 'gradient-free slice' is stated (the detached slice 'stays at its init') while the parameter gets a weight
decay rule and `EngineOptimizer.step` decays the whole tensor, the forward-read detached slice included."""
import warnings

import torch
from torch import nn

from tensor_engine import ADAM, MSE, EngineOptimizer, derive_for, format_stated, format_table, parameterize, trace


class Fused(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(8, width, bias=False)
        self.fused = nn.Linear(width, 2 * width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = torch.tanh(self.inp(x))
        a, b = self.fused(h).chunk(2, dim=-1)
        return self.head(torch.tanh(a) + torch.tanh(b.detach()))


torch.manual_seed(0)
x, y = torch.randn(32, 8), torch.randn(32, 2)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    traced = trace(Fused, lambda model: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
print("warnings:", sorted({type(w.message).__name__ for w in caught}))
print(format_table(rules))
stated = [s for s in derivation.stated if s.name == "gradient-free slice"]
print(format_stated(stated))
assert stated, "premise not stated"

width = 64
model, scale = Fused(width), {"width": width}
traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
traced.init_(model, rules, scale)
groups = traced.param_groups(model, rules, scale, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                             optimizer=ADAM, reference={"width": 8}, base_weight_decay=0.1)
fused = next(g for g in groups if any(p is model.fused.weight for p in g["params"]))
print("fused group: lr", fused["lr"], "weight_decay", fused["weight_decay"])
optimizer = EngineOptimizer(groups)
frozen = model.fused.weight.detach()[width:].clone()        # the rows only `b.detach()` reads
steps = 200
for _ in range(steps):
    optimizer.zero_grad()
    (model(x) - y).square().mean().backward()
    assert model.fused.weight.grad[width:].abs().max() == 0
    optimizer.step()
now = model.fused.weight.detach()[width:]
ratio = float(now.norm() / frozen.norm())
predicted = (1 - fused["lr"] * fused["weight_decay"]) ** steps
print(f"detached slice norm ratio after {steps} steps: {ratio:.6f}; (1 - lr wd)^t = {predicted:.6f}")
print("slice stayed at init:", bool(torch.equal(now, frozen)))
