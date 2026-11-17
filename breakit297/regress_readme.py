import sys
import tensor_engine
print(tensor_engine.__file__)
import torch
from torch import nn
from tensor_engine import ADAM, EngineOptimizer, derive_for, format_table, parameterize, trace

class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

example = lambda model: (torch.randn(2, 8),)
traced = trace(MLP, example, widths=(4, 8), layouts={"x": "BF"})
derivation = derive_for(traced.graph, ADAM)
rules = parameterize(derivation, ADAM)
print(format_table(rules))                      # init std, multiplier, lr, eps, wd, betas per parameter
for assumption in derivation.stated:            # what the coefficients rest on
    print(f"{assumption.name}: {assumption.statement}")

model, scale = MLP(64), {"width": 64}           # the target, built at its scale
traced.init_(model, rules, scale)
traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
optimizer = EngineOptimizer(traced.param_groups(model, rules, scale, base_lr=3e-3, base_eps=1e-8,
                                                base_betas=(0.9, 0.99), optimizer=ADAM))
x, y = torch.randn(32, 8), torch.randn(32, 2)
for _ in range(3):
    optimizer.zero_grad()
    (model(x) - y).square().mean().backward()
    optimizer.step()

import json
from tensor_engine import export_rules

rule_document = export_rules(derivation, rules, optimizer=ADAM, base_sizes=traced.bases,
                             include_provenance=True)
json.dumps(rule_document)  # versioned, JSON-safe coefficients for another trainer

from tensor_engine import ADAM, Graph, derive_for, format_table, parameterize

graph = Graph()
d_in, width, d_out = graph.dim("in"), graph.dim("hidden", width=1), graph.dim("out")
hidden = graph.act(graph.linear(graph.input("x", d_in), width, "W_in"), "relu")
hidden = graph.act(graph.linear(hidden, width, "W_h"), "relu")
graph.loss(graph.linear(hidden, d_out, "W_out"))
print(format_table(parameterize(derive_for(graph, ADAM), ADAM)))

from tensor_engine import validate

model = MLP(16)
scale = {"width": 16}
traced.init_(model, rules, scale)
groups = traced.param_groups(model, rules, scale, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                             base_weight_decay=0.01)
traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
optimizer = torch.optim.AdamW(groups)
checks = validate.module_conformance(
    MLP, example, traced, derivation, rules, ADAM,
    ratios=(4, 8, 16), seeds=60, device="cpu",
)
failures = [f for axis_checks in checks.values() for f in validate.off(axis_checks, validate.SMALL_SIZES)]
assert not failures, "\n".join(failures)

from tensor_engine import limit_reference

reference = limit_reference(derive_for(graph, ADAM), {"in": 8, "hidden": 16, "out": 8}, lr=0.02,
                            steps=1, robust=0, virtual=32, sample=128)
assert reference.applicable and not reference.real

train_x, train_y = torch.randn(8, 8), torch.randn(8, 2)
base_weight_decay = 0.01

def fit(width, base_lr):
    torch.manual_seed(0)  # every candidate starts from the same initialization
    candidate = MLP(width)
    traced.init_(candidate, rules, {"width": width})
    groups = traced.param_groups(candidate, rules, {"width": width}, base_lr=base_lr, base_eps=1e-8,
                                 base_betas=(0.9, 0.99), base_weight_decay=base_weight_decay)
    traced.apply_multipliers(candidate, rules, {"width": width}, factors=derivation.factors)
    candidate_optimizer = torch.optim.AdamW(groups)
    for _ in range(3):
        candidate_optimizer.zero_grad()
        loss = (candidate(train_x) - train_y).square().mean()
        loss.backward()
        candidate_optimizer.step()
    with torch.no_grad():
        objective = (candidate(train_x) - train_y).square().mean()
    return float(objective), candidate

# Tune only O(1) constants on the proxy.
base_lrs = (1e-3, 3e-3)
selected_base_lr = min(base_lrs, key=lambda lr: fit(8, lr)[0])
# Reuse that constant; the engine changes every width-dependent coefficient.
target_loss, target = fit(16, selected_base_lr)
assert target_loss >= 0

from tensor_engine import lint

for finding in lint(traced, ADAM):
    print(finding)   # e.g. [dead] txt.weight: never reaches the loss (all of it): reshape 'getitem'@0 reads only ...

from tensor_engine import PRESETS, EngineOptimizer, derive_for

geometry = PRESETS["hyperp"]
rules = parameterize(derive_for(traced.graph, geometry.optimizer), geometry.optimizer, geometry.gauge)
groups = traced.param_groups(model, rules, scale, base_lr=1.0, base_eps=1e-8, base_betas=(0.9, 0.99),
                             optimizer=geometry.optimizer)
opt = EngineOptimizer(groups)
