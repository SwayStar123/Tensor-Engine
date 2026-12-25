"""F1: a forward that branches on plain Python state it mutates."""
import warnings; warnings.filterwarnings("ignore")
import torch, torch.nn as nn
from tensor_engine import trace, MSE, derive_for, parameterize, ADAM, factor_branches
x = torch.randn(32, 8)
class M(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        self.calls = 0                      # plain attribute, not a buffer
    def forward(self, x):
        self.calls += 1
        h = torch.tanh(self.fc1(x))
        if self.calls > 200:                # e.g. a warm-up switch
            h = h * 0.0                     # fc1 is dead from here on
        return self.head(torch.tanh(self.fc2(h)))
traced = trace(M, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
print("got     : trace accepted; graph ops =", [op.kind for op in traced.graph.ops])
d = derive_for(traced.graph, ADAM); rules = parameterize(d, ADAM)
model = M(64)
traced.apply_multipliers(model, rules, {"width": 64}, factors=d.factors, branches=factor_branches(d))
traced.init_(model, rules, {"width": 64})
print("got     : setup accepted; forwards run on the target so far =", model.calls)
for _ in range(201): out = model(x)
print("got     : step-201 output abs max through fc1 path:", float((model(x) - model(torch.zeros_like(x))).abs().max()))
print("expected: FrontendError (the forward changes its own forward state: the graph is one of two functions)")
