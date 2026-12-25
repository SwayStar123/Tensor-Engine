"""F3: a draw from a generator the forward reseeds is one fixed table; the graph reads a fresh draw per call."""
import warnings; warnings.filterwarnings("ignore")
import torch, torch.nn as nn
from tensor_engine import trace, MSE
x = torch.randn(32, 8)
class M(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        h = torch.tanh(self.fc1(x))
        noise = torch.randn(h.shape, generator=torch.Generator().manual_seed(0))   # the same values every call
        return self.head(h + noise)
traced = trace(M, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
inputs = sorted(t.name for t in traced.graph.tensors.values() if t.producer is None)
print("got     : accepted; graph inputs =", inputs, "| generated_inputs =", dict(traced.generated_inputs))
m = M(8)
print("module  : two calls equal =", torch.equal(m(x), m(x)), "(a fixed offset table, coupled across examples and steps)")
print("expected: refusal (generator= is unread), or the draw read as a fixed table")
