"""F1: a small random parameter with a non-zero mean is read as a zero-mean draw and redrawn zero-mean by init_."""
from common import *


class Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        self.gate = nn.Parameter(torch.rand(2) + 0.5)        # U[0.5, 1.5): positive, mean 1, std 0.29

    def forward(self, x):
        return self.head(torch.tanh(self.fc1(x))) * self.gate


traced, rules = run(Gate)
model = Gate(16)
stated = traced.init_(model, rules, {"width": 16})
print("got     : base_init", traced.base_init["gate"], "-> after init_", model.gate.data.tolist())
print("expected: kind 'rescaled' (kept), entries in [0.5, 1.5); or a refusal")
print("stated  :", [(s.name, s.at) for s in stated])

from tensor_engine.init_law import _zero_mean_ratio_bound
print("F-test bound by numel (detects only mean/std > sqrt((bound-1)/2)):")
for n in (2, 8, 16, 64, 256):
    bound = _zero_mean_ratio_bound(n)
    print(f"  numel {n:4d}: bound {bound:10.3g}, undetected mean/std up to {((bound - 1) / 2) ** .5:8.3g}")
