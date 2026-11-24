"""Probe: which spellings of Mamba-2's per-head decay exp(dt A) trace (dt = softplus(W u + dt_bias), A = -exp(A_log),
u an RMSNorm output). Prints one line per variant; exploration only (repro_* files hold the refusals)."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, derive_for, trace

HEADDIM = 8
VARIANTS = {
    "exp(softplus(s+b) * -exp(A_log))": lambda s, b, a: torch.exp(F.softplus(s + b) * -torch.exp(a)),
    "exp(-softplus(s))": lambda s, b, a: torch.exp(-F.softplus(s)),
    "sigmoid(-(s+b))": lambda s, b, a: torch.sigmoid(-(s + b)),
    "exp(sigmoid(s+b) * -exp(A_log))": lambda s, b, a: torch.exp(torch.sigmoid(s + b) * -torch.exp(a)),
    "sigmoid(-(s+b)) ** exp(A_log)": lambda s, b, a: torch.sigmoid(-(s + b)) ** torch.exp(a),
    "exp(logsigmoid(-(s+b)) * exp(A_log))": lambda s, b, a: torch.exp(F.logsigmoid(-(s + b)) * torch.exp(a)),
    "exp(log(sigmoid(-(s+b))) * exp(A_log))": lambda s, b, a: torch.exp(torch.log(torch.sigmoid(-(s + b))) * torch.exp(a)),
    "exp(-exp(A_log) * softplus(s+b)) as exp(-exp(A_log + log(softplus)))":
        lambda s, b, a: torch.exp(-torch.exp(a + torch.log(F.softplus(s + b)))),
}


DECAY = []


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.heads = width // HEADDIM
        self.inp = nn.Linear(3, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.dt_proj = nn.Linear(width, self.heads, bias=False)
        self.dt_bias = nn.Parameter(torch.full((self.heads,), -2.0))
        self.A_log = nn.Parameter(torch.full((self.heads,), math.log(4.0)))
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.norm(self.inp(x))
        d = DECAY[0](self.dt_proj(h), self.dt_bias, self.A_log)
        y = h.reshape(h.shape[0], h.shape[1], self.heads, HEADDIM) * d.unsqueeze(-1)
        return self.out(y.reshape(h.shape[0], h.shape[1], self.heads * HEADDIM))


for name, decay in VARIANTS.items():
    DECAY[:] = [decay]
    try:
        traced = trace(Model, lambda m: (torch.randn(2, 4, 3),), None, {"x": "BTF"},
                       axes={"width": (32, 64)})
        derive_for(traced.graph, ADAM)
        print("OK     ", name, flush=True)
    except Exception as error:
        print("REFUSED", name, "|", type(error).__name__, " ".join(str(error).split())[:700], flush=True)
