"""Bisect the derivation.undetermined() crash ('cannot capture final desiderata: variables absent from solver call')
on small zero-init-gate models; trace + derive_for + undetermined()."""
import torch
import torch.nn as nn

from tensor_engine import ADAM, derive_for, trace


class Gate(nn.Module):
    ZERO_OUT, SILU = False, False

    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(16, width)
        self.cond = nn.Linear(8, width)
        self.fc = nn.Linear(width, width)
        self.out = nn.Linear(width, 4)
        nn.init.zeros_(self.cond.weight)
        nn.init.zeros_(self.cond.bias)
        if self.ZERO_OUT:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x, c):
        h = self.inp(x)
        g = self.cond(nn.functional.silu(c) if self.SILU else c)
        return self.out(h + g.unsqueeze(1) * self.fc(h))


for name, attrs in (("gate", {}), ("gate_zero_out", {"ZERO_OUT": True}), ("silu_gate_zero_out",
                                                                          {"ZERO_OUT": True, "SILU": True})):
    cls = type(name, (Gate,), attrs)
    try:
        traced = trace(cls, lambda _m: (torch.randn(2, 4, 16), torch.randn(2, 8)), (32, 64), {"x": "BTF", "c": "BF"})
        d = derive_for(traced.graph, ADAM)
        print(f"== {name}: undetermined = {d.undetermined()!r}")
    except Exception as error:
        print(f"== {name}: {type(error).__name__}: {error}")
