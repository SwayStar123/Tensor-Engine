"""Case 1: residual write x + act(fc(x)) with act(0) != 0 (sigmoid, softplus, exp, cos), bare and with a derived
branch multiplier (`tensor_engine.multiplier`); then the executed stream at the derived factors."""
import sys

import torch
from torch import nn

from tensor_engine import ADAM, Assumptions, factor_branches, trace
from tensor_engine.assumptions import Coherence
from tensor_engine.frontend import multiplier
from common import rms, show

ACTS = {"sigmoid": torch.sigmoid, "softplus": nn.functional.softplus, "exp": torch.exp, "cos": torch.cos,
        "relu": torch.relu, "tanh": torch.tanh}


def build(act, free=False):
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(width, width, bias=False)

        def forward(self, x):
            write = act(self.fc(x))
            return x + (multiplier(write, "branch") if free else write)

    class Net(nn.Module):
        def __init__(self, width, depth):
            super().__init__()
            self.inp = nn.Linear(8, width, bias=False)
            self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            x = self.inp(x)
            for block in self.blocks:
                x = block(x)
            return self.head(x)
    return Net


POLICIES = {"default (aligned)": None, "depth_coherence=INDEPENDENT": Assumptions(depth_coherence=Coherence.INDEPENDENT)}
x = torch.randn(32, 8)
for name in sys.argv[1:] or ACTS:
    for free in (False, True):
        Net = build(ACTS[name], free)
        try:
            traced = trace(Net, lambda m: (x,), None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
        except Exception as e:
            print(f"== {name}: trace refused:", type(e).__name__, str(e)[:300])
            break
        for policy, assumptions in POLICIES.items():
            print(f"== {name}, {'derived branch multiplier' if free else 'bare'}, {policy}")
            try:
                derivation, rules = show(traced, ADAM, names=("fc",), stated=("mean zero",), assumptions=assumptions)
            except Exception as e:
                print("  derive refused:", type(e).__name__, str(e)[:400])
                continue
            print("  factors:", derivation.factors)
            print("  forward:", {t: str(s) for t, s in derivation.forward.items()})
            # executed, shipped path: multipliers and init applied by the trace at each depth
            for depth in (4, 16, 64, 256):
                torch.manual_seed(0)
                scale = {"width": 256, "depth": depth}
                model = Net(**scale)
                try:
                    traced.set_multipliers(derivation.factors, scale, factor_branches(derivation))
                    traced.apply_multipliers(model, rules, scale, factors=derivation.factors,
                                             branches=factor_branches(derivation))
                    traced.init_(model, rules, scale)
                except Exception as e:
                    print("  setup refused:", type(e).__name__, str(e)[:300])
                    break
                with torch.no_grad():
                    h = model.inp(torch.randn(64, 8))
                    start = rms(h)
                    for block in model.blocks:
                        h = block(h)
                print(f"  executed depth {depth}: stream rms {start:.3f} -> {rms(h):.3f}")
