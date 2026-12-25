"""Case 4: a residual write that differs across blocks only through a per-layer buffer; the traced model's buffers are
identical in every block (the trace loads them all), so the writes add as L."""
import sys

import torch
from torch import nn

from tensor_engine import ADAM, Assumptions, derive_for, factor_branches, parameterize, trace
from tensor_engine.assumptions import Coherence
from tensor_engine.frontend import multiplier
from common import rms, show


def net(identical: bool, form: str):
    class Block(nn.Module):
        def __init__(self, width, k, depth):
            super().__init__()
            self.depth = depth
            self.fc = nn.Linear(width, width, bias=False)
            nn.init.zeros_(self.fc.weight)
            self.register_buffer("shift", torch.randn(width, generator=torch.Generator().manual_seed(0 if identical else k)))

        def forward(self, x, c):
            if form == "tanh(x) + b_l":          # the write reads the stream
                return x + multiplier(torch.tanh(x) + self.shift, "branch")
            if form == "b_l":
                x = x + multiplier(self.shift, "branch")
            elif form == "0 c + b_l":
                x = x + multiplier(c * 0.0 + self.shift, "branch")
            elif form == "zeros + b_l":
                x = x + multiplier(torch.zeros_like(x) + self.shift, "branch")
            elif form == "c/L + b_l":                 # the buffer dominates the write
                x = x + multiplier(c / self.depth + self.shift, "branch")
            else:
                x = x + multiplier(c + self.shift, "branch")      # differs across blocks only through the buffer
            return x + self.fc(torch.tanh(x))

    class Net(nn.Module):
        def __init__(self, width, depth):
            super().__init__()
            self.inp = nn.Linear(8, width, bias=False)
            self.blocks = nn.ModuleList(Block(width, k, depth) for k in range(depth))
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            x = self.inp(x)
            c = torch.tanh(x)
            for block in self.blocks:
                x = block(x, c)
            return self.head(x)
    return Net


POLICIES = {"default": None, "depth_tied=()": Assumptions(depth_tied=()),
            "depth_coherence=INDEPENDENT": Assumptions(depth_coherence=Coherence.INDEPENDENT),
            "depth_tied=(), depth_coherence=INDEPENDENT": Assumptions(depth_tied=(), depth_coherence=Coherence.INDEPENDENT)}
x = torch.randn(32, 8)
FORMS = ((True, "c + b_l"), (True, "c/L + b_l"), (True, "b_l"), (True, "tanh(x) + b_l"), (False, "c/L + b_l"), (True, "0 c + b_l"), (True, "zeros + b_l"))
for identical, form in FORMS if len(sys.argv) < 2 else [FORMS[int(sys.argv[1])]]:    # one process per form: markers are global
    print(f"== write {form}; buffers", "identical in every block" if identical else "drawn per block")
    Net = net(identical, form)
    try:
        traced = trace(Net, lambda m: (x,), None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    except Exception as e:
        print("  trace refused:", type(e).__name__, str(e)[:500])
        continue
    for label, assumptions in POLICIES.items():
        print(" ", label)
        try:
            derivation = derive_for(traced.graph, ADAM, *((assumptions,) if assumptions else ()))
            rules = parameterize(derivation, ADAM)
        except Exception as e:
            print("    derive refused:", type(e).__name__, str(e)[:500])
            continue
        print("    factors:", derivation.factors)
        for s in derivation.stated:
            if "buffer" in s.name or "mean zero" in s.name:
                print("    STATED:", s.name, "| at:", getattr(s, "at", None))
        print("    forward:", {t: str(s) for t, s in derivation.forward.items()})
        for depth in (4, 16, 64, 256):
            scale = {"width": 256, "depth": depth}
            model = Net(**scale)
            torch.manual_seed(1)
            try:
                traced.set_multipliers(derivation.factors, scale, factor_branches(derivation))
                traced.apply_multipliers(model, rules, scale, factors=derivation.factors,
                                         branches=factor_branches(derivation))
                traced.init_(model, rules, scale)
            except Exception as e:
                print("    setup refused:", type(e).__name__, str(e)[:300])
                break
            with torch.no_grad():
                h = model.inp(torch.randn(64, 8))
                start = rms(h)
                c = torch.tanh(h)
                for block in model.blocks:
                    h = block(h, c)
            print(f"    executed depth {depth}: stream rms {start:.3f} -> {rms(h):.3f}")
