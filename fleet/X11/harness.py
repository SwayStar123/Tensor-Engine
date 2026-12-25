"""Shared repro harness: trace a model at widths (4, 8), derive, print the N-Z premises the engine states."""
import sys
import warnings

import torch
from torch import nn

from tensor_engine import ADAM, LION, MSE, SGD, derive_for, parameterize, trace

warnings.simplefilter("ignore")
torch.manual_seed(0)
X = torch.randn(32, 8)


def run(model, optimizer=ADAM, watch=(), full=False):
    """Print whether each ``watch`` premise is stated, with where; ``full`` lists every N-Z premise stated."""
    try:
        traced = trace(model, lambda m: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
        derivation = derive_for(traced.graph, optimizer)
    except Exception as error:
        print(f"{model.__name__}: REFUSED {type(error).__name__}: {str(error)[:400]}")
        return None
    stated = {s.name: s for s in derivation.stated}
    family = {s.family: s for s in derivation.stated if s.family}
    for name in watch:
        hit = stated.get(name) or family.get(name) or next((s for n, s in stated.items() if n.startswith(name)), None)
        print(f"{model.__name__}: {name!r}: " + (f"STATED at={hit.at} reasons={hit.reasons}" if hit else "not stated"))
    for item in derivation.decided:
        if any(name in item.name or name in item.reason for name in watch):
            print(f"  decided {item.outcome}: {item.name}: {item.reason[:300]}")
    for item in sorted(getattr(derivation, "refuted_premises", ())):
        print("  refuted:", item)
    if "verified core unavailable" in stated:
        print("  NOTE: verified core unavailable")
    if full:
        print(sorted(n for n in stated if n[0].lower() >= "n"))
    try:
        rules = parameterize(derivation, optimizer)
        for issue in getattr(derivation, "issues", ()) or ():
            print("  issue:", issue)
    except Exception as error:
        print(f"  parameterize REFUSED {type(error).__name__}: {str(error)[:300]}")
    return derivation


def mlp(body, extra=None):
    """An MLP fc1 -> body(self, h) -> head; ``extra(self, width)`` adds modules."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1 = nn.Linear(8, width, bias=False)
            self.fc2 = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)
            if extra:
                extra(self, width)

        def forward(self, x):
            return self.head(body(self, self.fc1(x)))
    return Model
