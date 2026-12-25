"""Shared helpers for the PREMISE-PZ repros: derive through the public API and print coefficients and premises."""
import re
import warnings

import torch

from tensor_engine import derive_for, parameterize


def show(traced, optimizer, names=None, stated=(), assumptions=None):
    """Derive, print every parameter's rule and the stated premises whose key contains one of ``stated``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        derivation = derive_for(traced.graph, optimizer, *(() if assumptions is None else (assumptions,)))
        rules = parameterize(derivation, optimizer)
    for w in {str(w.message)[:160] for w in caught}:
        print("  warning:", w)
    for name, rule in rules.items():
        if names is None or any(n in name for n in names):
            print(" ", name, re.sub(r", assumes=.*", ")", str(rule)))
    for s in derivation.stated:
        if any(k in s.name for k in stated):
            print("  STATED:", s.name, "| at:", getattr(s, "at", None))
            for r in getattr(s, "reasons", None) or ():
                print("     reason:", r)
    return derivation, rules


def rms(t):
    return float(t.detach().double().square().mean().sqrt())
