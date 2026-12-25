"""Shared driver: trace a builder at tiny config, derive under Adam, print the rule table or the refusal."""
import sys
import warnings
import torch
from torch import nn
from tensor_engine import ADAM, MSE, derive_for, format_table, parameterize, trace

B, T, F = 4, 6, 5


def run(name, build, T=T, widths=(4, 8), layouts=None, quiet=False, **kw):
    x = torch.randn(B, T, F)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = trace(build, lambda m: (x,), widths=widths, layouts=layouts or {"x": "BTF"}, objective=MSE, **kw)
            derivation = derive_for(traced.graph, ADAM)
            rules = parameterize(derivation, ADAM)
    except Exception as exc:
        print(f"== {name}: REFUSED {type(exc).__name__}: {str(exc)[:600]}")
        return None
    table = format_table(rules)
    if not quiet:
        print(f"== {name}: ANSWERED\n{table}")
    return traced, derivation, rules, table
