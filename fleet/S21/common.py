"""Shared harness for the S21 repros: trace a width-parameterised module with the public API."""
import warnings

import torch
from torch import nn
from tensor_engine import ADAM, MSE, derive_for, parameterize, trace

warnings.filterwarnings("ignore")
X = torch.randn(32, 8, generator=torch.Generator().manual_seed(0))


def run(build, widths=(4, 8), layouts=None, example=None, **kw):
    """Trace ``build``; returns (traced, rules) or the refusal as a string."""
    try:
        traced = trace(build, example or (lambda m: (X,)), widths=widths, layouts=layouts or {"x": "BF"},
                       objective=MSE, **kw)
        derivation = derive_for(traced.graph, ADAM)
        return traced, parameterize(derivation, ADAM)
    except Exception as error:  # the refusal is the datum
        return f"REFUSED {type(error).__name__}: {str(error)[:300]}"
