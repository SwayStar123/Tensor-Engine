"""Shared harness for the F200-D11 repros: a small model family and the README's setup sequence."""
import warnings

import torch
from torch import nn

from tensor_engine import ADAM, MSE, EngineOptimizer, derive_for, factor_branches, parameterize, trace

warnings.simplefilter("ignore")
X = torch.randn(32, 8)


def setup(build, traced, width=64, check_only=False):
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    model, scale = build(width), {"width": width}
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation))
    traced.init_(model, rules, scale)
    groups = traced.param_groups(model, rules, scale, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                                 optimizer=ADAM, reference={"width": 8})
    return model, EngineOptimizer(groups), derivation, rules


def ops(traced):
    return sorted({op.kind for op in traced.graph.ops}) if hasattr(traced.graph, "ops") else str(traced.graph)


def attempt(label, fn):
    try:
        out = fn()
        print(f"[{label}] ACCEPTED -> {out if isinstance(out, str) else type(out).__name__}")
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"[{label}] REFUSED {type(exc).__name__}: {str(exc)[:300]}")
