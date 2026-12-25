"""Shared probe harness: trace a builder, derive under ADAM, print the init the engine read and the init it would apply."""
import math
import warnings

import torch
from torch import nn

from tensor_engine import ADAM, MSE, derive_for, factor_branches, parameterize, trace

warnings.filterwarnings("ignore")
X = torch.randn(32, 8)


def run(build, target=64, widths=(4, 8), example=None, layouts=None, apply=True, **kw):
    """Returns (traced, rules, derivation, model after engine setup) or prints the refusal."""
    example = example or (lambda m: (X,))
    try:
        traced = trace(build, example, widths=widths, layouts=layouts or {"x": "BF"}, objective=MSE, **kw)
        d = derive_for(traced.graph, ADAM)
        rules = parameterize(d, ADAM)
        print("  base_init:", {k: (a, round(b, 5)) for k, (a, b) in traced.base_init.items()})
        print("  rule init:", {k: str(r.init_std) for k, r in rules.items()})
        print("  stated   :", sorted({s.name for s in d.stated}))
        model = build(target)
        scale = {"width": target}
        if apply:
            traced.apply_multipliers(model, rules, scale, factors=d.factors, branches=factor_branches(d))
            print("  plan     :", [(n, k, v if not isinstance(v, float) else round(v, 5))
                                   for n, k, v in traced.init_plan(model, rules, scale)])
            out = traced.init_(model, rules, scale)
            print("  init_ stated:", [s.name for s in out])
        return traced, rules, d, model
    except Exception as e:  # the refusal is the observation
        print(f"  REFUSED {type(e).__name__}: {str(e)[:400]}")
        return None
