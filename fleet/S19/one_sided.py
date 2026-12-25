"""F200-S19: a derived upper bound's open side. `tests/test_conformance.py`'s depth run with every block parameter's
lr L^-1 (and L^-2) too slow: the stream's change is a depth-sum upper bound, open below."""
from __future__ import annotations

import sys
from fractions import Fraction

sys.path.insert(0, "fleet/S19")
from plant_sweep import ADAM, conformance, validate
from tensor_engine import Mono
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.roles import blocks
from dataclasses import replace

TRANSFORMER = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
graph = deep_transformer(modern=True)
block = {op.param.name for op in blocks(graph)["stream"].ops if op.param is not None}


def slowed(shift):
    def edit(rules):
        for name in block:
            rules[name] = replace(rules[name], lr=rules[name].lr + Mono.of(depth=shift))
        return rules
    return edit


for shift in (None, Fraction(-1), Fraction(-2), Fraction(1)):
    checks = conformance(graph, ADAM, "depth", ratios=(1, 2, 4, 8), base=TRANSFORMER, base_depth={"stream": 2},
                         batch=2, seq=8, seeds=17, **({} if shift is None else {"edit_rules": slowed(shift)}))
    failing, unresolved = validate.gate(checks, 0.25)
    one_sided = [c for c in checks if getattr(c, "bound", None) is not None]
    print(f"block lr shift {shift}: {len(failing)} failing, {len(unresolved)} unresolved, "
          f"{len(one_sided)}/{len(checks)} rows one-sided", flush=True)
    for line in failing[:6]:
        print("   FAIL", line[:170])
    for c in checks:
        if c.quantity in ("delta", "update", "own") and c.name in ("res_mlp", "res_attn", *sorted(block)[:2]):
            print("   ROW ", str(c)[:170])
