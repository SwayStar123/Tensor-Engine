"""(d): a moment of order 0 has no crossover and no `floored divisor base branch` statement (both branches share the
exponents). Differential: every field equal on the two branches, for the norm MLP, under four optimizers."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from differential import FIELDS, GRAPHS, rules
from tensor_engine import ADAM, LION, MUON, SGD
from tensor_engine.primitives.base import floor_bound

bad = 0
for name in ("mlp", "gated", "stacked"):
    for opt in (ADAM, LION, SGD, MUON):
        (d1, r1), (d2, r2) = rules(GRAPHS[name], 0, 1.0, opt), rules(GRAPHS[name], 0, 1e-4, opt)
        bounds = [(op.output.name, floor_bound(op)) for op in d2.graph.ops if op.kind == "norm"]
        stated = {s.name for s in d1.stated} | {s.name for s in d2.stated}
        diffs = [(p, f, getattr(r1[p], f), getattr(r2[p], f)) for p in r1 for f in FIELDS
                 if getattr(r1[p], f, None) != getattr(r2[p], f, None)]
        bad += len(diffs)
        print(f"{name} {opt.name}: bf1e-4 floor_bound {bounds}; base-branch stated: "
              f"{'floored divisor base branch' in stated}; differing fields {diffs}")
print("TOTAL DIFFERING", bad)
