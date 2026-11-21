"""A release model's listed grad / param conformance misses against the derivation's INIT gradient reading: how many
measured slopes the init exponent explains (within SMALL_SIZES) where the training one, which the check compares, does
not.

    python init_scale.py MODEL
"""
import re
import sys
from collections import Counter
from dataclasses import replace

from experiments.release_models import release
from tensor_engine.assumptions import GradientScale
from tensor_engine.provenance import scoped, zero_set
from tensor_engine.solve import evaluate_resolved
from tensor_engine.validate import SMALL_SIZES, engine_slope
from tests.known_misses import MISSES

model = sys.argv[1]
r = release(model, cpu=True)
d = r.derivation
with scoped(zero_set(d)):
    init = evaluate_resolved(r.traced.graph, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT),
                             d.evaluated_factors)
ratios = {"width": (1, 4, 16), "depth": (2, 4, 8), "experts": (1, 2, 4)}
counts, left = Counter(), []
for miss in MISSES:
    found = re.search(r"slope ([+-][\d.]+) se [\d.]+ against ([+-][\d.]+)", miss.measured)
    if miss.model != model or miss.group != "release conformance" or not found:
        continue
    axis, quantity, name = miss.key
    measured, against = map(float, found.groups())
    if quantity == "delta":
        counts["delta rows (a step's change: not a gradient reading)"] += 1
        continue
    m = init.grad.get(name) if quantity == "grad" else r.rules[name].multiplier + init.params[name].grad
    at_init = engine_slope(m, axis, ratios[axis])
    if abs(measured - at_init) <= SMALL_SIZES < abs(measured - against):
        counts[f"{quantity}: explained by the init reading"] += 1
    else:
        counts[f"{quantity}: not explained by the init reading"] += 1
        left.append((miss.key, miss.measured, f"init {at_init:+.2f}"))
print(model, dict(counts))
for row in left:
    print("  ", *row)
