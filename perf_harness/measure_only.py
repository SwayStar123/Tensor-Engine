"""One release part's measurement only (module_conformance up to `_checks`): the measured data (every float, by ratio and
key) and the signal pickled, with the measurement's wall and peak RSS; for bitwise comparisons of measurement changes
without the own rows. usage: python measure_only.py MODEL AXIS OUT.pkl SEEDS"""
import pickle
import resource
import sys
import time

import tensor_engine.validate as V
from experiments.release_models import release
from tensor_engine import ADAM
from tensor_engine.assumptions import GradientScale
from tensor_engine.validate import STACK_RATIOS


def _ratios(traced):        # as release_part's
    stacks = set(traced.stacks.values())
    return {axis: (1, 4, 16) if axis == "width" else STACK_RATIOS if axis in stacks else (1, 2, 4)
            for axis in traced.build_axes}


class Measured(Exception):
    pass


def _stop(graph, d, rules, axis, ratios, data, *args, **kwargs):
    raise Measured(axis, ratios, data)


model, axis, out, seeds = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
r = release(model, cpu=True)
V._checks = _stop
start = time.time()
try:
    V.module_conformance(r.build, r.example, r.traced, r.derivation, r.rules, ADAM, ratios=_ratios(r.traced),
                         seeds=seeds, first_seed=0, gradient_scale=GradientScale.INIT, axes=(axis,))
except Measured as found:
    _, ratios, data = found.args
wall = time.time() - start
with open(out, "wb") as f:
    pickle.dump(data, f)
print(f"MEASURED {model} {axis} seeds={seeds} keys={len(data[ratios[0]])} wall={wall:.1f}s "
      f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f}GB", flush=True)
