"""One release-conformance part (#384's tests/test_release_checks._conformance, one axis): pickled checks, wall, peak RSS.
usage: python release_part.py MODEL AXIS OUT.pkl [SEEDS]"""
import pickle
import resource
import sys
import time

from experiments.release_models import release
from tensor_engine import ADAM
from tensor_engine.assumptions import GradientScale
from tensor_engine.validate import STACK_RATIOS, module_conformance

WIDTH_RATIOS = (1, 4, 16)
OTHER_RATIOS = (1, 2, 4)


def _ratios(traced):
    stacks = set(traced.stacks.values())
    return {axis: WIDTH_RATIOS if axis == "width" else STACK_RATIOS if axis in stacks else OTHER_RATIOS
            for axis in traced.build_axes}


model, axis, out = sys.argv[1:4]
seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 48
start = time.time()
r = release(model, cpu=True)
print("release built", round(time.time() - start, 1), "s", flush=True)
result = module_conformance(r.build, r.example, r.traced, r.derivation, r.rules, ADAM, ratios=_ratios(r.traced),
                            seeds=seeds, first_seed=0, gradient_scale=GradientScale.INIT, axes=(axis,))
checks = {(a, c.quantity, c.name): c for a, cs in result.items() for c in cs}
wall = time.time() - start
with open(out, "wb") as f:
    pickle.dump(checks, f)
print(f"PART {model} {axis} seeds={seeds} checks={len(checks)} wall={wall:.1f}s "
      f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f}GB", flush=True)
