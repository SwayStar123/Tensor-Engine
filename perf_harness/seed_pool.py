"""A seed pool for the variance and calibration studies: one release part's measurement (module_conformance up to
`_checks`) in blocks of seeds, each block's per-seed rows (with the fit's x and pooled keys) pickled and put in R2 at
perf-ae65z5/TAG/pool/; a block already there is skipped (resumable).
usage: python seed_pool.py MODEL AXIS DESIGN(baseline|common) FIRST_SEED SEEDS BLOCK TAG"""
import os
import pickle
import resource
import subprocess
import sys
import time

import tensor_engine.validate as V
from experiments.release_models import release
from perf_harness.designs import common_inputs
from tensor_engine import ADAM
from tensor_engine.assumptions import GradientScale
from tensor_engine.validate import STACK_RATIOS


def _ratios(traced):        # as release_part's
    stacks = set(traced.stacks.values())
    return {axis: (1, 4, 16) if axis == "width" else STACK_RATIOS if axis in stacks else (1, 2, 4)
            for axis in traced.build_axes}


class Measured(Exception):
    pass


def _stop(graph, d, rules, axis, ratios, data, gradient_scale, executed, **kwargs):
    raise Measured({"axis": axis, "ratios": tuple(ratios), "x": executed.x, "varying": executed.varying,
                    "data": {r: dict(v) for r, v in data.items()}})


def _stored(key: str) -> bool:
    listed = subprocess.run([sys.executable, "perf_harness/r2.py", "list", key], capture_output=True, text=True)
    return key in listed.stdout


model, axis, design, first, seeds, block, tag = sys.argv[1:8]
first, seeds, block = int(first), int(seeds), int(block)
if design == "common":
    common_inputs()
elif design != "baseline":
    raise SystemExit(f"unknown design {design}")
V._checks = _stop
r = None
os.makedirs("results/pool", exist_ok=True)
for start in range(first, first + seeds, block):
    name = f"{model.replace(' ', '_')}__{axis}__{design}__{start}.pkl"
    key = f"perf-ae65z5/{tag}/pool/{name}"
    if _stored(key):
        print("STORED", key, flush=True)
        continue
    r = r or release(model, cpu=True)
    t = time.time()
    try:
        V.module_conformance(r.build, r.example, r.traced, r.derivation, r.rules, ADAM, ratios=_ratios(r.traced),
                             seeds=block, first_seed=start, gradient_scale=GradientScale.INIT, axes=(axis,))
    except Measured as found:
        pool = found.args[0]
    with open(f"results/pool/{name}", "wb") as f:
        pickle.dump(pool, f)
    subprocess.run([sys.executable, "perf_harness/r2.py", "put", f"results/pool/{name}", key], check=True)
    print(f"BLOCK {model} {axis} {design} seeds {start}..{start + block - 1} wall={time.time() - t:.1f}s "
          f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f}GB", flush=True)
print("POOL DONE", flush=True)
