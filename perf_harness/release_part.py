"""One release-conformance part (#384's tests/test_release_checks._conformance, one axis): pickled checks, wall, peak RSS.
usage: python release_part.py MODEL AXIS OUT.pkl [SEEDS]"""
import os
import pickle
import resource
import sys
import threading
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


def _tree_pss() -> int:
    """kB of proportional set size of this process and its descendants (forked workers share pages)."""
    pids, total = [os.getpid()], 0
    while pids:
        pid = pids.pop()
        try:
            for task in os.listdir(f"/proc/{pid}/task"):
                pids += [int(c) for c in open(f"/proc/{pid}/task/{task}/children").read().split()]
            total += next(int(line.split()[1]) for line in open(f"/proc/{pid}/smaps_rollup") if line.startswith("Pss:"))
        except (OSError, StopIteration):
            pass
    return total


PEAK = [0]


def _sample():
    while True:
        PEAK[0] = max(PEAK[0], _tree_pss())
        time.sleep(2)


threading.Thread(target=_sample, daemon=True).start()


def _timed(module, name):
    """Print each call's wall time of ``module.name`` (a phase of module_conformance)."""
    import functools
    f = getattr(module, name, None)
    if f is None:
        return

    @functools.wraps(f)
    def run(*args, **kwargs):
        t = time.time()
        try:
            return f(*args, **kwargs)
        finally:
            print(f"PHASE {name} {time.time() - t:.1f}s", flush=True)
    setattr(module, name, run)


import tensor_engine.validate as _V
_fits = _V._forks_fitting


def _logged_fits():
    n = _fits()
    available = open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]
    resident = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 1024
    print(f"FORKS fitting {n} (MemAvailable {available} kB, resident {resident} kB)", flush=True)
    return n


_V._forks_fitting = _logged_fits
INPUT_SEED = 1 << 40    # common inputs: each seed's example draws from seed INPUT_SEED + seed, apart from its init's


if os.environ.get("COMMON_INPUTS") == "1":     # the example drawn alike at every ratio: a seed's own stream
    import torch
    _initialised = _V._initialised

    def _common(model, example, *args, **kwargs):
        seed = torch.initial_seed()     # the measured unit's `torch.manual_seed(seed)`

        def drawn(m):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(INPUT_SEED + seed)
                return example(m)
        return _initialised(model, drawn, *args, **kwargs)
    _V._initialised = _common
if os.environ.get("DUMP_SEEDS"):        # per-seed values of every row, for the variance studies
    _fitted = _V._checks

    def _dumping(graph, d, rules, axis, ratios, data, gradient_scale, executed, **kwargs):
        with open(os.environ["DUMP_SEEDS"], "wb") as dump:
            pickle.dump({"axis": axis, "ratios": tuple(ratios), "x": executed.x, "varying": executed.varying,
                         "data": {r: dict(v) for r, v in data.items()}}, dump)
        return _fitted(graph, d, rules, axis, ratios, data, gradient_scale, executed, **kwargs)
    _V._checks = _dumping
for _name in ("_module_measure", "_checks", "_own_rows", "_eps_checks", "aligned_rows", "_update_checks",
              "damped_bounds", "first_step_reading", "held_reading", "gradient_reading", "bounds"):
    _timed(_V, _name)
model, axis, out = sys.argv[1:4]
seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 48
first_seed = int(os.environ.get("FIRST_SEED", "0"))
if os.environ.get("RESUME_TAG"):        # finished calls stored (disk and R2) and replayed after a restart
    from perf_harness.resume import Resume
    resume = Resume(os.environ["RESUME_TAG"], f"{model.replace(' ', '_')}__{axis}")
    resume.wrap(_V, "own_bounded", lambda a, k: a[1], by_row=True)
start = time.time()
r = release(model, cpu=True)
print("release built", round(time.time() - start, 1), "s", flush=True)
result = module_conformance(r.build, r.example, r.traced, r.derivation, r.rules, ADAM, ratios=_ratios(r.traced),
                            seeds=seeds, first_seed=first_seed, gradient_scale=GradientScale.INIT, axes=(axis,))
checks = {(a, c.quantity, c.name): c for a, cs in result.items() for c in cs}
wall = time.time() - start
with open(out, "wb") as f:
    pickle.dump(checks, f)
print(f"PART {model} {axis} seeds={seeds} first_seed={first_seed} common_inputs={os.environ.get('COMMON_INPUTS') == '1'} checks={len(checks)} wall={wall:.1f}s "
      f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f}GB "
      f"children_peak_rss={resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6:.2f}GB "
      f"peak_tree_pss={PEAK[0] / 1e6:.2f}GB", flush=True)
