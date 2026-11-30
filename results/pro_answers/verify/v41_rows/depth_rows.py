"""DeepSeek-V4.1 (CPU release sizes) depth conformance rows as the release check measures them, raw per-seed data kept.

    python depth_rows.py SEEDS OUT.pkl [RATIO ...]
"""
import pickle
import sys

from experiments.release_models import release
from tensor_engine.assumptions import GradientScale
from tensor_engine.calculus import ADAM
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import BASE_EPS
from tensor_engine.validate import _checks, _module_measure

seeds, out = int(sys.argv[1]), sys.argv[2]
ratios = tuple(float(x) for x in sys.argv[3:]) or (2.0, 4.0, 8.0)
r = release("deepseek_v41", cpu=True)
t, d = r.traced, r.derivation
axis = "depth"
stack_sizes = {a: 2 for a in set(t.stacks.values())}
data, executed = _module_measure(r.build, r.example, t, d, r.rules, ADAM, axis, ratios, base_lr=1e-3, base_eps=BASE_EPS,
                                 base_betas=DEFAULT_BETAS, seeds=seeds, first_seed=0, steps=1, device="cpu",
                                 stack_sizes=stack_sizes, init_law="gaussian")
checks = _checks(d.graph, d, r.rules, axis, ratios, data, GradientScale.INIT, executed, step=1)
pickle.dump({"ratios": ratios, "data": data}, open(out, "wb"))
for c in checks:
    if "sinkhorn" in c.name or ".hc." in c.name:
        print(c.quantity, c.name, f"engine {c.engine:+.2f} measured {c.measured:+.3f} se {c.se:.3f}",
              "bound", c.bound, "floor", c.floor, "undet", c.undetermined, "uncal", c.uncalibrated)
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, n_tests

level = ERROR_RATE / (3 * n_tests(checks))      # the release check splits over its three axes' rows
for c in checks:
    if c.quantity != "delta" and ("sinkhorn" in c.name or "_pre" in c.name):
        print("GATE", c.quantity, c.name, c.failure(SMALL_SIZES, level), "| needs", c.seeds_needed(SMALL_SIZES, level))
