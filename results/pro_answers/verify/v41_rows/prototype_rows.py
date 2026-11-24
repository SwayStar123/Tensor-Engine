"""The 3-seed depth rows (`depth_rows.py` data) re-checked against the current engine, and a dump of the derivation.

    python prototype_rows.py OUT.pkl
"""
import pickle, sys
import numpy as np
from experiments.release_models import release
from tensor_engine.assumptions import GradientScale
from tensor_engine.calculus import ADAM
from tensor_engine.validate import _checks, Executed
from tensor_engine import copies
r = release("deepseek_v41", cpu=True)
t, d = r.traced, r.derivation
g = d.graph
for f in copies.flows(g):
    print("flow", f.axis, "dec.stream derived", "dec.stream" in f.derived, "inputs", [x.name for x in copies.inputs(g, f)])
print("unattained", sorted(n for n in d.unattained_grads[1] if "sinkhorn" in n))
blob = pickle.load(open("results/pro_answers/verify/v41_rows/data/depth_3seeds.pkl", "rb"))
ratios, data = blob["ratios"], blob["data"]
checks = _checks(g, d, r.rules, "depth", ratios, data, GradientScale.INIT, Executed(tuple(np.log(np.array(ratios))), ADAM), step=1)
out = {}
for c in checks:
    out[c.quantity, c.name] = (c.engine, c.measured, c.se, None if c.bound is None else c.bound.side, c.floor, c.undetermined is not None)
    if "sinkhorn" in c.name or ".hc." in c.name:
        print(c.quantity, c.name, f"engine {c.engine:+.2f} measured {c.measured:+.3f} se {c.se:.3f}", "bound", None if c.bound is None else c.bound.side, "floor", c.floor)
pickle.dump({"checks": out, "rules": {n: str(v) for n, v in r.rules.items()}, "stated": [s.name for s in d.stated],
             "params": {n: (str(p.grad), str(getattr(p, "eps_gradient", None)), str(p.mu)) for n, p in d.params.items()},
             "grad": {k: str(v) for k, v in d.grad.items()}, "delta": {k: str(v) for k, v in d.delta.items()},
             "attained_delta": {k: str(v) for k, v in d.attained_delta.items()},
             "unattained": sorted(d.unattained_grads[1]), "weak": sorted(d.unattained_grads[0])}, open(sys.argv[1], "wb"))
