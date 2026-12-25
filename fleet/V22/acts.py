"""Activations: attained / certified change ratio at the point where |phi'| peaks (every coordinate there, a small
uniform perturbation), at a random init point, and exp's range M (certified max-norm of its input vs executed)."""
import json

import numpy as np
import torch

from tensor_engine.activations import ACTIVATIONS, numpy_functions
from fleet.V22.common import acts_graph, check, make, ratio, unfloored

fns = unfloored()
m = make(acts_graph(fns))
rows = []
grid = np.linspace(-6, 6, 120001)
for fn in fns:
    c = check(m, f"act_{fn}")
    x0 = c.x0[0]
    phi = numpy_functions()[fn]
    if ACTIVATIONS[fn].on_range is not None:
        grid_fn = np.linspace(-2, 2, 40001)       # on |x| <= M the constant is e^M, attained at x = M
        star = 2.0
    else:
        slopes = np.abs(np.diff(phi(grid)) / np.diff(grid))
        star = float(grid[np.argmax(slopes)])
    out = {}
    for label, base in (("peak", torch.full_like(x0, star)), ("init", x0)):
        best = 0.0
        for delta in (1e-6, 1e-4, 1e-2):
            sign = 1.0 if label == "peak" and star < 0 else 1.0
            best = max(best, ratio(c, [base], [base + delta * (1 if star >= 0 else -1) * torch.ones_like(base)]))
            best = max(best, ratio(c, [base], [base - delta * torch.ones_like(base)]))
        out[label] = best
    rows.append(dict(fn=fn, peak_input=star, peak=out["peak"], init=out["init"]))
    print(f"{fn:14s} x*={star:+.4f} peak={out['peak']:.6f} init={out['init']:.4f}", flush=True)

model, cert, values = m
x = values["act_exp"] if False else None
for name, bound in cert.ranges.items():
    inp = next(o for o in model.graph.ops if o.output.name == name).inputs[0]
    v = values[inp.name].detach().double()
    sym = {s: 1.0 for s in bound.symbols()}
    from tensor_engine import lipschitz as L
    norms = L.weight_norms(cert, model)
    vals = {**norms, **{f"|x|": values["x"].double().pow(2).mean(-1).sqrt().max().item()}}
    M = bound.evaluate({s: vals.get(s, 1.0) for s in bound.symbols()})
    rows.append(dict(range_of=name, certified_M=M, executed_max=v.abs().max().item(),
                     executed_rms=v.pow(2).mean(-1).sqrt().max().item(), n=v.shape[-1]))
    print(f"range {name}: certified M={M:.4f} executed max={v.abs().max().item():.4f} "
          f"rms={rows[-1]['executed_rms']:.4f} n={v.shape[-1]} symbols={sorted(bound.symbols())}")
json.dump(rows, open("fleet/V22/acts.json", "w"), indent=1)
