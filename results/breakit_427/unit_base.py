"""(a): a declared fixed multiplier 1e-4 (moment order -2 along width) behind a ReLU. The ReLU derives no base value,
so the engine reads the norm's base moment at 1 (`UNIT`), picks the eps-free branch and reports every field
determined up to "~1e+03x". The model is eps-dominated at the base build. Executed on GraphModel, float64, 3 seeds:
the post-norm's output RMS against the engine's forward exponent; compared with the same graph without the ReLU, where
the engine derives the base and reads the floor-bound branch."""
import math
import sys
from fractions import Fraction

import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.validate import _model_and_inputs

EPS, BF = 1e-6, 1e-4
BASE = {"in": 16, "hidden": 32, "out": 8}


def graph(relu):
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", width=1, base_size=32), g.dim("out", base_size=8)
    h = g.linear(g.input("x", d_in), n, "W_in")
    h = g.act(h, "relu") if relu else h
    h = g.scale(g.linear(h, n, "W_mid"), Mono.of(width=Fraction(-1)), "scaled", base_factor=BF)
    g.loss(g.linear(g.norm(h, "norm", eps=EPS), d_out, "W_out"))
    return g


def run(relu, ratios=(0.5, 1.0, 2.0, 4.0), seeds=3):
    d = derive_for(graph(relu), ADAM)
    rules = parameterize(d, ADAM)
    print(f"=== {'with ReLU (base not derived)' if relu else 'no ReLU (base derived)'}")
    print(f"   engine: forward exponent of norm output {d.forward['norm']}, of its input {d.forward['scaled']}; "
          f"norm gain init {rules['norm'].init_std}, lr {rules['norm'].lr}")
    for name, r in rules.items():
        print(f"   {name}: past_crossover {[str(p) for p in r.past_crossover] or 'NONE'}")
    st = [s for s in d.stated if s.name == "floored divisor base branch"]
    print(f"   base-branch statement: {st[0].statement if st else None}")
    found = {}
    for k in ratios:
        vals = []
        for seed in range(seeds):
            model, inputs = _model_and_inputs(d.graph, ADAM, dict(BASE), {"width": k}, batch=4, seq=8, seed=seed,
                                              base_depth={}, data=None, derivation=d, init_independent_of=())
            with torch.no_grad():
                _, rec = model(None, record=True, inputs=inputs)
            y, x = rec["norm"][0], rec["scaled"][0]
            assert y.dtype == torch.float64
            vals.append((y.pow(2).mean().sqrt().item(), x.pow(2).mean(-1).mean().item()))
        found[k] = vals
        print(f"   width x{k}: out RMS {[f'{v[0]:.4g}' for v in vals]}; input mean square m "
              f"{[f'{v[1]:.3g}' for v in vals]} (eps {EPS})")
    logs = [(math.log(k), math.log(sum(v[0] for v in found[k]) / seeds)) for k in ratios]
    print(f"   measured octave slopes of out RMS {[f'{(b[1]-a[1])/(b[0]-a[0]):+.3f}' for a, b in zip(logs, logs[1:])]}"
          f" vs engine exponent {d.forward['norm']}")


if __name__ == "__main__":
    run(True)
    run(False)
