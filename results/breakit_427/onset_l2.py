"""(a)/(c): an L2 norm over the width (moment order +1) whose base moment sits below eps. With the width's base size
undeclared the base moment is only bounded below (one entry): the engine reads the eps-free branch, records an onset
("above") crossover at 100x, and flags no field (`Rule.past_crossover` keeps "below" crossovers only). The same graph
with the base size declared is read on the floor-bound branch: the engine's own rules differ. Executed: the norm's
output RMS on a GraphModel in float64 at widths below the onset, 3 seeds."""
import math
import sys
from fractions import Fraction

import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.primitives import of
from tensor_engine.primitives.base import declared_base, floor_bound
from tensor_engine.torch_model import GraphModel, Shape

EPS, BF, BASE = 1e-6, 1e-4, {"in": 16, "hidden": 32, "out": 8}


def graph(base_size):
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1, base_size=base_size), g.dim("out")
    h = g.linear(g.linear(g.input("x", d_in), n, "W_in"), n, "W_mid")
    h = g.scale(h, Mono.of(width=Fraction(1)), "scaled", base_factor=BF)
    g.loss(g.linear(g.norm(h, "norm", eps=EPS, kind="l2"), d_out, "W_out"))
    return g


def report(label, d, rules):
    op = next(op for op in d.graph.ops if op.output.name == "norm")
    found = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs], [declared_base(t) for t in op.inputs])
    print(f"[{label}] floor_bound={floor_bound(op)} eps_moment={found[0]}, ratio {found[1]:.4g}, side {found[2]!r}")
    for key, cs in d.crossovers.items():
        if key == ("forward", "norm"):
            for c in cs:
                print(f"   crossover {c.axis} holds={c.holds} at ~{c.crossover:.4g}x leading {c.leading} dropped {c.dropped}")
    print(f"   forward exponents: scaled {d.forward['scaled']}, norm {d.forward['norm']}")
    for name, r in rules.items():
        print(f"   {name}: mult {r.multiplier} init {r.init_std} lr {r.lr} eps {r.eps} wd {r.weight_decay}; "
              f"past_crossover {[str(p) for p in r.past_crossover] or 'NONE'}")
    branch = sorted({v for r in rules.values() for f, ver in (r.verification or {}).items()
                     for v in [s for s in str(ver).split("'") if "floored divisor" in s]})
    print(f"   floored-divisor statements on the fields: {branch}")


def executed(d, rules, ks, seeds=3):
    out = {}
    for k in ks:
        rms = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(d.graph, d, rules, Shape(BASE, {"width": k}, {}), dtype=torch.float64)
            model.tape = []
            with torch.no_grad():
                model(None, inputs=model.sample_inputs(4, 4) if hasattr(model, "sample_inputs") else None)
            (entry,) = [e for e in model.tape if e[0].output.name == "norm"]
            rms.append(entry[1].pow(2).mean().sqrt().item())
        out[k] = rms
    return out


if __name__ == "__main__":
    undeclared = derive_for(graph(None), ADAM)
    report("base size undeclared", undeclared, parameterize(undeclared, ADAM))
    declared = derive_for(graph(32), ADAM)
    report("base size 32 declared", declared, parameterize(declared, ADAM))


def measured(d, ratios, seeds=3):
    """Per width ratio, per seed, the RMS of the norm's output and of its input's row L2 moment, float64."""
    from tensor_engine.validate import _model_and_inputs
    out = {}
    for k in ratios:
        rows = []
        for seed in range(seeds):
            model, inputs = _model_and_inputs(d.graph, ADAM, dict(BASE), {"width": k}, batch=4, seq=8, seed=seed,
                                              base_depth={}, data=None, derivation=d, init_independent_of=())
            with torch.no_grad():
                _, rec = model(None, record=True, inputs=inputs)
            y, x = rec["norm"][0], rec["scaled"][0]
            assert y.dtype == torch.float64
            rows.append((y.pow(2).mean().sqrt().item(), x.pow(2).sum(-1).mean().item()))
        out[k] = rows
    return out


def slopes(found):
    ks = sorted(found)
    logs = [(math.log(k), math.log(sum(r[0] for r in found[k]) / len(found[k]))) for k in ks]
    return [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(logs, logs[1:])]


def main_execute():
    ratios = (0.25, 0.5, 1.0, 2.0)
    for label, size in (("undeclared", None), ("declared", 32)):
        d = derive_for(graph(size), ADAM)
        found = measured(d, ratios)
        print(f"[{label}] engine forward exponent of norm: {d.forward['norm']} (width); "
              f"gain init {parameterize(d, ADAM)['norm'].init_std}")
        for k in ratios:
            print(f"   width x{k} (hidden {int(32 * k)}): out RMS per seed {[f'{r[0]:.4g}' for r in found[k]]}, "
                  f"row L2 moment m {[f'{r[1]:.3g}' for r in found[k]]} vs eps {EPS}")
        print(f"   measured octave slopes of out RMS: {[f'{s:+.3f}' for s in slopes(found)]} (engine: 0)")


if "--execute" in sys.argv:
    main_execute()
