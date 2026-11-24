"""Derive x -> W_in -> scale(width^a, base_factor) -> RMSNorm(eps) -> W_out on both branches; print each rule."""
import sys
from fractions import Fraction
from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.exponents import Mono, ONE
from tensor_engine.graph import Graph


def graph(order, base_factor, eps=1e-6, kind="rms", clamp=False):
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_in")
    h = g.scale(h, Mono.of(width=Fraction(order)), "scaled", base_factor=base_factor)
    g.loss(g.linear(g.norm(h, "norm", eps=eps, kind=kind, clamp=clamp), d_out, "W_out"))
    return g


def show(order, base_factor, opt=ADAM, **kw):
    d = derive_for(graph(order, base_factor, **kw), opt)
    rules = parameterize(d, opt)
    print(f"--- order {order} base_factor {base_factor} {kw} opt {opt.name if hasattr(opt,'name') else opt}")
    print("eps crossovers", d.eps_crossovers())
    for name, r in rules.items():
        print(f" {name}: mult {r.multiplier} init {r.init_std} lr {r.lr} eps {r.eps}")
        for p in r.past_crossover:
            print("    past:", p)
        print("    assumes:", sorted({s.name for s in r.assumes}))
    return d, rules


if __name__ == "__main__":
    for order, bf in [(-1, 1.0), (-1, 1e-4), (0, 1.0), (0, 1e-4)]:
        show(order, bf)
    for order, bf in [(-1, 1.0), (-1, 1e-4)]:
        show(order, bf, opt=SGD)
