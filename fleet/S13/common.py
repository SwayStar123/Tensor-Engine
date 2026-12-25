"""Shared helpers for the F200-S13 probes (public API only)."""
from tensor_engine import ADAM, Assumptions, Graph, Mono, derive_for
from tensor_engine.objectives import CROSS_ENTROPY


def show(d, params=(), tensors=(), factors=True):
    if d.outside_domain is not None:
        print("  REFUSED:", d.outside_domain)
        return
    for name in tensors:
        print(f"  {name}: forward={d.forward.get(name)} delta={d.delta.get(name)} grad={d.grad.get(name)}")
    for name in params:
        r = d.params[name]
        print(f"  param {name}: sigma={r.sigma} mu={r.mu} grad={r.grad} eps_gradient={r.eps_gradient}")
    if factors:
        for name, f in d.factors.items():
            print(f"  factor {name}: {f}")
    if d.issues:
        print("  issues:", [i for i in d.issues if 'does not reach' not in i])


def stated(d, *needles):
    names = [s.name for s in d.stated]
    return {n: any(n in name for name in names) for n in needles}
