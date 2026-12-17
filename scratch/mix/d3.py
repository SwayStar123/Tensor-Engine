from fractions import Fraction
from tensor_engine import SGD, derive_for
from tensor_engine.onset import orders
from tensor_engine.model_zoo.models import readout_into_stack
g = readout_into_stack()
for label, gr, kw in (("two", g, {}), ("ray", g.along({"depth": Fraction(1), "outer": Fraction(1)}, axis="t"), {"init_independent_of": ("depth",)})):
    d = derive_for(gr, SGD, **kw)
    o = orders(d, SGD)
    print("=====", label, "converged", o.converged, "fixed", o.fixed_point(), "nsteps", len(o.grad), "lower conv", o.lower and o.lower.converged)
    print("forward", {k: str(v) for k, v in d.forward.items() if k in ("mid","merge","mid.res","mid.down", "h")}, "attained", {k: str(v) for k, v in d.attained_forward.items()})
    print("scales mid", {k: str(v) for k,v in d.scales.get("mid", {}).items()} if isinstance(d.scales.get("mid"), dict) else d.scales.get("mid"))
    for k in range(min(len(o.grad), 6)):
        print(f" step {k+1}: delta mid {o.delta[k].get('mid')} | tgrad mid {o.tensor_grad[k].get('mid')} | tgrad mid.norm {o.tensor_grad[k].get('mid.norm')} | delta merge {o.delta[k].get('merge')} | delta mid.down {o.delta[k].get('mid.down')}")
        print("    grad:", {p: str(o.grad[k].get(p)) for p in d.params}, "\n    upd:", {p: str(o.update[k].get(p)) for p in d.params})
    print(" ... last step", len(o.grad), ": delta mid", o.delta[-1].get('mid'), "tgrad mid", o.tensor_grad[-1].get('mid'))
    print(" steady:", {q: {t: str(o.steady[q].get(t)) for t in ("mid","mid.norm","merge","mid.down")} for q in o.steady})
    print(" steady grad", {p: str(o.steady["grad"].get(p)) for p in d.params} if "grad" in o.steady else None)
    print(" first delta mid", o.first("delta","mid"), "first tgrad mid", o.first("tensor_grad","mid"))
    print(" interval_inputs", {k: [s.name for s in v] for k,v in o.interval_inputs.items()})
    print(" upper", [ {q: sorted(v) for q,v in u.items() if v} for u in o.upper][:4])
    print(" trained_alignment", {q: sorted(v) for q,v in o.trained_alignment.items()})
    if o.lower:
        for k in range(min(len(o.lower.grad),4)):
            print(f"  LOWER step {k+1}: delta mid {o.lower.delta[k].get('mid')} tgrad mid {o.lower.tensor_grad[k].get('mid')}")
        print("  LOWER steady delta mid", o.lower.steady["delta"].get("mid"), "tgrad", o.lower.steady["tensor_grad"].get("mid"))
