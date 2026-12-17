from fractions import Fraction
from tensor_engine import SGD, derive_for
from tensor_engine.onset import orders
from tensor_engine.model_zoo.models import readout_into_stack
g = readout_into_stack()
for label, gr, kw in (("two", g, {}), ("ray", g.along({"depth": Fraction(1), "outer": Fraction(1)}, axis="t"), {"init_independent_of": ("depth",)})):
    d = derive_for(gr, SGD, **kw)
    print("=====", label)
    for n, r in d.params.items():
        print(f"{n:10s} sigma={r.sigma} mu={r.mu} grad={r.grad} grad_peak={r.grad_peak} layer_grads={r.layer_grads}")
    print("forward", {k: str(v) for k, v in d.forward.items() if k in ("mid","mid.norm","merge","mid.down","mid.res","h")})
    print("attained_forward", {k: str(v) for k, v in d.attained_forward.items() if k in ("mid","mid.norm","merge","mid.down","mid.res")})
    print("scales keys sample", list(d.scales)[:5] if hasattr(d,'scales') else None)
    for n, s in d.param_stated.items():
        print("STATED", n, [x.name for x in s])
    print("decided", [(x[0].name if hasattr(x[0],'name') else x[0], *x[1:]) for x in getattr(d,'decided',[])][:40])
    print("issues", d.issues)
    print("unsettled", d.unsettled)
    try:
        print(d.rule())
    except Exception as e:
        print("rule err", e)
