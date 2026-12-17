from fractions import Fraction
from tensor_engine import SGD, derive_for
from tensor_engine.onset import init_forward, orders
from tensor_engine.model_zoo.models import readout_into_stack
g = readout_into_stack()
for label, gr, kw in (("two", g, {}), ("ray", g.along({"depth": Fraction(1), "outer": Fraction(1)}, axis="t"), {"init_independent_of": ("depth",)})):
    d = derive_for(gr, SGD, **kw)
    i = init_forward(d)
    o = orders(d, SGD)
    print(label, "init_forward mid", i.get("mid"), "| d.forward", d.forward["mid"], "| attained", d.attained_forward.get("mid"), "| delta mid per step", [str(x.get("mid")) for x in o.delta], "steady", o.steady["delta"]["mid"])
    print("   tgrad mid per step", [str(x.get("mid")) for x in o.tensor_grad], "steady", o.steady["tensor_grad"]["mid"], "| LOWER delta", [str(x.get("mid")) for x in o.lower.delta], "tgrad", [str(x.get("mid")) for x in o.lower.tensor_grad])
    st = [s for s in d.stated if "start" in s.name]
    print("   ", [(s.name, s.at) for s in st])
    print("   grown_starts", d.assumptions.grown_starts)
    print("   'streams not read' in any param_stated:", [p for p, s in d.param_stated.items() if any("start" in x.name for x in s)])
    from tensor_engine import parameterize
    try:
        r = parameterize(d)
        print("   rule assumes sample:", [ (k, [x for x in v if 'start' in str(x)]) for k, v in (r.assumes.items() if isinstance(r.assumes, dict) else [])][:10])
    except Exception as e:
        print("   parameterize err", type(e).__name__, e)
