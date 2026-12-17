from fractions import Fraction
from dataclasses import replace
from tensor_engine import SGD, derive_for, parameterize, Assumptions
from tensor_engine.onset import orders
from tensor_engine.model_zoo.models import readout_into_stack
g = readout_into_stack()
for label, gr, kw in (("two", g, {}), ("ray", g.along({"depth": Fraction(1), "outer": Fraction(1)}, axis="t"), {"init_independent_of": ("depth",)})):
    try:
        d = derive_for(gr, SGD, Assumptions(grown_starts=("mid",)), **kw)
    except Exception as e:
        print(label, "ERR", type(e).__name__, e); continue
    print("==", label, "issues", d.issues[:5], "unsettled", d.unsettled)
    r = {}
    for n, p in d.params.items():
        print(f"  {n:9s} sigma={p.sigma} mu={p.mu} grad={p.grad} peak={p.grad_peak} lr=mu/peak")
    print("  factors", d.evaluated_factors, [ (s.name, s.at) for s in d.stated if "start" in s.name])
    try:
        o = orders(d, SGD)
        print("  delta mid", [str(x['mid']) for x in o.delta], "steady", o.steady['delta']['mid'], "| delta mid.down", [str(x['mid.down']) for x in o.delta], "steady", o.steady['delta']['mid.down'])
    except Exception as e:
        print("  orders ERR", type(e).__name__, str(e)[:300])
