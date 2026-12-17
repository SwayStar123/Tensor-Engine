import sys
from fractions import Fraction
from tensor_engine import SGD, derive_for
from tensor_engine.model_zoo.models import readout_into_stack
g = readout_into_stack()
ray = sys.argv[1] == "ray"
d = derive_for(g.along({"depth": Fraction(1), "outer": Fraction(1)}, axis="t"), SGD, init_independent_of=("depth",)) if ray else derive_for(g, SGD)
if sys.argv[2] == "decided":
    for x in d.decided: print(x)
    print("STATED (global)", [s.name for s in d.stated])
    for n, s in d.param_stated.items(): print("PSTATED", n, [x.name for x in s if any(k in x.name for k in ("normaliser","sgd","attainment","box","onset"))])
    for n, r in d.params.items(): print(f"{n:10s} sigma={r.sigma} mu={r.mu} grad={r.grad} peak={r.grad_peak}")
    print("factors", d.evaluated_factors, getattr(d, 'factors', None))
    sys.exit()
def leaves(n):
    if n.leaf is not None: yield n.leaf
    for c in n.children: yield from leaves(c)
for c in d.certificates:
    print("######## CERT", c.label)
    sel = [l for l in leaves(c.tree) if l.point == c.result]
    if not sel:
        print("no selected leaf; result", c.result, "leaves", len(list(leaves(c.tree)))); continue
    l = sel[0]
    print("pins", [(c.names[i], l.pin_values.get(i)) for i in l.pins], "pin_values", {c.names[k]: v for k,v in l.pin_values.items()})
    print("solution", {c.names[i]: str(v) for i, v in enumerate(l.point) if c.names[i].split('[')[0] in ('sigma','mu','alpha','F','S','Sprop')})
    for target, dual in l.steps:
        print("STEP", c.names[target] if 0<=target<len(c.names) else target)
        for r, m in dual.items():
            w = l.whys[r] if r < len(l.whys) else ("?", r)
            if w.startswith("term of"): continue
            print("   ", m, "|", w, "|", {l.names[k]: str(v) for k, v in l.rows[r][0].items()}, "<=", l.rows[r][1])
