import sys
from fractions import Fraction
from tensor_engine import SGD, derive_for
from tensor_engine.model_zoo.models import readout_into_stack
g = readout_into_stack()
d = derive_for(g, SGD)
def leaves(n):
    if n.leaf is not None: yield n.leaf
    for c in n.children: yield from leaves(c)
c = d.certificates[int(sys.argv[1])]
print("label", c.label, "result", c.result)
print("names", c.names)
ls = list(leaves(c.tree))
sel = [l for l in ls if l.point == c.result]
print("leaves", len(ls), "selected", len(sel))
l = sel[0]
print("objectives", [c.names[i] if i < len(c.names) else i for i in l.objectives], "pins", l.pins)
for target, dual in l.steps:
    print("STEP target", target, c.names[target] if 0<=target<len(c.names) else target)
    for r, m in dual.items():
        print("   ", m, "|", l.whys[r] if r < len(l.whys) else ("disj", r), "|", {l.names[k]: v for k, v in l.rows[r][0].items()} if r < len(l.rows) else "", "<=", l.rows[r][1] if r<len(l.rows) else "")
