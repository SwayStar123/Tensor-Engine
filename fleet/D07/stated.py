"""python fleet/D07/stated.py <case>: the stated assumptions / conventions of a hunt case that mention the loss."""
import sys, warnings, torch
sys.path.insert(0, "fleet/D07")
import hunt
from tensor_engine import ADAM, derive_for, trace, format_stated
warnings.simplefilter("ignore")
loss, y, objective, reference, kw = hunt.CASES[sys.argv[1]]
target = y if callable(y) else (lambda w: y)
wrapped = loss if loss is not None else (lambda s, z, y, *_: z)
tr = trace(lambda w: hunt.M(w, wrapped, **kw), lambda m: (hunt.X, target(m.fc1.out_features)), widths=(4, 8),
           layouts={"x": "BF", "y": "BF" if target(4).dim() == 2 else "B"}, objective=objective)
d = derive_for(tr.graph, ADAM)
for group in (d.stated, d.conventions):
    for s in group:
        print("-", str(s)[:700])
