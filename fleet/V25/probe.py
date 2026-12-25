import sys, time, warnings
from collections import Counter
from tensor_engine import ADAM, derive_for, parameterize, trace
from fleet.V25.models import MODELS
name = sys.argv[1]
build, example, layouts = MODELS[name]
t = time.time()
traced = trace(build, example, None, layouts, axes={"width": (16, 32)})
d = derive_for(traced.graph, ADAM)
rules = parameterize(d, ADAM)
print(name, "derived in", round(time.time() - t, 1))
for p, r in rules.items():
    print(f"  {p:28s} {str(r.role):40s} init={r.init_std} mult={r.multiplier} lr={r.lr} eps={r.eps} wd={r.weight_decay} refused={bool(r.refused)}")
