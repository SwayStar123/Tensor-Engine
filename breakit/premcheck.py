import sys; sys.path.insert(0, "/home/user/rev249")
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tensor_engine import derive_for, parameterize, TrainingScale
from tensor_engine.sde import Undetermined
P = {"positive Newton-Schulz susceptibility", "positive normalised-step susceptibility"}
tot=miss=0; seen=set()
for g, build in GRAPHS.items():
    for o in ("muon", "hyperp"):
        if o not in OPTIMIZERS: continue
        try:
            d = derive_for(build(), OPTIMIZERS[o]); rules = parameterize(d, OPTIMIZERS[o], training=TrainingScale.weak_force())
        except Exception as e:
            print("ERR", g, o, type(e).__name__, str(e)[:80]); continue
        for name, r in rules.items():
            if r.lr is None or isinstance(r.lr, Undetermined): continue
            names = {s.name for s in r.assumes}
            if r.memory_class == "fixed" and ("newton-schulz quintic not monotone" in names or "normalised manifold step not shown monotone" in names):
                tot+=1
                if not names & P: miss+=1; print("MISSING", g, o, name)
                seen |= names & P
print("fixed non-monotone derived params", tot, "missing premise", miss, seen)
