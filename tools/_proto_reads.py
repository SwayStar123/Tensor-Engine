import sys, time
sys.path.insert(0, sys.argv[1])
from tensor_engine import derive_for, ADAM, MUON
from tensor_engine.model_zoo import models as M
from tensor_engine.verification import credited
graphs = {"mlp": lambda: M.mlp(2), "deep": lambda: M.deep_transformer(), "tqkglu": lambda: M.transformer(scale_heads=True, qk_norm=True, glu=True)}
first = {}
for name in ("mlp", "deep", "tqkglu", "mlp", "deep"):
    for oname, opt in (("adam", ADAM), ("muon", MUON)):
        g = graphs[name]()
        t = time.time()
        d = derive_for(g, opt)
        log = d.claims_read
        key = (name, oname)
        print(name, oname, f"{time.time()-t:.1f}s", "ops", len(g.ops), "scoped", len([k for k in log if k]), "global", len(log.get(None, ())))
        if key in first:
            a, b = first[key], log
            diff = {k: (sorted(a.get(k, set()) ^ b.get(k, set()))) for k in set(a) | set(b) if a.get(k) != b.get(k)}
            print("  REPEAT DIFF:", diff)
            continue
        first[key] = log
        print("  global:", sorted(log.get(None, ())))
        print("  claimless ops:", sorted({op.kind for op in g.ops if op.output.name not in log}))
        allc = set().union(*log.values())
        print("  all claims", len(allc), "credited", sorted(c for c in allc if credited(c)))
