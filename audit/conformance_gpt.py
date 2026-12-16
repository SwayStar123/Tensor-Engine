"""Shipped conformance of gpt() under Adam along width: per seed (1 seed each), pooled 3 seeds, and powered (read-only audit)."""
import pickle, sys, time
from tensor_engine import ADAM, validate
from tensor_engine.model_zoo.models import gpt

RATIOS = (1, 2, 4, 8)
BASE = {"vocab": 64, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
KW = dict(ratios=RATIOS, base=BASE, base_depth={}, batch=1, seq=8, gradient_scale="init")
out = {}
for seed in (0, 1, 2):
    t = time.time(); out[("single", seed)] = validate.conformance(gpt(), ADAM, "width", seeds=1, seed_offset=seed, **KW)
    print("single seed", seed, f"{time.time()-t:.0f}s", flush=True)
t = time.time(); out["pooled3"] = validate.conformance(gpt(), ADAM, "width", seeds=3, **KW)
print("pooled 3 seeds", f"{time.time()-t:.0f}s", flush=True)
t = time.time(); out["powered"] = validate.conformance(gpt(), ADAM, "width", seeds=validate.powered_seeds(18), **KW)
print("powered", validate.powered_seeds(18), "seeds", f"{time.time()-t:.0f}s", flush=True)
pickle.dump(out, open(sys.argv[1], "wb"))
