"""Diagnosis: a mutant's derivation fields (undetermined, gauge, stated, unmet, reads) for named tensors."""
import sys
sys.path.insert(0, "audit")
from mut_graphs import gptm, MUTANTS  # noqa: E402
from tensor_engine import ADAM, derive_for  # noqa: E402

name, *want = sys.argv[1:]
d = derive_for(gptm(**MUTANTS[name]), ADAM)
print(f"=== {name}")
for p in ("W_up0", "W_down0", "b_down0", "W_q0", "W_k0"):
    print(" ", p, d.scales[p])
for t in want:
    print(f"  {t}: forward {d.forward.get(t)} attained_forward {d.attained_forward.get(t)} delta {d.delta.get(t)} "
          f"attained_delta {d.attained_delta.get(t)}")
print("  unmet:", d.unmet())
try:
    print("  undetermined:", d.undetermined())
    print("  gauge:", d.gauge())
except Exception as err:
    print("  uniqueness failed:", type(err).__name__, str(err)[:300])
for r, reg in d.regimes().items():
    if any(w in (r.tensor, r.op) for w in want):
        print(f"  read {r.tensor} at {r.op} ({r.what}) enforced {r.enforced} scale {r.scale(d)} "
              f"attained {r.attained_scale(d)} regime {reg}")
for s in d.stated:
    if any(w in str(s) for w in ("order", "Order", "nondegenerate", "divisor", "non-lazy")) or \
            any(w in " ".join(map(str, getattr(s, "at", ()))) for w in want):
        print("  stated:", s.name, getattr(s, "at", ""), str(getattr(s, "text", ""))[:200])
print("  notes/issues:", [str(x)[:200] for x in getattr(d, "issues", lambda: [])()][:10] if callable(getattr(d, "issues", None)) else "")
