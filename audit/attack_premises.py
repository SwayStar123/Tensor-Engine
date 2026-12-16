"""Print every premise/claim a what-if-certified coefficient reads, for one attack graph."""
import sys
sys.path.insert(0, "audit")
from attack_cancel import GRAPHS
from tensor_engine import ADAM, certificate, derive_for

name, var = sys.argv[1], sys.argv[2]
d, em = certificate.emit(lambda: derive_for(GRAPHS[name](), ADAM))
print("engine stated:", sorted({s.name for s in d.stated}))
print("forward:", {k: str(v) for k, v in d.forward.items()})
r = certificate.check(em, frozenset(sys.argv[3].split("|")))[0]
print(list(r.verdicts)[:3]); var = next(k for k in r.verdicts if str(k) == var or var in str(k))
print(var, r.verdicts[var])
cl, pr = r.reads.get(var, ((), ()))
print("claims:", cl); print("premises:", pr)
