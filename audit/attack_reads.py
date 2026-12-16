"""Every premise each what-if-certified coefficient reads (graph NAME, accepted families ACC split by |)."""
import sys
sys.path.insert(0, "audit")
import attack_ops, attack_cancel
from tensor_engine import ADAM, certificate, derive_for
G = {**attack_cancel.GRAPHS, **attack_ops.GRAPHS}
name, acc = sys.argv[1], frozenset(a for a in sys.argv[2].split("|") if a)
d, em = certificate.emit(lambda: derive_for(G[name](), ADAM))
for e, r in zip(em, certificate.check(em, acc)):
    for v, verdict in r.verdicts.items():
        print(v, e.solution[e.variables.index(v)], verdict[:200])
        if verdict == "certified":
            print("   claims:", r.reads[v][0]); print("   premises:", r.reads[v][1])
