"""Engine forward / attained-forward scales and stated premise names for attack graphs."""
import sys
sys.path.insert(0, "audit")
import attack_ops, attack_cancel
from tensor_engine import ADAM, derive_for
G = {**attack_cancel.GRAPHS, **attack_ops.GRAPHS}
for name in sys.argv[1:]:
    d = derive_for(G[name](), ADAM)
    print(name, "forward:", {k: str(v) for k, v in d.forward.items()})
    print(name, "rules:", {k: (str(r.init_std), str(r.multiplier), str(r.lr)) for k, r in d.rules.items()} if hasattr(d, "rules") else "")
    print(name, "stated:", sorted({s.name for s in d.stated}))
