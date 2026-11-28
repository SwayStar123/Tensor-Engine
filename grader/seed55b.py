"""Fuzzer ops seed 55 under every fuzzer optimizer, plus understate.screen_seed (the hunt's own path)."""
import random, sys, json
from experiments.fuzz.graphs import check, OPTIMIZERS
from experiments.fuzz.ops import random_ops_recipe
from experiments.fuzz import understate
r = random_ops_recipe(random.Random(55))
for o in check(r, tuple(OPTIMIZERS.values())): print("CHECK", o.optimizer, o.status, o.message[:300])
opts = [OPTIMIZERS[n] for n in sys.argv[1].split(",")] if len(sys.argv) > 1 else [OPTIMIZERS["adam"]]
axes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["width"]
rec = understate.screen_seed(55, ("ops",), opts, axes)
print("SCREEN status", rec["status"], rec.get("message", "")[:600], rec.get("family"))
for o in rec["outcomes"]: print("  outcome", {k: (str(v)[:300]) for k, v in o.items()})
for e in rec["runs"]: print("  run", e.get("optimizer"), e.get("axis"), e.get("counts"), str(e.get("message", ""))[:300], [ (f["quantity"], f["name"], f["verdict"]) for f in e.get("findings", [])])
