"""Fuzzer ops seed 55: derive status (graphs.check) and the understatement screen, under ADAM."""
import random, sys, traceback
from experiments.fuzz.graphs import check, build
from experiments.fuzz.ops import random_ops_recipe
from experiments.fuzz import understate
from tensor_engine.calculus import ADAM
r = random_ops_recipe(random.Random(55))
for s in r.steps: print("  step", s.builder, s.args, s.kwargs)
res = check(r, (ADAM,))
print("CHECK:", [(x.status, getattr(x, 'reason', None) or getattr(x,'error',None)) for x in res])
print("CHECK repr:", res[0])
if "--screen" in sys.argv:
    try:
        f = understate.screen(r, ADAM, "width")
        print("SCREEN: ok", len(f), "findings")
    except Exception as e:
        print("SCREEN:", type(e).__name__, str(e)[:400])
