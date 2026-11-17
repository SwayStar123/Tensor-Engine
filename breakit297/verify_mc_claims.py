"""Re-check the normalised/frame Monte Carlo claims and whether each is new in the PR or already on master."""
import math, sys
import numpy as np
from tests.test_equivalents import _law, _lookup, _monte_carlo, _executed, _action
from tensor_engine.calculus import Elementwise, Orthogonal
from tensor_engine.update_norms import Balanced, PostSecondMoment
from tensor_engine.errors import DerivationError
B = (0.9, 0.95)

def run(name, f):
    try:
        print(name, "->", f())
    except Exception as e:
        print(name, "-> RAISES", type(e).__name__, str(e)[:120])

spike = np.r_[100.0, np.ones(15)]
run("rows K=1 spike gain", lambda: Elementwise(moment="rows").first_step(_law(16, 16, 1, row_profile=spike), B).gain)
run("rows K=1 flat gain", lambda: Elementwise(moment="rows").first_step(_law(16, 16, 1), B).gain)
lk = _lookup(512, (1.0,) + (0.0,) * 20)
run("Balanced in, 1 active of 21: (gain, fro)", lambda: tuple(Balanced(iterations=3, side="in").first_step(lk, B)[:2]))
run("Balanced out, 1 active of 21: (gain, fro)", lambda: tuple(Balanced(iterations=3, side="out").first_step(lk, B)[:2]))
run("Muon (16,16,K=64)", lambda: Orthogonal().first_step(_law(16, 16, 64), B).gain)
run("Muon (4,4,K=16)", lambda: Orthogonal().first_step(_law(4, 4, 16), B).gain)
run("NorMuon rows action (512,8,K=1)", lambda: PostSecondMoment(Orthogonal(), "rows", beta=0.95).action_ratio(_law(512, 8, 1), B))
run("Identity action (512,8,K=1)", lambda: __import__("tensor_engine.calculus", fromlist=["Identity"]).Identity().action_ratio(_law(512, 8, 1), B))
if len(sys.argv) > 1:
    for label, law, t in [("Balanced in lookup MC", lk, Balanced(iterations=3, side="in")),
                          ("rows K=1 spike MC", _law(16, 16, 1, row_profile=spike), Elementwise(moment="rows"))]:
        m, se = _monte_carlo(law, _executed(t), 200)
        print(label, m, se)
    m, se = _monte_carlo(_law(512, 8, 1), _action(PostSecondMoment(Orthogonal(), "rows", beta=0.95)), 200)
    print("NorMuon rows action MC", m[0] / m[1])
