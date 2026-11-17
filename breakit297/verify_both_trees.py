"""Engine values of the workers' headline cases; run under each tree's PYTHONPATH to tell PR regressions from master bugs."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from laws import law, lookup
from tensor_engine.calculus import Elementwise, Orthogonal, Identity
from tensor_engine.update_norms import Balanced, PostSecondMoment
B = (0.9, 0.95)
def run(name, f):
    try:
        print(f"{name}: {f()}")
    except Exception as e:
        print(f"{name}: RAISES {type(e).__name__}: {str(e)[:110]}")
spike = np.r_[100.0, np.ones(15)]
step = lambda t, l: (round(t.first_step(l, B).gain, 4), round(t.first_step(l, B).fro, 4))
run("rows K=1 spike (gain,fro)", lambda: step(Elementwise(moment="rows"), law(16, 16, 1, row_profile=spike)))
run("rows K=1 flat", lambda: step(Elementwise(moment="rows"), law(16, 16, 1)))
lk = lookup(512, (1.0,) + (0.0,) * 20)
run("Balanced(3,in) lookup 1/21 active", lambda: step(Balanced(iterations=3, side="in"), lk))
run("Balanced(3,out) lookup 1/21 active", lambda: step(Balanced(iterations=3, side="out"), lk))
run("Muon (64,64,K=512)", lambda: step(Orthogonal(), law(64, 64, 512)))
run("Muon (16,16,K=64)", lambda: step(Orthogonal(), law(16, 16, 64)))
run("Muon (64,64,K=64,b4,across.95)", lambda: step(Orthogonal(), law(64, 64, 64, batch=4, rho=0.5, across=0.95)))
run("Muon (64,64,K=64,b4,all .9)", lambda: step(Orthogonal(), law(64, 64, 64, batch=4, rho=0.9, across=0.9, signals=0.9)))
run("polar (64,64,K=64,b4,across.95)", lambda: step(Orthogonal(orthogonaliser="exact_polar"), law(64, 64, 64, batch=4, rho=0.5, across=0.95)))
run("NorMuon rows action (512,8,K=1)", lambda: PostSecondMoment(Orthogonal(), "rows", beta=0.95).action_ratio(law(512, 8, 1), B))
run("rows action (40,2,K=1)", lambda: Elementwise(moment="rows").action_ratio(law(40, 2, 1), B))
run("rows action (512,8,K=2)", lambda: Elementwise(moment="rows").action_ratio(law(512, 8, 2), B))
run("factored (512,8,K=16) col spike", lambda: step(Elementwise(power=2, moment="factored"), law(512, 8, 16, col_profile=np.r_[100.0, np.ones(7)])))
