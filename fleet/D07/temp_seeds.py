"""The learned temperature's gradient in mse_temp over 40 seeds (a scalar: one entry per seed, so 3 seeds are noisy)."""
import sys, math, warnings, torch
sys.path.insert(0, "fleet/D07")
import hunt
from tensor_engine import ADAM, derive_for, parameterize, trace, factor_branches
warnings.simplefilter("ignore")
loss, y, _, _, kw = hunt.CASES["mse_temp"]
build = lambda w: hunt.M(w, loss, **kw)
tr = trace(build, lambda m: (hunt.X, y), widths=(4, 8), layouts={"x": "BF", "y": "BF"})
d = derive_for(tr.graph, ADAM)
rules = parameterize(d, ADAM)
rms = []
for w in hunt.WIDTHS:
    sq = []
    for seed in range(40):
        torch.manual_seed(seed)
        m = build(w)
        tr.apply_multipliers(m, rules, {"width": w}, factors=d.factors, branches=factor_branches(d))
        tr.init_(m, rules, {"width": w})
        m(hunt.X, y).backward()
        sq.append(m.t.grad.item() ** 2)
    rms.append(math.sqrt(sum(sq) / len(sq)))
print("t grad rms", rms, "slope", hunt.slope(hunt.WIDTHS, rms), "engine eps", rules["t"].eps)
