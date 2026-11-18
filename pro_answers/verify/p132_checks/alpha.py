"""alpha from the horizon law D* ~ T^(-alpha/(alpha+1)) on the dense 1/kappa ray: sweep at 4x the steps (parabolic
fit of loss vs log D around the minimum at both horizons). Writes results/alpha.json."""
import json, math, os
import numpy as np
from sweep import Runs, ray_sweep


def vertex(curve):
    ds = sorted(curve, key=float)
    ls = [curve[d] for d in ds]
    i = int(np.argmin(ls))
    i = min(max(i, 1), len(ds) - 2)
    x = np.log2([float(d) for d in ds[i - 1:i + 2]])
    c = np.polyfit(x, ls[i - 1:i + 2], 2)
    return 2 ** (-c[1] / (2 * c[0]))


S = json.load(open("results/dense_prose.summary.json"))
k = S["kappa_sec"]
R = Runs("dense", "prose")
long = int(os.environ["STEPS"])
D, v, curve = ray_sweep(R, lambda D: {g: D / k[g] for g in k}, S["rays"]["kappa"]["D"] / 2, f"kappa T={long}")
d1, d4 = vertex(S["rays"]["kappa"]["curve"]), vertex(curve)
e = -math.log(d4 / d1) / math.log(4)          # = alpha / (alpha + 1)
json.dump({"D_short": d1, "D_long": d4, "exponent": e, "alpha": e / (1 - e) if e < 1 else None,
           "curve_long": curve}, open("results/alpha.json", "w"), indent=1)
print(d1, d4, e)
