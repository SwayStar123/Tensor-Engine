"""Correction regrets (seeds 1, 2, paired) against uniform and the best evaluated configuration; implied-ratio spread
with init kappa (finite step) vs end-of-training kappa. Prints markdown rows."""
import json
import numpy as np

for a in ("dense", "gdn", "kda"):
    S = json.load(open(f"results/{a}_prose.summary.json"))
    C = json.load(open(f"results/{a}_prose.corr.json"))
    ev = {n: np.array(v[:2]) for n, v in S["eval"].items()}
    best = min(ev, key=lambda n: ev[n].mean())
    for n, v in C["eval"].items():
        v = np.array(v)
        du, db = v - ev["uniform"], v - ev[best]
        print(f"| {a} | {n} | {C['rays'][n]['D']:.3g} | {v.mean():.4f} | {du.mean():+.4f} ± {du.std(ddof=1)/2**.5:.4f} "
              f"| {db.mean():+.4f} ± {db.std(ddof=1)/2**.5:.4f} ({best}) |")
for a in ("dense", "gdn", "kda"):
    for d in ("prose", "code"):
        S = json.load(open(f"results/{a}_{d}.summary.json"))
        c = S["free"]["lrs"]
        for k in ("kappa_sec", "kappa_end_sec"):
            x = np.log2([S[k][g] * c[g] for g in c])
            print(a, d, k, "std %.2f range %.2f" % (x.std(), np.ptp(x)))
