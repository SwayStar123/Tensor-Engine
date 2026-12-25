"""Analyse run.py outputs per PREREG.md: per-seed optimal log2 lr, fluctuation exponent, 1/n drift fit."""
import json, sys
import numpy as np
from scipy import stats

def optimum(u, loss):
    k = int(np.argmin(loss))
    if k < 4 or k > len(u) - 5:
        return np.nan
    c = np.polyfit(u[k - 4:k + 5], loss[k - 4:k + 5], 2)
    return -c[1] / (2 * c[0]) if c[0] > 0 else np.nan

def wls(X, y, se):
    w = 1 / se
    beta, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    cov = np.linalg.inv((X * w[:, None]).T @ (X * w[:, None]))
    chi2 = float(np.sum(((y - X @ beta) * w) ** 2))
    return beta, np.sqrt(np.diag(cov)), chi2, float(stats.chi2.sf(chi2, len(y) - X.shape[1]))

def analyse(path):
    r = json.load(open(path))
    u = np.array(r["log2lr"])
    ns, m, s, se, drop, umean = [], [], [], [], [], []
    for n, L in r["loss"].items():
        umean.append(optimum(u, np.mean(L, axis=0)))  # exploratory (not preregistered): argmin of the seed-mean loss
        us = np.array([optimum(u, np.array(l)) for l in L])
        drop.append(int(np.isnan(us).sum()))
        us = us[~np.isnan(us)]
        ns.append(int(n)); m.append(us.mean()); s.append(us.std(ddof=1)); se.append(us.std(ddof=1) / np.sqrt(len(us)))
    ns, m, s, se = map(np.array, (ns, m, s, se))
    p, logA = np.polyfit(np.log(ns), np.log(s), 1)
    one = np.ones_like(m)
    b0, e0, chi0, p0 = wls(one[:, None], m, se)
    b1, e1, chi1, p1 = wls(np.c_[one, 1 / ns], m, se)
    b2, e2, chi2, p2 = wls(np.c_[one, 1 / ns, ns ** -0.5], m, se)
    out = {"file": path, "n": ns.tolist(), "mean": m.round(4).tolist(), "sd": s.round(4).tolist(),
           "se": se.round(4).tolist(), "sd*sqrt(n)": (s * np.sqrt(ns)).round(3).tolist(), "dropped": drop,
           "exploratory_argmin_of_mean_loss": np.round(umean, 4).tolist(),
           "fluct_exponent_p": round(p, 3), "A": round(float(np.exp(logA)), 3),
           "const": {"c0": round(b0[0], 4), "p": round(p0, 4)},
           "inv_n": {"c0": round(b1[0], 4), "c1": round(b1[1], 3), "se_c1": round(e1[1], 3),
                     "z": round(b1[1] / e1[1], 2), "p": round(p1, 4), "MDE_c1": round(3 * e1[1], 3)},
           "inv_n+inv_sqrt": {"c1": round(b2[1], 3), "se_c1": round(e2[1], 3), "c2": round(b2[2], 4),
                              "se_c2": round(e2[2], 4), "p": round(p2, 4)}}
    print(json.dumps(out, indent=1))
    return out

if __name__ == "__main__":
    json.dump([analyse(f) for f in sys.argv[1:]], open("out/summary.json", "w"), indent=1)
