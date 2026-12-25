"""F200-V36 analysis (PREREG.md): variance of lr*, drift and arm-difference estimators under independent seeds (I),
common random numbers (P) and control variates (CV), closed form (delta method) vs bootstrap, and seeds needed.
    python fleet/V36/analyze.py runs.jsonl aux.jsonl
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from run import LOG2_LRS, WIDTHS

ARMS = ("engine", "sp")
Z, H_LR, H_LOSS, B = 1.96, 0.25, 0.01, 2000
CELLS = [(a, w, x) for a in ARMS for w in WIDTHS for x in LOG2_LRS[a]]
IDX = {c: i for i, c in enumerate(CELLS)}


def load(path):
    return [json.loads(line) for line in open(path)]


def tables(runs, y="val"):
    """Seeds complete in every cell -> Y (`y`), C (dlogit1, loss0) arrays [seed, cell(, k)]."""
    by = {(r["arm"], r["width"], r["log2_lr"], r["seed"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs if all((*c, r["seed"]) in by for c in CELLS)})
    Y = np.array([[by[(*c, s)][y] for c in CELLS] for s in seeds])
    C = np.array([[[by[(*c, s)]["dlogit1"], by[(*c, s)]["loss0"]] for c in CELLS] for s in seeds])
    return seeds, Y, C


def quad_vertex(x, y):
    a, b, _ = np.polyfit(x, y, 2)
    return -b / (2 * a)


def estimators(ref):
    """Smooth estimators of the cell-mean vector m (windows and best lrs fixed from the full-sample means `ref`)."""
    out = {}
    for a in ARMS:
        xs = np.array(LOG2_LRS[a], float)
        for w in WIDTHS:
            ids = [IDX[(a, w, x)] for x in LOG2_LRS[a]]
            k = int(np.argmin(ref[ids]))
            win = ids[min(max(k - 2, 0), len(ids) - 5):][:5]
            wx = xs[[ids.index(i) for i in win]]
            if 0 < k < len(ids) - 1:    # an optimum at the grid edge is not estimated (as `fit_optimum`)
                out[f"lr* {a} w{w}"] = (lambda m, win=win, wx=wx: quad_vertex(wx, np.log(m[win])), H_LR)
    for a in ARMS:
        inner = [w for w in WIDTHS if f"lr* {a} w{w}" in out]
        if len(inner) > 1:
            lo, hi = out[f"lr* {a} w{inner[0]}"][0], out[f"lr* {a} w{inner[-1]}"][0]
            out[f"drift {a} w{inner[0]}-{inner[-1]}"] = (lambda m, lo=lo, hi=hi: hi(m) - lo(m), H_LR)
    for w in WIDTHS:
        best = {a: min((IDX[(a, w, x)] for x in LOG2_LRS[a]), key=lambda i: ref[i]) for a in ARMS}
        out[f"diff w{w}"] = (lambda m, e=best["engine"], s=best["sp"]: m[e] - m[s], H_LOSS)
    return out


def grad(f, m, h=1e-5):
    g = np.zeros_like(m)
    for i in range(len(m)):
        d = np.zeros_like(m)
        d[i] = h * max(1.0, abs(m[i]))
        g[i] = (f(m + d) - f(m - d)) / (2 * d[i])
    return g


def residualise(Y, C, fold, ec):
    """Per-cell control variate Y - beta'(C - E C), 2-fold cross-fitted: each fold's beta comes from the other fold.
    Returns the adjusted values and the folds' mean beta per cell."""
    out, betas = np.empty_like(Y), np.zeros(C.shape[1:])
    for held in (fold, ~fold):
        for j in range(Y.shape[1]):
            c, y = C[~held, j], Y[~held, j]
            beta = np.linalg.lstsq(c - c.mean(0), y - y.mean(), rcond=None)[0]
            out[held, j] = Y[held, j] - (C[held, j] - ec[j]) @ beta
            betas[j] += beta / 2
    return out, betas


def factor_ci(g, Ya, Yb, indep_a, indep_b, rng, reps=400):
    """Bootstrap-over-seeds 90% interval of the closed-form ratio var_a / var_b (same seed rows)."""
    n, r = Ya.shape[0], []
    for _ in range(reps):
        rows = rng.integers(0, n, n)
        if len(set(rows)) > 2:
            r.append(per_seed_var(g, np.cov(Ya[rows], rowvar=False), indep_a)
                     / per_seed_var(g, np.cov(Yb[rows], rowvar=False), indep_b))
    return np.percentile(r, [5, 95])


def per_seed_var(g, S, independent):
    return float(g @ np.diag(np.diag(S)) @ g) if independent else float(g @ S @ g)


def boot_var(f, Y, independent, rng):
    n = Y.shape[0]
    vals = []
    for _ in range(B):
        if independent:
            rows = rng.integers(0, n, Y.shape)
            m = np.take_along_axis(Y, rows, 0).mean(0)
        else:
            m = Y[rng.integers(0, n, n)].mean(0)
        vals.append(f(m))
    return float(np.var(vals)) * n        # per-seed variance (estimator variance times n)


def main(runs_path, aux_path):
    seeds, Y, C = tables(load(runs_path))
    _, _, A = tables(load(aux_path), "dlogit1")   # aux seeds complete in every cell: E C and its error
    ec, n_aux = A.mean(0), A.shape[0]
    S = len(seeds)
    half = np.arange(S) % 2 == 0
    rng = np.random.default_rng(0)
    ref = Y.mean(0)
    cv1, b1 = residualise(Y, C[..., :1], half, ec[:, :1])
    cv2, b2 = residualise(Y, C, half, ec)
    designs = {"I": (Y, True, None), "P": (Y, False, None), "I+CV(d1)": (cv1, True, (b1, [0])),
               "P+CV(d1)": (cv1, False, (b1, [0])), "I+CV(d1,l0)": (cv2, True, (b2, [0, 1])),
               "P+CV(d1,l0)": (cv2, False, (b2, [0, 1]))}
    print(f"seeds {S} complete ({seeds[0]}..{seeds[-1]}); aux covariate seeds per cell {n_aux}; CV beta 2-fold "
          "cross-fitted (even/odd seeds)")
    print("mean val loss per cell (rows arm/width, cols lr grid):")
    for a in ARMS:
        for w in WIDTHS:
            print(f"  {a:6s} w{w:<4d} " + " ".join(f"{ref[IDX[(a, w, x)]]:.4f}" for x in LOG2_LRS[a])
                  + "   lrs 2^" + ",".join(map(str, LOG2_LRS[a])))
    corr = lambda j, k: np.corrcoef(Y[:, j], C[:, j, k])[0, 1]  # noqa: E731
    print(f"median per-cell corr(val, dlogit1) {np.median([corr(j, 0) for j in range(len(CELLS))]):+.2f}, "
          f"corr(val, loss0) {np.median([corr(j, 1) for j in range(len(CELLS))]):+.2f}")
    print(f"seeds needed include E C's aux error (n_aux={n_aux}); n=-1: that floor alone exceeds the target")
    print("\nestimand            value   | per-seed sd and seeds n for 95% CI half-width h (closed form / bootstrap);"
          " factor = var_I / var_design")
    rows = []
    for name, (f, h) in estimators(ref).items():
        val = f(ref)
        line = f"{name:16s} {val:+8.3f} |"
        base = None
        for dname, (Yd, indep, cv) in designs.items():
            Ye = Yd
            Sig = np.cov(Ye, rowvar=False)
            g = grad(f, Ye.mean(0))
            cf = per_seed_var(g, Sig, indep)
            bs = boot_var(f, Ye, indep, rng)
            floor = 0.0      # estimator variance from E C's aux-sample error (independent of n)
            if cv is not None:
                beta, ks = cv
                floor = float(np.var((A[:, :, ks] * beta[None]).sum(2) @ g, ddof=1)) / n_aux
            if dname == "I":
                base = (cf, bs)
            room = h ** 2 / Z ** 2 - floor
            n_cf, n_bs = (math.ceil(v / room) if room > 0 else -1 for v in (cf, bs))
            ci = factor_ci(g, Y, Ye, True, indep, rng) if dname != "I" else (1.0, 1.0)
            line += f" {dname}: n={n_cf}/{n_bs} x{base[0] / cf:.1f}/{base[1] / bs:.1f} [{ci[0]:.1f},{ci[1]:.1f}];"
            rows.append({"estimand": name, "design": dname, "value": val, "var_cf": cf, "var_boot": bs,
                         "n_cf": n_cf, "n_boot": n_bs, "factor_cf": base[0] / cf, "factor_boot": base[1] / bs,
                         "factor_ci90": list(map(float, ci)), "aux_floor_var": floor})
        print(line.replace("; ", ";\n" + " " * 27))
    json.dump(rows, open("summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
