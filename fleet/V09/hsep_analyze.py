"""F200-V09 analysis: the pre-registered H-SEP checks on the (lr, D) risk grid (see PREREG.md)."""
import json
import math
import sys

import numpy as np


def optima(risk, lrs, steps):
    """{k: eta*} at every D whose argmin is interior by >= 2 grid points and whose 5-point fit is convex."""
    found = {}
    for k in range(len(steps)):
        col = risk[:, k]
        j = int(np.argmin(col))
        if j < 2 or j > len(lrs) - 3 or not np.all(np.isfinite(col[j - 2:j + 3])):
            continue
        x = np.log(lrs[j - 2:j + 3])
        c2, c1, _ = np.polyfit(x, col[j - 2:j + 3], 2)
        vertex = -c1 / (2 * c2)
        if c2 > 0 and x[0] <= vertex <= x[-1]:
            found[k] = math.exp(vertex)
    return found


def slope(found, steps):
    if len(found) < 2:
        return float("nan")
    return float(np.polyfit(np.log([steps[k] for k in found]), np.log(list(found.values())), 1)[0])


def slice_fit(risk, lrs, m, eta_c):
    """Linear (a, b) and NL = |c| eta_c / |b_quad| on the fixed-T anti-diagonal j + k = m, or None."""
    pts = [(lrs[j], risk[j, m - j]) for j in range(len(lrs))
           if 0 <= m - j < risk.shape[1] and eta_c / 4.001 <= lrs[j] <= 4.001 * eta_c and np.isfinite(risk[j, m - j])]
    if len(pts) < 4:
        return None
    tau, r = np.array(pts).T
    b, a = np.polyfit(tau, r, 1)
    c, bq, _ = np.polyfit(tau, r, 2)
    return {"a": float(a), "b": float(b), "NL": float(abs(c) * eta_c / abs(bq)), "n": len(pts),
            "resid": float(np.max(np.abs(a + b * tau - r) / r))}


def pipeline(risk, lrs, steps, min_points=4):
    found = optima(risk, lrs, steps)
    out = {"n_optima": len(found), "eta_star": {steps[k]: v for k, v in found.items()}, "gamma_meas": slope(found, steps)}
    if len(found) < 2:
        return out | {"fail": "fewer than two interior optima"}
    t0 = lrs[0] * steps[0]
    m_star = {k: 2 * math.log2(eta * steps[k] / t0) for k, eta in found.items()}

    def fit(m):
        nearest = min(found, key=lambda k: abs(m_star[k] - m))
        return slice_fit(risk, lrs, m, found[nearest])

    lo, hi = math.floor(min(m_star.values())), math.ceil(max(m_star.values()))
    while hi - lo < 4:
        lo, hi = lo - 1, hi + 1
    fits = {m: fit(m) for m in range(lo, hi + 1)}
    out["slices"] = {f"{t0 * 2 ** (m / 2):.4g}": f for m, f in fits.items()}
    dense = [m for m, f in fits.items() if f and f["n"] >= min_points]
    if min_points > 4 and len(dense) >= 2:   # exploratory (post hoc): horizons = outermost well-populated slices
        lo, hi = dense[0], dense[-1]
    ends = [fits[lo], fits[hi]]
    out["horizons"] = [t0 * 2 ** (lo / 2), t0 * 2 ** (hi / 2)]
    if any(f is None or f["a"] <= 0 or f["b"] <= 0 for f in ends):
        return out | {"fail": "a or b not positive (or too few points) at a horizon"}
    span = (hi - lo) / 2 * math.log(2)
    pi = -math.log(ends[1]["a"] / ends[0]["a"]) / span
    sigma = math.log(ends[1]["b"] / ends[0]["b"]) / span
    ratios = []
    for k, eta in found.items():
        below = math.floor(m_star[k])
        f0, f1 = fits.get(below), fits.get(below + 1)
        if f0 and f1 and min(f0["a"], f0["b"], f1["a"], f1["b"]) > 0:
            w = m_star[k] - below
            ratios.append((1 - w) * math.log(f0["a"] / f0["b"]) + w * math.log(f1["a"] / f1["b"]) - math.log(eta))
    return out | {"pi": pi, "sigma": sigma, "gamma_pred": -(pi + sigma) / (1 + pi + sigma),
                  "NL_horizons": [ends[0]["NL"], ends[1]["NL"]],
                  "ratio_pred": (1 + sigma) / pi if pi > 0 else float("nan"),
                  "ratio_meas": math.exp(np.mean(ratios)) if ratios else float("nan")}


def verdict(mean, seeds):
    if "fail" in mean:
        return "FAILS (C1: " + mean["fail"] + ")"
    slopes = [s["gamma_meas"] for s in seeds if math.isfinite(s["gamma_meas"])]
    se = float(np.std(slopes, ddof=1) / math.sqrt(len(slopes))) if len(slopes) > 1 else float("nan")
    mean["gamma_meas_se"] = se
    failed = []
    if max(mean["NL_horizons"]) > 0.2:
        failed.append("C1")
    if not abs(mean["gamma_pred"] - mean["gamma_meas"]) <= max(0.05, 2 * se):
        failed.append("C2")
    if not abs(mean["ratio_meas"] / mean["ratio_pred"] - 1) <= 0.25:
        failed.append("C3")
    return "HOLDS" if not failed else "FAILS (" + ", ".join(failed) + ")"


if __name__ == "__main__":
    report = {}
    min_points = 4
    if sys.argv[1] == "--min-points":   # exploratory, not pre-registered
        min_points = int(sys.argv[2])
        del sys.argv[1:3]
    for path in sys.argv[1:]:
        data = json.load(open(path))
        risk = np.array(data["risk"], dtype=float)
        risk[~np.isfinite(risk)] = np.inf
        lrs, steps = np.array(data["lrs"]), data["steps"]
        mean = pipeline(risk.mean(0), lrs, steps, min_points)
        seeds = [pipeline(r, lrs, steps, min_points) for r in risk]
        mean["verdict"] = verdict(mean, seeds)
        mean["per_seed"] = [{key: s.get(key) for key in ("gamma_meas", "gamma_pred", "pi", "sigma", "ratio_meas",
                                                         "ratio_pred", "fail")} for s in seeds]
        report[f"{data['task']}/{data['opt']}"] = mean
    print(json.dumps(report, indent=1))
