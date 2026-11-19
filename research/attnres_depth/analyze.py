"""Optimum, drift and regret per cell (PREREGISTRATION.md, "Analysis"); prints the report's tables.

    python research/attnres_depth/analyze.py OUT
"""
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

WINDOW = 2              # fit points: the argmin and WINDOW grid points (half octaves) either side
DIVERGED = math.log(256)
L0 = 4


def load(out):
    path = Path(out)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def rows_of(rows, model, arm, depth):
    """L0 rows serve every arm (the arms coincide there)."""
    arm = "engine" if depth == L0 else arm
    return [r for r in rows if (r["model"], r["arm"], r["depth"]) == (model, arm, depth) and not r.get("branch")]


def curve_of(rows, key="val"):
    by_lr = {}
    for r in rows:
        by_lr.setdefault(r["log2_lr"], []).append(DIVERGED if r[key] is None else r[key])
    return {lr: statistics.mean(v) for lr, v in sorted(by_lr.items())}


def mean_curve(rows, model, arm, depth, key="val"):
    return curve_of(rows_of(rows, model, arm, depth), key)


def fit_optimum(curve):
    """Vertex of a quadratic in log2 lr over the argmin's window; (vertex, fitted minimum, quadratic, flag). The vertex
    is clamped to the window, flagged, when the fit is not convex or falls outside."""
    lrs = sorted(curve)
    i = lrs.index(min(curve, key=curve.get))
    pts = lrs[max(0, i - WINDOW):i + WINDOW + 1]
    if len(pts) < 3:
        return lrs[i], curve[lrs[i]], None, "edge"
    a, b, c = np.polyfit(pts, [curve[x] for x in pts], 2)
    if a <= 0:
        return lrs[i], curve[lrs[i]], None, "concave"
    x = -b / (2 * a)
    flag = "" if pts[0] <= x <= pts[-1] else "clamped"
    x = min(max(x, pts[0]), pts[-1])
    return x, float(np.polyval((a, b, c), x)), (a, b, c), flag


def loss_at(curve, fit, x):
    """The fitted loss at log2 lr x inside the fit window, else the curve linearly interpolated (flat beyond it)."""
    lrs = sorted(curve)
    if fit[2] is not None and min(curve, key=curve.get) - WINDOW * 0.5 <= x <= min(curve, key=curve.get) + WINDOW * 0.5:
        return float(np.polyval(fit[2], x))
    return float(np.interp(x, lrs, [curve[v] for v in lrs]))


def seed_optima(rows, key="val"):
    return [fit_optimum(curve_of([r for r in rows if r["seed"] == s], key))[0] for s in sorted({r["seed"] for r in rows})]


def summary(rows, model, arm, depth, key="val"):
    own, base = rows_of(rows, model, arm, depth), rows_of(rows, model, arm, L0)
    curve, base_curve = curve_of(own, key), curve_of(base, key)
    fit, base_fit = fit_optimum(curve), fit_optimum(base_curve)
    seeds, base_seeds = seed_optima(own, key), seed_optima(base, key)
    se = math.sqrt(statistics.variance(seeds) / len(seeds) + statistics.variance(base_seeds) / len(base_seeds))
    transferred = base_fit[0]
    return {"model": model, "arm": arm, "depth": depth, "opt": fit[0], "flag": fit[3], "min": fit[1],
            "drift": fit[0] - base_fit[0], "seed_drift": statistics.mean(seeds) - statistics.mean(base_seeds),
            "se": se, "regret": loss_at(curve, fit, transferred) - fit[1], "grid": sorted(curve),
            "diverged": sum(r["val"] is None for r in own)}


def verdict(s):
    if abs(s["drift"]) <= 0.5:
        return "pass" if abs(s["drift"]) + 2 * s["se"] <= 0.5 or s["depth"] == L0 else "pass (within 2 SE of 1/2)"
    return "miss" if abs(s["drift"]) - 2 * s["se"] > 0.5 else "miss (within 2 SE of 1/2)"


def branch_scan(rows):
    """Post-hoc: optimal branch-output factor k (octaves, on top of the engine) per model and depth, at the scan's lr;
    its shift from L0 is the depth exponent the data prefer x log2(L/L0)."""
    from branch_scan import LR
    print("\n### branch-output scan (post-hoc; k = log2 factor on wo, w2 init and lr over the engine; seed-mean val)\n")
    print("| model | L | k* | SE | shift from L0 | implied depth exponent | val at k = 0 | val at k* | val per k |\n"
          "|---|---|---|---|---|---|---|---|---|")
    base = {}
    for model in ("prenorm", "attnres"):
        for depth in (L0, 16):
            own = [r for r in rows if (r["model"], r["arm"], r["depth"], r["log2_lr"]) == (model, "engine", depth, LR[model])]
            ks = {r.get("branch", 0) for r in own}
            if len(ks) < 3:
                continue
            byk = lambda rs: {k: statistics.mean(DIVERGED if r["val"] is None else r["val"] for r in rs
                                                 if r.get("branch", 0) == k) for k in sorted(ks)}
            curve = byk(own)
            fit = fit_optimum(curve)
            seeds = [fit_optimum(byk([r for r in own if r["seed"] == s]))[0] for s in (0, 1, 2)]
            se = statistics.stdev(seeds) / math.sqrt(3)
            if depth == L0:
                base[model] = (fit[0], se)
                shift, expo = "", ""
            else:
                d = fit[0] - base[model][0]
                dse = math.sqrt(se ** 2 + base[model][1] ** 2)
                shift = f"{d:+.2f} ± {dse:.2f}"
                expo = f"{d / math.log2(depth / L0):+.2f} ± {dse / math.log2(depth / L0):.2f}"
            print(f"| {model} | {depth} | {fit[0]:+.2f}{' ' + fit[3] if fit[3] else ''} | {se:.2f} | {shift} | {expo} | "
                  f"{curve[0]:.4f} | {fit[1]:.4f} | " + " ".join(f"{k:+g}:{v:.4f}" for k, v in curve.items()) + " |")


def main():
    rows = load(sys.argv[1])
    cells = sorted({(r["model"], r["arm"], r["depth"]) for r in rows if r["depth"] != L0})
    for key in ("val", "test"):
        print(f"\n### {key}\n\n| model | arm | L | optimum log2 lr | drift (oct) | SE | seed-mean drift | regret (nats) "
              f"| verdict | fit | grid | diverged |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for model in ("prenorm", "attnres"):
            base = summary(rows, model, "engine", L0, key) if rows_of(rows, model, "engine", L0) else None
            if base:
                print(f"| {model} | all (shared) | {L0} | {base['opt']:.2f} | 0 | | | 0 | | {base['flag']} | "
                      f"{base['grid'][0]}..{base['grid'][-1]} | {base['diverged']} |")
            for m, arm, depth in cells:
                if m != model:
                    continue
                s = summary(rows, model, arm, depth, key)
                print(f"| {model} | {arm} | {depth} | {s['opt']:.2f} | {s['drift']:+.2f} | {s['se']:.2f} | "
                      f"{s['seed_drift']:+.2f} | {s['regret']:.4f} | {verdict(s)} | {s['flag']} | "
                      f"{s['grid'][0]}..{s['grid'][-1]} | {s['diverged']} |")
    branch_scan(rows)
    print("\n### raw (seed-mean val / test per grid point)\n")
    for model, arm, depth in sorted({(r["model"], r["arm"], r["depth"]) for r in rows if not r.get("branch")}):
        own = rows_of(rows, model, arm, depth)
        v, t = curve_of(own), curve_of(own, "test")
        print(f"{model} {arm} L={depth}: " + "  ".join(f"{lr:+.1f}:{v[lr]:.4f}/{t[lr]:.4f}" for lr in v))


if __name__ == "__main__":
    main()
