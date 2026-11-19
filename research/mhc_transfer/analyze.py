"""The pre-registered fits and verdicts (PREREGISTRATION.md), the assumption probes and the raw lines.

    python research/mhc_transfer/analyze.py OUT [--raw]
"""
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

L0, W0, DEPTHS, WIDTHS, WINDOW = 4, 64, (4, 8, 16, 32), (64, 128, 256), 2
SEEDS, CONTROL_SEEDS = (10, 11, 12), (20, 21, 22)
DIVERGED = math.log(256)
REGRET_MAX, DRIFT_MAX = 0.01, 0.5


def load(out):
    path = Path(out)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# A cell is (study, arm, width, depth); its scanned coordinate is log2_lr (lr), branch (branch, control) or gate (gate).
COORD = {"lr": "log2_lr", "branch": "branch", "control": "branch", "gate": "gate"}


def base_lr(rows):
    """The base lr of the factor scans: the L = 4 lr scan's seed-mean optimum rounded to the octave grid."""
    return round(fit_optimum(curve(cell_rows(rows, "lr", "engine", W0, L0)))[0])


def cell_rows(rows, study, arm, width, depth, lr=None):
    """Rows of a cell; at (W0, L0) every arm's lr cell is the engine's (the arms coincide there)."""
    if study == "lr" and (width, depth) == (W0, L0):
        arm = "engine"
    seeds = CONTROL_SEEDS if study == "control" else SEEDS
    delta = -1.0 if study == "control" else 0.0

    def keep(r):
        if (r["arm"], r["width"], r["depth"], r["branch_delta"], r["gate_delta"]) != (arm, width, depth, delta, 0.0):
            return False
        if r["seed"] not in seeds:
            return False
        if study == "lr":
            return r["branch"] == 0 and r["gate"] == 0
        on_lr = r["log2_lr"] == (base_lr(rows) if lr is None else lr)
        return on_lr and (r["gate"] == 0 if study in ("branch", "control") else r["branch"] == 0)
    return [r for r in rows if keep(r)]


def curve(rows, key="val", study="lr"):
    by_x = {}
    for r in rows:
        by_x.setdefault(r[COORD[study]], []).append(DIVERGED if r[key] is None else r[key])
    return {x: statistics.mean(v) for x, v in sorted(by_x.items())}


def window(c):
    xs = sorted(c)
    i = xs.index(min(c, key=c.get))
    return xs[max(0, i - WINDOW):i + WINDOW + 1], xs[i]


def fit_optimum(c):
    """Vertex of a quadratic over the argmin and WINDOW grid points either side; (vertex, flag). Clamped to the window
    and flagged when not convex or outside; the argmin, flagged, with fewer than 3 points."""
    pts, best = window(c)
    if len(pts) < 3:
        return best, "edge"
    a, b, _ = np.polyfit(pts, [c[x] for x in pts], 2)
    if a <= 0:
        return best, "concave"
    x = -b / (2 * a)
    return min(max(x, pts[0]), pts[-1]), "" if pts[0] <= x <= pts[-1] else "clamped"


def regret(c, x):
    """Loss of the seed-mean curve's quadratic (over the optimum's window) at x over its minimum; flag when x is
    outside the window (the quadratic extrapolated) or the fit is not convex."""
    pts, best = window(c)
    if len(pts) < 3:
        return None, "edge"
    q = np.poly1d(np.polyfit(pts, [c[p] for p in pts], 2))
    if q.coefficients[0] <= 0:
        return c.get(round(x), math.nan) - c[best], "concave"
    return q(x) - q(-q.coefficients[1] / (2 * q.coefficients[0])), "" if pts[0] <= x <= pts[-1] else "extrapolated"


def ols(xs, ys):
    """Slope and its OLS standard error."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    sxx = ((x - x.mean()) ** 2).sum()
    slope = ((x - x.mean()) * (y - y.mean())).sum() / sxx
    resid = y - y.mean() - slope * (x - x.mean())
    return slope, math.sqrt((resid ** 2).sum() / (len(x) - 2) / sxx)


def optima(rows, study, arm, axis, key="val"):
    """Per-(size, seed) optima and the seed-mean-curve optimum per size, along depth (width W0) or width (depth L0)."""
    sizes = DEPTHS if axis == "depth" else WIDTHS
    per_seed, mean_opt, flags = [], {}, []
    seeds = CONTROL_SEEDS if study == "control" else SEEDS
    for s in sizes:
        w, d = (W0, s) if axis == "depth" else (s, L0)
        own = cell_rows(rows, study, arm, w, d)
        if len({r[COORD[study]] for r in own}) < 3:        # a factor scan's k = 0 runs alone are not a cell
            continue
        mean_opt[s] = fit_optimum(curve(own, key, study))
        for seed in seeds:
            mine = [r for r in own if r["seed"] == seed]
            if not mine:
                continue
            o, flag = fit_optimum(curve(mine, key, study))
            per_seed.append((s, seed, o))
            flags += [f"{axis}{s}s{seed}:{flag}"] if flag else []
    return per_seed, mean_opt, flags


def slope_fit(per_seed, base):
    if len({s for s, _, _ in per_seed}) < 2:
        return None
    return ols([math.log2(s / base) for s, _, _ in per_seed], [o for _, _, o in per_seed])


def drift_report(rows, key):
    print(f"\n### base-lr optimum drift ({key}; octaves of lr; D = fitted drift over the axis' full range)\n")
    print("| arm | axis | sizes | slope / doubling | SE | D (total) | SE(D) | seed-mean optima | regret at the largest size "
          "(nats) | verdict |\n|---|---|---|---|---|---|---|---|---|---|")
    lr_star = fit_optimum(curve(cell_rows(rows, "lr", "engine", W0, L0), key))[0]
    for arm, axis in (("engine", "depth"), ("analogy", "depth"), ("mup", "depth"), ("engine", "width")):
        per_seed, mean_opt, flags = optima(rows, "lr", arm, axis, key)
        fit = slope_fit(per_seed, L0 if axis == "depth" else W0)
        if fit is None:
            continue
        b, se = fit
        top = max(mean_opt)
        span = math.log2(top / (L0 if axis == "depth" else W0))
        w, d = (W0, top) if axis == "depth" else (top, L0)
        r, rflag = regret(curve(cell_rows(rows, "lr", arm, w, d), key), lr_star)
        if se * span > DRIFT_MAX:
            v = "underpowered"
        else:
            v = "pass" if abs(b * span) <= DRIFT_MAX and r is not None and r <= REGRET_MAX else "fail"
        opts = " ".join(f"{s}:{o:+.2f}{'(' + f + ')' if f else ''}" for s, (o, f) in mean_opt.items())
        print(f"| {arm} | {axis} | {','.join(map(str, mean_opt))} | {b:+.3f} | {se:.3f} | {b * span:+.2f} | "
              f"{se * span:.2f} | {opts} | {r:.4f}{' ' + rflag if rflag else ''} | {v} |")
        if flags:
            print(f"|  | flagged per-seed fits: {' '.join(flags)} |||||||||")
    print(f"\n(L = 4 lr optimum transferred: 2^{lr_star:.2f}; regret = seed-mean quadratic at it minus its minimum)")


PREDICTED = {"branch": -1.0, "gate": 0.0, "control": -1.0}     # the engine's exponent (init and lr / lr)
DECLARED = {"branch": -1.0, "gate": 0.0, "control": -2.0}      # the arm's own exponent in the scanned coordinates


def verdict(measured, se, predicted):
    if se > 0.25:
        return "underpowered (SE > 1/4)"
    return "pass" if abs(measured - predicted) <= 2 * se else "fail"


def exponent_report(rows, key):
    print(f"\n### factor exponents along depth ({key}; base lr 2^{base_lr(rows)})\n")
    print("| factor | declared | slope of k* | SE | measured | engine | CompleteP / DeepSeek | muP | vs engine | vs "
          "declared | per-depth seed-mean k* | per-seed slopes |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for study in ("branch", "gate", "control"):
        per_seed, mean_opt, flags = optima(rows, study, "engine", "depth", key)
        fit = slope_fit(per_seed, L0)
        if fit is None:
            continue
        b, se = fit
        seeds = CONTROL_SEEDS if study == "control" else SEEDS
        seed_slopes = [ols([math.log2(s / L0) for s, s2, _ in per_seed if s2 == q],
                           [o for _, s2, o in per_seed if s2 == q])[0] for q in seeds
                       if len({s for s, s2, _ in per_seed if s2 == q}) > 2]
        m = DECLARED[study] + b
        opts = " ".join(f"{s}:{o:+.2f}{'(' + f + ')' if f else ''}" for s, (o, f) in mean_opt.items())
        print(f"| {study} | {DECLARED[study]:+g} | {b:+.3f} | {se:.3f} | {m:+.3f} | {PREDICTED[study]:+g} | "
              f"{PREDICTED[study]:+g} | 0 | {verdict(m, se, PREDICTED[study])} | {verdict(m, se, DECLARED[study])} | "
              f"{opts} | " + " ".join(f"{x:+.2f}" for x in seed_slopes) + " |")
        if flags:
            print(f"|  | flagged per-seed fits: {' '.join(flags)} |||||||||||")


def flatness(rows):
    """Not-flat check at the smallest size of each scan: a convex in-window vertex, and the curve 2 grid points either
    side of the argmin above it by more than 2 SE (paired over seeds)."""
    print("\n### not-flat check (val rise 2 grid points from the argmin, mean ± SE over seeds)\n")
    for study, arm, w, d in (("lr", "engine", W0, L0), ("branch", "engine", W0, L0), ("gate", "engine", W0, L0),
                             ("control", "engine", W0, L0)):
        own = cell_rows(rows, study, arm, w, d)
        if not own:
            continue
        c = curve(own, "val", study)
        xs = sorted(c)
        best = min(c, key=c.get)
        val = {(r[COORD[study]], r["seed"]): r["val"] or DIVERGED for r in own}
        seeds = sorted({r["seed"] for r in own})
        rises = []
        for x in (best - 2, best + 2):
            if x in c:
                diff = [val[x, s] - val[best, s] for s in seeds]
                rises.append((x, statistics.mean(diff), statistics.stdev(diff) / math.sqrt(len(diff))))
        vertex, flag = fit_optimum(c)
        flat = bool(flag) or len(rises) < 2 or any(m <= 2 * se for _, m, se in rises)
        print(f"{study} L={d}: grid {xs[0]:+g}..{xs[-1]:+g}, argmin {best:+g}, vertex {vertex:+.2f}"
              f"{' ' + flag if flag else ''}; " + "; ".join(f"{x:+g}: {m:+.4f} ± {se:.4f}" for x, m, se in rises)
              + f" -> {'FLAT' if flat else 'not flat'}")


def probe_table(rows):
    """Seed-mean probes of the engine arm at the base lr (branch = gate = 0) per depth and checkpoint."""
    print("\n### probes (engine arm, base lr, branch = gate = 0; seed means; mean over sublayers)\n")
    print("| L | step | alpha pre/post/res | A mean | C mean | C spread | M - J/n RMS | M diag | min M | row defect "
          "(backward) | col defect | stream disagreement | branch pair cos | change sum ratio | change pair cos |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    lr = base_lr(rows)
    for d in DEPTHS:
        own = [r for r in cell_rows(rows, "branch", "engine", W0, d, lr) if r["branch"] == 0 and r["probes"]]
        if not own:
            continue
        for i, p0 in enumerate(own[0]["probes"]):
            ps = [r["probes"][i] for r in own]
            sub = lambda f: statistics.mean(statistics.mean(f(s) for s in p["sublayers"]) for p in ps)
            alphas = [sub(lambda s, j=j: s["alpha"][j]) for j in range(3)]
            coh = lambda f: statistics.mean(p["change_coherence"][f] for p in ps) if p0["change_coherence"] else math.nan
            print(f"| {d} | {p0['step']} | " + "/".join(f"{a:.4f}" for a in alphas) +
                  f" | {sub(lambda s: s['A_mean']):.3f} | {sub(lambda s: s['C_mean']):.3f} | "
                  f"{sub(lambda s: s['C_spread']):.4f} | {sub(lambda s: s['M_from_uniform']):.4f} | "
                  f"{sub(lambda s: s['M_diag']):.4f} | {sub(lambda s: s['M_min']):.4f} | "
                  f"{sub(lambda s: s['row_defect']):.2e} | {sub(lambda s: s['col_defect']):.2e} | "
                  f"{sub(lambda s: s['stream_disagreement']):.4f} | "
                  f"{statistics.mean(p['branch_corr'] for p in ps):.4f} | {coh('sum_ratio'):.3f} | "
                  f"{coh('pair_cos'):.4f} |")
    print("\nend-of-run eps / RMS sqrt(v) per parameter class (seed max; > 1: the update is eps-dominated):")
    for d in DEPTHS:
        own = [r for r in cell_rows(rows, "branch", "engine", W0, d, lr) if r["branch"] == 0 and r["eps_ratio"]]
        if own:
            ratio = {c: max(r["eps_ratio"][c] for r in own) for c in own[0]["eps_ratio"]}
            print(f"L={d}: " + ", ".join(f"{c} {x:.2g}" for c, x in sorted(ratio.items(), key=lambda t: -t[1]) if x > 1e-2))


def probe_slopes(rows):
    """End-of-training log-log slopes in L of the pre-registered probes (engine arm, base lr)."""
    print("\n### end-of-training probe slopes in L (engine arm, base lr; values per L)\n")
    lr = base_lr(rows)
    probes = {"stream disagreement": lambda p: statistics.mean(s["stream_disagreement"] for s in p["sublayers"]),
              "M - J/n RMS": lambda p: statistics.mean(s["M_from_uniform"] for s in p["sublayers"]),
              "row defect": lambda p: statistics.mean(s["row_defect"] for s in p["sublayers"]),
              "C spread": lambda p: statistics.mean(s["C_spread"] for s in p["sublayers"]),
              "|branch pair cos|": lambda p: abs(p["branch_corr"]),
              "change sum ratio": lambda p: p["change_coherence"]["sum_ratio"]}
    for name, f in probes.items():
        v, ds = [], []
        for d in DEPTHS:
            own = [r for r in cell_rows(rows, "branch", "engine", W0, d, lr) if r["branch"] == 0 and r["probes"]]
            if own:
                v.append(statistics.mean(f(r["probes"][-1]) for r in own))
                ds.append(d)
        line = f"{name}: " + " ".join(f"L{d}={x:.4g}" for d, x in zip(ds, v))
        if len(v) >= 3 and min(v) > 0:
            s, se = ols([math.log2(d / L0) for d in ds], [math.log2(x) for x in v])
            line += f"; slope {s:+.3f} ± {se:.3f}"
        print(line)


def raw(rows):
    print("\n### every run (arm width L lr branch(delta) gate seed val test train-last-50 secs status)\n")
    for r in sorted(rows, key=lambda r: (r["arm"], r["width"], r["depth"], r["branch_delta"], r["log2_lr"],
                                         r["branch"], r["gate"], r["seed"])):
        val = lambda x: "None" if x is None else f"{x:.4f}"
        print(f"{r['arm']} w={r['width']} L={r['depth']} lr=2^{r['log2_lr']:g} b={r['branch']:+g}({r['branch_delta']:+g}) "
              f"g={r['gate']:+g} seed={r['seed']} val={val(r['val'])} test={val(r['test'])} "
              f"train50={val(r['train_last50'])} {r['secs']}s {r['status']}")


if __name__ == "__main__":
    data = load(sys.argv[1])
    for k in ("val", "test"):
        drift_report(data, k)
        exponent_report(data, k)
    flatness(data)
    probe_table(data)
    probe_slopes(data)
    if "--raw" in sys.argv:
        raw(data)
