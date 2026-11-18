"""The pre-registered fit and verdicts (PREREGISTRATION.md, "Fit" and "Pass"), the assumption probes, and the raw lines.

    python research/branch_depth_exponent/analyze.py OUT
"""
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

L0, DEPTHS, WINDOW = 4, (4, 8, 16, 32), 2
DIVERGED = math.log(256)
ARMS = (("attnres", 0.0, (10, 11, 12)), ("prenorm", 0.0, (10, 11, 12)), ("prenorm", -1.0, (20, 21, 22)))
ENGINE = {"attnres": 0.0, "prenorm": -1.0}          # the engine's branch-output depth exponent (init and lr)
COMPLETEP = {"attnres": -1.0, "prenorm": -1.0}      # CompleteP alpha = 1 (by analogy on attnres)


def load(out):
    path = Path(out)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def cell_rows(rows, model, delta, depth):
    return [r for r in rows if (r["model"], r["delta"], r["depth"]) == (model, delta, depth)]


def curve(rows, key="val"):
    by_k = {}
    for r in rows:
        by_k.setdefault(r["k"], []).append(DIVERGED if r[key] is None else r[key])
    return {k: statistics.mean(v) for k, v in sorted(by_k.items())}


def fit_optimum(c):
    """Vertex of a quadratic over the argmin and WINDOW grid points either side; (vertex, flag). Clamped to the window
    and flagged when not convex or outside; the argmin, flagged, with fewer than 3 points."""
    ks = sorted(c)
    i = ks.index(min(c, key=c.get))
    pts = ks[max(0, i - WINDOW):i + WINDOW + 1]
    if len(pts) < 3:
        return ks[i], "edge"
    a, b, _ = np.polyfit(pts, [c[k] for k in pts], 2)
    if a <= 0:
        return ks[i], "concave"
    x = -b / (2 * a)
    return min(max(x, pts[0]), pts[-1]), "" if pts[0] <= x <= pts[-1] else "clamped"


def ols(xs, ys):
    """Slope and its OLS standard error."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    sxx = ((x - x.mean()) ** 2).sum()
    slope = ((x - x.mean()) * (y - y.mean())).sum() / sxx
    resid = y - y.mean() - slope * (x - x.mean())
    return slope, math.sqrt((resid ** 2).sum() / (len(x) - 2) / sxx)


def verdict(measured, se, predicted):
    if se > 0.25:
        return "underpowered (SE > 1/4)"
    return "pass" if abs(measured - predicted) <= 2 * se else "fail"


def exponent(rows, arm, key="val"):
    model, delta, seeds = arm
    per_seed, mean_opt, flags = [], {}, []
    for d in DEPTHS:
        own = cell_rows(rows, model, delta, d)
        if not own:
            continue
        mean_opt[d] = fit_optimum(curve(own, key))
        for s in seeds:
            opt, flag = fit_optimum(curve([r for r in own if r["seed"] == s], key))
            per_seed.append((d, s, opt))
            flags += [f"L{d}s{s}:{flag}"] if flag else []
    if len(mean_opt) < 3:
        return None
    slope, se = ols([math.log2(d / L0) for d, _, _ in per_seed], [k for _, _, k in per_seed])
    seed_slopes = [ols([math.log2(d / L0) for d, s2, _ in per_seed if s2 == s],
                       [k for _, s2, k in per_seed if s2 == s])[0] for s in seeds]
    mean_slope = ols([math.log2(d / L0) for d in mean_opt], [o for o, _ in mean_opt.values()])[0]
    declared = ENGINE[model] + delta
    return {"model": model, "delta": delta, "declared": declared, "slope": slope, "se": se,
            "measured": declared + slope, "mean_curve_slope": mean_slope, "seed_slopes": seed_slopes,
            "per_seed": per_seed, "mean_opt": mean_opt, "flags": flags}


def report_exponents(rows):
    for key in ("val", "test"):
        print(f"\n### branch-output depth exponent ({key})\n\n| model | arm | declared | slope of k* | SE | measured "
              f"exponent | engine | CompleteP | vs engine | vs CompleteP | vs declared | seed-mean-curve slope | "
              f"per-seed slopes |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in ARMS:
            e = exponent(rows, arm, key)
            if e is None:
                continue
            name = "engine" if not arm[1] else f"control (engine {arm[1]:+g})"
            print(f"| {e['model']} | {name} | {e['declared']:+g} | {e['slope']:+.3f} | {e['se']:.3f} | "
                  f"{e['measured']:+.3f} | {ENGINE[e['model']]:+g} | {COMPLETEP[e['model']]:+g} | "
                  f"{verdict(e['measured'], e['se'], ENGINE[e['model']])} | "
                  f"{verdict(e['measured'], e['se'], COMPLETEP[e['model']])} | "
                  f"{verdict(e['measured'], e['se'], e['declared'])} | {e['mean_curve_slope']:+.3f} | "
                  + " ".join(f"{s:+.2f}" for s in e["seed_slopes"]) + " |")
        print("\nper-depth optima k* (seed-mean curve; per-seed):")
        for arm in ARMS:
            e = exponent(rows, arm, key)
            if e is None:
                continue
            for d, (o, flag) in e["mean_opt"].items():
                seeds = " ".join(f"{k:+.2f}" for d2, _, k in e["per_seed"] if d2 == d)
                print(f"  {arm[0]} delta={arm[1]:+g} L={d}: {o:+.2f}{' ' + flag if flag else ''}; {seeds}")
            if e["flags"]:
                print(f"  {arm[0]} delta={arm[1]:+g} flagged per-seed fits: {' '.join(e['flags'])}")


def probe_summary(rows):
    """Seed-mean probes at each arm's L0 centre k, per depth and checkpoint."""
    print("\n### assumption probes (engine arms, k = the L = 4 centre; seed means; reads with n >= 2)\n")
    print("| model | L | k | step | n_eff/n (all reads) | n x max weight | n x newest | source cos | read/source RMS | "
          "final read n_eff/n | final read cos | write coherence (sum ratio) | pair cos of block changes | write-input "
          "cos | final change |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for model, delta, seeds in ARMS:
        if delta:
            continue
        base = cell_rows(rows, model, delta, L0)
        if not base:
            continue
        k = round(fit_optimum(curve(base))[0])
        for d in DEPTHS:
            own = [r for r in cell_rows(rows, model, delta, d) if r["k"] == k and r["status"] == "complete"]
            if not own:
                continue
            for i, p0 in enumerate(own[0]["probes"]):
                ps = [r["probes"][i] for r in own]
                m = lambda f: statistics.mean(f(p) for p in ps)
                reads = lambda f: m(lambda p: statistics.mean(f(x) for x in p["reads"]) if p["reads"] else math.nan)
                last = lambda f: m(lambda p: f(p["reads"][-1]) if p["reads"] else math.nan)
                neff = lambda x: math.exp(x["entropy"] * math.log(x["n"])) / x["n"]
                coh = lambda f: m(lambda p: p["write_coherence"][f]) if p0["write_coherence"] else math.nan
                print(f"| {model} | {d} | {k:+d} | {p0['step']} | {reads(neff):.3f} | {reads(lambda x: x['conc']):.2f} | "
                      f"{reads(lambda x: x['newest']):.2f} | {reads(lambda x: x['cos']):.3f} | "
                      f"{reads(lambda x: x['read_over_source']):.3f} | {last(neff):.3f} | {last(lambda x: x['cos']):.3f} | "
                      f"{coh('sum_ratio'):.3f} | {coh('pair_cos'):.3f} | {m(lambda p: p['write_input_cos']):.3f} | "
                      f"{m(lambda p: p['final_change']):.3f} |")


def raw(rows):
    print("\n### raw (seed-mean val / test per k)\n")
    for model, delta, _ in ARMS:
        for d in DEPTHS:
            own = cell_rows(rows, model, delta, d)
            if own:
                v, t = curve(own), curve(own, "test")
                print(f"{model} delta={delta:+g} L={d}: " + "  ".join(f"{k:+g}:{v[k]:.4f}/{t[k]:.4f}" for k in v))
    print("\n### every run (model delta L lr k seed val test train-last-50 secs status)\n")
    for r in sorted(rows, key=lambda r: (r["model"], r["delta"], r["depth"], r["k"], r["seed"])):
        val = lambda x: "None" if x is None else f"{x:.4f}"
        print(f"{r['model']} delta={r['delta']:+g} L={r['depth']} lr=2^{r['log2_lr']} k={r['k']:+g} seed={r['seed']} "
              f"val={val(r['val'])} test={val(r['test'])} train50={val(r['train_last50'])} {r['secs']}s {r['status']}")


if __name__ == "__main__":
    data = load(sys.argv[1])
    report_exponents(data)
    probe_summary(data)
    if "--raw" in sys.argv:
        raw(data)
