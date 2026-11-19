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
COMPLETEP = {"attnres": -1.0, "prenorm": -1.0}      # CompleteP alpha = 1 (by analogy on attnres)


def arms(rows):
    """(model, delta, seeds) of every arm in the rows, engine arms first."""
    seeds = {}
    for r in rows:
        seeds.setdefault((r["model"], r["delta"]), set()).add(r["seed"])
    return tuple((m, dl, tuple(sorted(s))) for (m, dl), s in sorted(seeds.items(), key=lambda x: (x[0][1] != 0, x[0])))


def engine_exponent(rows, model):
    """The engine's branch-output depth exponent (init and lr) the runs recorded from the derivation (`train.py`)."""
    found = {r["engine_exponent"] for r in rows if r["model"] == model}
    assert len(found) == 1, f"{model}: runs from different engines {found}"
    return found.pop()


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
    declared = engine_exponent(rows, model) + delta
    return {"model": model, "delta": delta, "declared": declared, "slope": slope, "se": se,
            "measured": declared + slope, "mean_curve_slope": mean_slope, "seed_slopes": seed_slopes,
            "per_seed": per_seed, "mean_opt": mean_opt, "flags": flags}


def report_exponents(rows):
    for key in ("val", "test"):
        print(f"\n### branch-output depth exponent ({key})\n\n| model | arm | declared | slope of k* | SE | measured "
              f"exponent | engine | CompleteP | vs engine | vs CompleteP | vs declared | seed-mean-curve slope | "
              f"per-seed slopes |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in arms(rows):
            e = exponent(rows, arm, key)
            if e is None:
                continue
            engine = engine_exponent(rows, e["model"])
            name = "engine" if not arm[1] else f"control (engine {arm[1]:+g})"
            print(f"| {e['model']} | {name} | {e['declared']:+g} | {e['slope']:+.3f} | {e['se']:.3f} | "
                  f"{e['measured']:+.3f} | {engine:+g} | {COMPLETEP[e['model']]:+g} | "
                  f"{verdict(e['measured'], e['se'], engine)} | "
                  f"{verdict(e['measured'], e['se'], COMPLETEP[e['model']])} | "
                  f"{verdict(e['measured'], e['se'], e['declared'])} | {e['mean_curve_slope']:+.3f} | "
                  + " ".join(f"{s:+.2f}" for s in e["seed_slopes"]) + " |")
        print("\nper-depth optima k* (seed-mean curve; per-seed):")
        for arm in arms(rows):
            e = exponent(rows, arm, key)
            if e is None:
                continue
            for d, (o, flag) in e["mean_opt"].items():
                seeds = " ".join(f"{k:+.2f}" for d2, _, k in e["per_seed"] if d2 == d)
                print(f"  {arm[0]} delta={arm[1]:+g} L={d}: {o:+.2f}{' ' + flag if flag else ''}; {seeds}")
            if e["flags"]:
                print(f"  {arm[0]} delta={arm[1]:+g} flagged per-seed fits: {' '.join(e['flags'])}")


def neff(read):
    """A read's effective number of sources over its n: exp(entropy) / n."""
    return math.exp(read["entropy"] * math.log(read["n"])) / read["n"]


def probe_summary(rows):
    """Seed-mean probes at each arm's L0 centre k, per depth and checkpoint."""
    print("\n### assumption probes (engine arms, k = the L = 4 centre; seed means; reads with n >= 2)\n")
    print("| model | L | k | step | n_eff/n (all reads) | n x max weight | n x newest | source cos | read/source RMS | "
          "final read n_eff/n | final read cos | write coherence (sum ratio) | pair cos of block changes | write-input "
          "cos | final change |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for model, delta, seeds in arms(rows):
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
                coh = lambda f: m(lambda p: p["write_coherence"][f]) if p0["write_coherence"] else math.nan
                print(f"| {model} | {d} | {k:+d} | {p0['step']} | {reads(neff):.3f} | {reads(lambda x: x['conc']):.2f} | "
                      f"{reads(lambda x: x['newest']):.2f} | {reads(lambda x: x['cos']):.3f} | "
                      f"{reads(lambda x: x['read_over_source']):.3f} | {last(neff):.3f} | {last(lambda x: x['cos']):.3f} | "
                      f"{coh('sum_ratio'):.3f} | {coh('pair_cos'):.3f} | {m(lambda p: p['write_input_cos']):.3f} | "
                      f"{m(lambda p: p['final_change']):.3f} |")


def flatness(rows):
    """The L = 4 not-flat check: a convex in-window vertex, and the argmin against the points 2 octaves either side
    (paired over seeds)."""
    print("\n### L = 4 not-flat check (val rise 2 octaves from the argmin, mean ± SE over seeds)\n")
    for model, delta, seeds in arms(rows):
        own = cell_rows(rows, model, delta, L0)
        c = curve(own)
        best = min(c, key=c.get)
        val = {(r["k"], r["seed"]): r["val"] for r in own}
        rises = []
        for k in (best - 2, best + 2):
            if not all((k, s) in val for s in seeds):      # the argmin within 2 octaves of the grid's edge
                rises.append((k, math.nan, math.nan))
                continue
            d = [val[k, s] - val[best, s] for s in seeds]
            rises.append((k, statistics.mean(d), statistics.stdev(d) / math.sqrt(len(d))))
        vertex, flag = fit_optimum(c)
        flat = bool(flag) or any(not mean > 2 * se for _, mean, se in rises)      # nan (off the grid): flat
        print(f"{model} delta={delta:+g}: argmin {best:+g}, vertex {vertex:+.2f}{' ' + flag if flag else ''}; "
              + "; ".join(f"k={k:+g}: {m:.4f} ± {se:.4f}" for k, m, se in rises) + f" -> {'flat' if flat else 'not flat'}")


def probe_slopes(rows):
    """Log-log slopes in L of the probes (PREREGISTRATION.md criteria), engine arms, and d log2(final change) / dk."""
    print("\n### end-of-training probe slopes in L (log2-log2 OLS over L = 4..32; values per L)\n")
    probes = {"write sum ratio": lambda p: p["write_coherence"]["sum_ratio"], "final change": lambda p: p["final_change"]}
    reads = {"n_eff/n, mean over reads": lambda p: statistics.mean(neff(x) for x in p["reads"]),
             "n_eff/n, lowest read": lambda p: min(neff(x) for x in p["reads"]),
             "n_eff/n, final read": lambda p: neff(p["reads"][-1]),
             "source cos, mean over reads": lambda p: statistics.mean(x["cos"] for x in p["reads"]),
             "read/source RMS, mean over reads": lambda p: statistics.mean(x["read_over_source"] for x in p["reads"])}
    for model, delta, _ in arms(rows):
        if delta:
            continue
        centre = round(fit_optimum(curve(cell_rows(rows, model, delta, L0)))[0])
        # the pre-registered k (the L0 centre at every L), and alongside each L's own seed-mean optimum rounded
        for label, ks in ((f"k={centre:+d}", {d: centre for d in DEPTHS}),
                          ("k=k*(L)", {d: round(fit_optimum(curve(cell_rows(rows, model, delta, d)))[0])
                                       for d in DEPTHS})):
            own = {d: [r for r in cell_rows(rows, model, delta, d) if r["k"] == ks[d]] for d in DEPTHS}
            label += " (" + " ".join(f"{k:+d}" for k in ks.values()) + ")" if label == "k=k*(L)" else ""
            for name, f in {**probes, **(reads if model == "attnres" else {})}.items():
                for i, when in ((0, "init"), (-1, "end")):
                    if when == "init" and name in probes:
                        continue
                    v = [statistics.mean(f(r["probes"][i]) for r in own[d]) for d in DEPTHS]
                    line = f"{model} {label} {name} ({when}): " + " ".join(f"{x:.3f}" for x in v)
                    if min(v) > 0:
                        slope, se = ols([math.log2(d / L0) for d in DEPTHS], [math.log2(x) for x in v])
                        line += f"; slope {slope:+.3f} ± {se:.3f}"
                    print(line)
        for d in DEPTHS:
            ks = sorted({r["k"] for r in cell_rows(rows, model, delta, d)})
            fc = [math.log2(statistics.mean(r["probes"][-1]["final_change"] for r in cell_rows(rows, model, delta, d)
                                            if r["k"] == x)) for x in ks]
            print(f"{model} L={d}: d log2(final change) / dk = {ols(ks, fc)[0]:+.3f}")


def sum_ratio_slope(rows, model):
    """OLS slope and SE in log2 L of the end-of-run write sum ratio (seed means) at each L's seed-mean optimum rounded."""
    ks = {d: round(fit_optimum(curve(cell_rows(rows, model, 0.0, d)))[0]) for d in DEPTHS}
    v = [statistics.mean(r["probes"][-1]["write_coherence"]["sum_ratio"] for r in cell_rows(rows, model, 0.0, d)
                         if r["k"] == ks[d]) for d in DEPTHS]
    return ols([math.log2(d / L0) for d in DEPTHS], [math.log2(x) for x in v])


def family(rows):
    """The secondary predictions (attnres_depth_rule/PREREGISTRATION.md): the two models share one exponent; each lies
    in the alpha family [-1, -1/2]; each is the family member -(1 + s) its blocks' change coherence s selects."""
    print("\n### alpha family (val; engine arms)\n")
    e = {m: exponent(rows, (m, 0.0, seeds), "val") for m, d, seeds in arms(rows) if d == 0}
    if len(e) == 2:
        a, b = e["attnres"], e["prenorm"]
        gap, se = a["measured"] - b["measured"], math.hypot(a["se"], b["se"])
        print(f"attnres - prenorm: {gap:+.3f} ± {se:.3f} -> {'agree' if abs(gap) <= 2 * se else 'differ'}")
    for m, x in e.items():
        inside = -1 - 2 * x["se"] <= x["measured"] <= -0.5 + 2 * x["se"]
        s, s_se = sum_ratio_slope(rows, m)
        gap, se = x["measured"] + 1 + s, math.hypot(x["se"], s_se)
        print(f"{m}: measured {x['measured']:+.3f} ± {x['se']:.3f}, in [-1, -1/2]: {'yes' if inside else 'no'}; "
              f"coherence slope s {s:+.3f} ± {s_se:.3f}, member -(1 + s) = {-1 - s:+.3f}: "
              f"{'agree' if abs(gap) <= 2 * se else 'differ'} ({gap:+.3f} ± {se:.3f})")


def raw(rows):
    print("\n### raw (seed-mean val / test per k)\n")
    for model, delta, _ in arms(rows):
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
    flatness(data)
    probe_summary(data)
    probe_slopes(data)
    family(data)
    if "--raw" in sys.argv:
        raw(data)
