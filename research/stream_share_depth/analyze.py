"""Forecasts, fits and verdicts of PREREG.md.

    python research/stream_share_depth/analyze.py OUT_DIR pilot|e2|e1

Forecasts use only probe statistics (never a loss). Each is computed per seed: k_X(L) solves X(L, k) = X(4, K_REF) on
that seed's log2 X over the k grid (piecewise linear; the crossing nearest K_REF; extrapolated from the two nearest
points if none, flagged), and its slope in log2 L is fitted per seed; mean ± SE over seeds. The measured slope is the
per-seed vertex of the val curve (`branch_depth_exponent.analyze.fit_optimum`), fitted the same way.
"""
import importlib.util
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bde", HERE.parent / "branch_depth_exponent" / "analyze.py")
bde = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bde)

L0 = 4
K_REF = {"attnres": 2.0, "prenorm": -1.0}      # the L = 4 grid centres of branch_depth_exponent (prior data)
ENGINE = bde.ENGINE                            # the engine's own depth exponent of the factor
OLD_RUN = re.compile(r"^(\w+) delta=([+-]\d+) L=(\d+) lr=\S+ k=([+-]\d+) seed=(\d+) val=(\S+) test=(\S+) .* complete$")


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def old_runs(model):
    """branch_depth_exponent's 400-step engine-arm runs, parsed from its report's every-run lines."""
    rows = []
    for line in (HERE.parent / "branch_depth_exponent" / "REPORT.md").read_text().splitlines():
        m = OLD_RUN.match(line)
        if m and m[1] == model and int(m[2]) == 0:
            rows.append({"model": model, "steps": 400, "depth": int(m[3]), "k": float(m[4]), "seed": int(m[5]),
                         "val": float(m[6]), "test": float(m[7])})
    return rows


def end(r):
    return r["composition"]["1.0"]


def gram_rho(g, n):
    """Norm-weighted Gram coherence (|sum|^2 / sum |v|^2 - 1) / (n - 1)."""
    return (g["sum_sq"] / g["diag_sq"] - 1) / (n - 1)


STATS = {
    "share": lambda r: end(r)["b"] / end(r)["e_part"],                        # branch : embedding part of h (primary)
    "share_sum": lambda r: math.sqrt(end(r)["writes_full"]["sum_sq"]) / end(r)["e"],
    "share_change": lambda r: math.sqrt(end(r)["writes_change"]["sum_sq"]) / end(r)["e"],
    "move": lambda r: statistics.mean(m["move"] for w in r["moves"].values() for m in w),   # per-step movement
}


def rho_T(r, part="writes_full"):
    return gram_rho(end(r)[part], r["depth"])


def rho_step(r):
    return statistics.mean(gram_rho(m["step_writes"], r["depth"]) for w in r["moves"].values() for m in w)


def match(curve, target, k_ref):
    """k where the piecewise-linear curve {k: y} crosses target (nearest k_ref), else extrapolated; (k, flag)."""
    ks = sorted(curve)
    hits = []
    for a, b in zip(ks, ks[1:]):
        ya, yb = curve[a] - target, curve[b] - target
        if ya == 0 or ya * yb < 0:
            hits.append(a + (b - a) * ya / (ya - yb))
    if curve[ks[-1]] == target:
        hits.append(ks[-1])
    if hits:
        return min(hits, key=lambda k: abs(k - k_ref)), ""
    a, b = sorted(sorted(ks, key=lambda k: abs(curve[k] - target))[:2])
    if curve[a] == curve[b]:
        return math.nan, "flat"
    return a + (b - a) * (target - curve[a]) / (curve[b] - curve[a]), "extrapolated"


def slope(points):
    """OLS slope of {L: y} in log2 L."""
    ls = sorted(points)
    x = np.log2(ls)
    return float(np.polyfit(x, [points[d] for d in ls], 1)[0])


def mean_se(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.mean(xs), statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else math.nan


def cells(rows):
    """{seed: {depth: {k: row}}}."""
    out = {}
    for r in rows:
        if r.get("status", "complete") == "complete":
            out.setdefault(r["seed"], {}).setdefault(r["depth"], {})[r["k"]] = r
    return out


def forecast(rows, stat, k_ref):
    """Per seed: {L: k_X(L)} and its slope; returns (mean slope, SE, per-seed forecasts, flags)."""
    per_seed, slopes, flags = {}, [], []
    for seed, by_l in sorted(cells(rows).items()):
        if k_ref not in by_l.get(L0, {}):
            continue
        target = math.log2(STATS[stat](by_l[L0][k_ref]))
        ks = {}
        for d, by_k in sorted(by_l.items()):
            ks[d], flag = match({k: math.log2(STATS[stat](r)) for k, r in by_k.items()}, target, k_ref)
            flags += [f"L{d}s{seed}:{flag}"] if flag else []
        per_seed[seed] = ks
        slopes.append(slope(ks))
    m, se = mean_se(slopes)
    return m, se, per_seed, flags


def elasticity(rows, stat, depth, k):
    """Seed-mean d log2 X / dk at (depth, k), central difference over the grid neighbours available."""
    vals = []
    for by_l in cells(rows).values():
        by_k = by_l.get(depth, {})
        lo, hi = max((x for x in by_k if x < k), default=None), min((x for x in by_k if x > k), default=None)
        a, b = (lo if lo is not None else k), (hi if hi is not None else k)
        if a != b and a in by_k and b in by_k:
            vals.append((math.log2(STATS[stat](by_k[b])) - math.log2(STATS[stat](by_k[a]))) / (b - a))
    return mean_se(vals)


def formulas(rows, model, k_ref):
    """Secondary closed-form forecasts of the slope at fixed k_ref, mean ± SE over seeds: per-step Gram
    (S = L(1 + (L-1) rho_step)), horizon Gram of the full writes (Q = L(1 + (L-1) rho_T), constant per-block write),
    and the share at elasticity 1 (-d log2 s / d log2 L)."""
    out = {"per-step Gram": [], "horizon Gram": [], "share, elasticity 1": []}
    for by_l in cells(rows).values():
        at = {d: by_k[k_ref] for d, by_k in by_l.items() if k_ref in by_k}
        if len(at) < 2:
            continue
        gain = lambda rho, d: math.log2(d * (1 + (d - 1) * rho)) / 2
        out["per-step Gram"].append(-slope({d: gain(rho_step(r), d) for d, r in at.items()}) - ENGINE[model])
        out["horizon Gram"].append(-slope({d: gain(rho_T(r), d) for d, r in at.items()}) - ENGINE[model])
        out["share, elasticity 1"].append(-slope({d: math.log2(STATS["share"](r)) for d, r in at.items()}))
    return {k: mean_se(v) for k, v in out.items()}


def measured(rows, key="val"):
    """Per-seed vertex optima, their per-seed slopes (mean ± SE), the pooled OLS slope (± OLS SE), flags."""
    per_seed, slopes, flags, pooled = {}, [], [], []
    for seed, by_l in sorted(cells(rows).items()):
        ks = {}
        for d, by_k in sorted(by_l.items()):
            ks[d], flag = bde.fit_optimum({k: r[key] for k, r in sorted(by_k.items())})
            flags += [f"L{d}s{seed}:{flag}"] if flag else []
            pooled.append((math.log2(d / L0), ks[d]))
        per_seed[seed] = ks
        slopes.append(slope(ks))
    m, se = mean_se(slopes)
    ols = bde.ols(*zip(*pooled))
    return m, se, ols, per_seed, flags


def seed_half_null(rows, key="val"):
    """Calibration of the measured slope's SE: (half 1 - half 2) / sqrt(SE1^2 + SE2^2) over the seeds split in two."""
    seeds = sorted(cells(rows))
    halves = [measured([r for r in rows if r["seed"] in part], key) for part in (seeds[::2], seeds[1::2])]
    (a, sa, *_), (b, sb, *_) = halves
    return a, b, (a - b) / math.hypot(sa, sb)


def show_forecasts(rows, model):
    k_ref = K_REF[model]
    for stat in STATS:
        m, se, per_seed, flags = forecast(rows, stat, k_ref)
        print(f"  {stat:13s} slope {m:+.3f} ± {se:.3f}  per seed: " + "; ".join(
            f"s{s} " + " ".join(f"L{d}:{k:+.2f}" for d, k in ks.items()) for s, ks in per_seed.items())
            + (f"  flags {' '.join(flags)}" if flags else ""))
    for name, (m, se) in formulas(rows, model, k_ref).items():
        print(f"  formula {name:20s} slope {m:+.3f} ± {se:.3f}")
    depths = sorted({r["depth"] for r in rows})
    for stat in STATS:
        print(f"  elasticity d log2 {stat}/dk at k_ref: " + " ".join(
            "L{}:{:+.3f}±{:.3f}".format(d, *elasticity(rows, stat, d, k_ref)) for d in depths))


def probe_table(rows):
    print("| L | k | seeds | share | share_sum | share_change | move | rho_T full | rho_T change | rho_step | |e| | "
          "|de|/|e| |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    groups = {}
    for r in rows:
        if r.get("status", "complete") == "complete":
            groups.setdefault((r["depth"], r["k"]), []).append(r)
    for (d, k), rs in sorted(groups.items()):
        m = lambda f: statistics.mean(f(r) for r in rs)
        print(f"| {d} | {k:+g} | {len(rs)} | " + " | ".join(f"{m(STATS[s]):.3f}" for s in STATS) +
              f" | {m(rho_T):.3f} | {m(lambda r: rho_T(r, 'writes_change')):.3f} | {m(rho_step):.3f} | "
              f"{m(lambda r: end(r)['e']):.1f} | {m(lambda r: end(r)['de'] / end(r)['e']):.3f} |")


def show_measured(rows, model, label):
    for key in ("val", "test"):
        m, se, (ols, ols_se), per_seed, flags = measured(rows, key)
        print(f"  {label} {key}: slope {m:+.3f} ± {se:.3f} (per-seed), pooled OLS {ols:+.3f} ± {ols_se:.3f}; "
              f"exponent {m + ENGINE[model]:+.3f}; per seed: " + "; ".join(
                f"s{s} " + " ".join(f"L{d}:{k:+.2f}" for d, k in ks.items()) for s, ks in per_seed.items())
              + (f"  flags {' '.join(flags)}" if flags else ""))


def main():
    out_dir, name = Path(sys.argv[1]), sys.argv[2]
    rows = load(out_dir / f"{name}.jsonl")
    for model in sorted({r["model"] for r in rows}):
        for steps in sorted({r["steps"] for r in rows if r["model"] == model}):
            own = [r for r in rows if (r["model"], r["steps"]) == (model, steps)]
            print(f"\n### {name}: {model}, {steps} steps, k_ref = {K_REF[model]:+g} ({len(own)} runs)\n")
            probe_table(own)
            print("\nforecast slopes of k* in log2 L (probe statistics only):")
            show_forecasts(own, model)
            if name != "pilot":
                print("\nmeasured:")
                show_measured(own, model, f"{steps} steps")
                print("  seed-half null (val): halves {:+.3f}, {:+.3f}; z = {:+.2f}".format(*seed_half_null(own)))
    if name == "e2":
        old = [r for r in old_runs("attnres") if r["depth"] in {r["depth"] for r in rows}]
        print("\n### e2: 400-step side (branch_depth_exponent, seeds 10-12, same depths)\n")
        show_measured(old, "attnres", "400 steps")
        (m1, s1, *_), (m4, s4, *_) = measured(rows), measured(old)
        print(f"\nhorizon lever: b(100) - b(400) = {m1 - m4:+.3f} ± {math.hypot(s1, s4):.3f}")


if __name__ == "__main__":
    main()
