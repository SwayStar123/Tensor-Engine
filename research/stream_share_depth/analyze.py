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


CLOSED_FORM_P = {"attnres": -0.92, "prenorm": 0.08}      # per-step account, transported rho (PREREG.md)
FROZEN_S = {100: (-0.526, 0.087), 400: (-0.697, 0.065)}  # E2 share forecasts from the pilot (PREREG.md)


def consistent(a, sa, b, sb):
    return abs(a - b) <= 2 * math.hypot(sa, sb)


def per_step_forecast(rows, model):
    """Movement matching if its L = 4 anchor elasticity is resolved (> 2 SE from 0), else the closed form."""
    m, se = elasticity(rows, "move", L0, K_REF[model])
    if abs(m) > 2 * se:
        b, sb, *_ = forecast(rows, "move", K_REF[model])
        return b, sb, f"movement matching (anchor elasticity {m:+.3f} ± {se:.3f})"
    return CLOSED_FORM_P[model], 0.0, f"closed form (movement ill-conditioned: anchor elasticity {m:+.3f} ± {se:.3f})"


def at_optimum_slope(rows, stat):
    """Per seed, slope in log2 L of log2 stat at each L's rounded seed-mean vertex; mean ± SE."""
    opt = {d: round(bde.fit_optimum(bde.curve([r for r in rows if r["depth"] == d]))[0])
           for d in sorted({r["depth"] for r in rows})}
    slopes = [slope({d: math.log2(STATS[stat](by_l[d][k])) for d, k in opt.items() if k in by_l.get(d, {})})
              for by_l in cells(rows).values()]
    return opt, *mean_se(slopes)


def premise(rows, model):
    """rho_T(L) at k_ref (full and accumulated writes), its fit rho_0 (L/4)^-g, and the implied slope of the closed form
    [L(1 + (L-1) rho_0 (L/4)^-g)]^-1/2 over the scanned depths."""
    for part in ("writes_full", "writes_change"):
        by_d = {}
        for by_l in cells(rows).values():
            for d, by_k in by_l.items():
                if K_REF[model] in by_k:
                    by_d.setdefault(d, []).append(rho_T(by_k[K_REF[model]], part))
        rho = {d: statistics.mean(v) for d, v in sorted(by_d.items())}
        g = -slope({d: math.log2(v) for d, v in rho.items()})
        rho0 = 2 ** np.polyval(np.polyfit(np.log2(list(rho)), [math.log2(v) for v in rho.values()], 1), 2)
        gain = {d: math.log2(d * (1 + (d - 1) * rho0 * (d / L0) ** -g)) / 2 for d in rho}
        flat = {d: math.log2(d * (1 + (d - 1) * rho[L0])) / 2 for d in rho}
        print(f"  {part}: rho_T " + " ".join(f"L{d}:{v:.3f}" for d, v in rho.items()) +
              f"; rho_0 = {rho0:.3f}, g = {g:+.3f}; closed-form slope {-slope(gain) - ENGINE[model]:+.3f} "
              f"(constant rho_0 = rho_T(4): {-slope(flat) - ENGINE[model]:+.3f})")


def verdicts_e1(rows, model):
    bs, ss, *_ = forecast(rows, "share", K_REF[model])
    bp, sp, how = per_step_forecast(rows, model)
    bm, sm, *_ = measured(rows)
    print(f"\n### E1 verdicts\n\nS forecast {bs:+.3f} ± {ss:.3f}; P forecast {bp:+.3f} ± {sp:.3f} [{how}]; "
          f"measured {bm:+.3f} ± {sm:.3f}")
    sep = abs(bs - bp) >= 0.2 and not consistent(bs, ss, bp, sp)
    print(f"rule 1 calibration: |b_S - b_P| = {abs(bs - bp):.3f} (combined SE {math.hypot(ss, sp):.3f}) -> "
          f"{'separable' if sep else 'cannot separate'}")
    s_ok, p_ok = consistent(bm, sm, bs, ss), consistent(bm, sm, bp, sp)
    print(f"rule 2: |b_meas - b_S| = {abs(bm - bs):.3f} ({abs(bm - bs) / math.hypot(sm, ss):.1f} SE_c), "
          f"|b_meas - b_P| = {abs(bm - bp):.3f} ({abs(bm - bp) / math.hypot(sm, sp):.1f} SE_c) -> "
          f"S {'passes' if s_ok and not p_ok else 'fails' if not s_ok else 'consistent, not decisive'}; "
          f"P {'passes' if p_ok and not s_ok else 'fails' if not p_ok else 'consistent, not decisive'}")
    el = {d: elasticity(rows, "move", d, K_REF[model]) for d in sorted({r['depth'] for r in rows})}
    print("3a d log2 move/dk <= 0.35 at k_ref: " + " ".join(f"L{d}:{m:+.3f}±{s:.3f}" for d, (m, s) in el.items())
          + f" -> {'pass' if all(m <= 0.35 for m, _ in el.values()) else 'fail'}")
    for stat in ("share", "move"):
        opt, m, s = at_optimum_slope(rows, stat)
        print(f"3b slope of log2 {stat} at k*(L) {opt}: {m:+.3f} ± {s:.3f}" +
              (f" -> {'pass' if abs(m) <= 2 * s else 'fail'}" if stat == "share" else " (reported)"))
    hg, hs = formulas(rows, model, K_REF[model])["horizon Gram"]
    print(f"3c horizon-Gram closed form {hg:+.3f} ± {hs:.3f} vs measured -> "
          f"{'pass' if consistent(bm, sm, hg, hs) else 'fail'} ({abs(bm - hg) / math.hypot(sm, hs):.1f} SE_c)")
    print("\nengine premise (k_ref):")
    premise(rows, model)


def verdicts_e2(rows, old):
    b1, s1, *_ = measured(rows)
    b4, s4, *_ = measured(old)
    d, sd = b1 - b4, math.hypot(s1, s4)
    ps, pss = FROZEN_S[100]
    ds, dss = ps - FROZEN_S[400][0], math.hypot(pss, FROZEN_S[400][1])
    pp = CLOSED_FORM_P["attnres"]
    print(f"\n### E2 verdicts\n\nb_meas(100) = {b1:+.3f} ± {s1:.3f}; b_meas(400) = {b4:+.3f} ± {s4:.3f}; "
          f"Δb = {d:+.3f} ± {sd:.3f}{' (underpowered: SE > 0.1)' if sd > 0.1 else ''}")
    r1s, r1p = consistent(b1, s1, ps, pss), consistent(b1, s1, pp, 0)
    r2s, r2p = consistent(d, sd, ds, dss), consistent(d, sd, 0, 0)
    print(f"rule 1 level: S {ps:+.3f}: {abs(b1 - ps) / math.hypot(s1, pss):.1f} SE_c -> "
          f"{'consistent' if r1s else 'inconsistent'}; P {pp:+.2f}: {abs(b1 - pp) / s1:.1f} SE -> "
          f"{'consistent' if r1p else 'inconsistent'}")
    print(f"rule 2 horizon: S {ds:+.3f} ± {dss:.3f}: {abs(d - ds) / math.hypot(sd, dss):.1f} SE_c -> "
          f"{'consistent' if r2s else 'inconsistent'}; P 0: {abs(d) / sd:.1f} SE -> "
          f"{'consistent' if r2p else 'inconsistent'}")
    print(f"rule 3: S {'passes' if r1s and r2s and not r1p else 'fails'}; "
          f"P {'passes' if r1p and r2p and not r1s else 'fails'}")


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
        verdicts_e2(rows, old)
    if name == "e1":
        verdicts_e1(rows, "prenorm")


if __name__ == "__main__":
    main()
