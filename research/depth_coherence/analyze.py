"""The pre-registered analysis (PREREGISTRATION.md).

    python research/depth_coherence/analyze.py OUT [--raw]
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "branch_depth_analyze", Path(__file__).resolve().parent.parent / "branch_depth_exponent" / "analyze.py")
_branch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_branch)
fit_optimum, ols = _branch.fit_optimum, _branch.ols

SEEDS = (50, 51, 52)


def load(out):
    path = Path(out)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def complete(rows):
    return [r for r in rows if r["status"] == "complete"]


def curve(rows, model, depth, seed=None, key="val"):
    """Seed-mean (or one seed's) loss per branch factor k over the cell's complete runs."""
    cell = [r for r in complete(rows) if r["model"] == model and r["depth"] == depth and r["seed"] in
            (SEEDS if seed is None else (seed,))]
    ks = sorted({r["k"] for r in cell})
    return {k: float(np.mean([r[key] for r in cell if r["k"] == k])) for k in ks
            if all(any(r["k"] == k and r["seed"] == s for r in cell) for s in (SEEDS if seed is None else (seed,)))}


def probe(row, fraction, kind="cumulative"):
    return next(p[kind] for p in row["probes"] if p["fraction"] == fraction and kind in p)


def mean_se(xs):
    xs = np.asarray(xs, float)
    return float(xs.mean()), float(xs.std(ddof=1) / math.sqrt(len(xs)))


def probe_rows(rows, model):
    from scan import PROBE_K
    return {d: [r for r in complete(rows) if r["model"] == model and r["depth"] == d and r["k"] == k]
            for d, k in PROBE_K[model].items()}


def selector(rows, model, fraction=1.0, kind="cumulative"):
    """P1: beta-hat, the per-seed OLS slope of log2 (1 / rho^2) in log2 L, mean +- SE over seeds; and per depth."""
    cells = probe_rows(rows, model)
    depths = [d for d, rs in cells.items() if {r["seed"] for r in rs} >= set(SEEDS)]
    betas = []
    for s in SEEDS:
        rho2 = [probe(next(r for r in cells[d] if r["seed"] == s), fraction, kind)["rho2"] for d in depths]
        if min(rho2) <= 0:
            return depths, None, None, cells
        betas.append(ols([math.log2(d) for d in depths], [-math.log2(x) for x in rho2])[0])
    return depths, *mean_se(betas), cells


def report_selector(rows):
    print("### P1: the selector (beta-hat: depth slope of log2 1 / rho^2; engine default needs 0)\n")
    for model in ("prenorm", "attnres", "mhc"):
        for fraction, kind in ((1.0, "cumulative"), (0.5, "cumulative"), ("step at 0.5", "step")):
            depths, beta, se, cells = selector(rows, model, fraction, kind)
            if len(depths) < 3:
                print(f"{model} {kind} @{fraction}: incomplete ({len(depths)} depths with every seed)")
                continue
            per = "  ".join(
                f"L={d}: rho2 {np.mean([probe(r, fraction, kind)['rho2'] for r in cells[d]]):.3f} "
                f"R {np.mean([probe(r, fraction, kind)['sum_ratio'] for r in cells[d]]):.3f}" for d in depths)
            if beta is None:
                print(f"{model} {kind} @{fraction}: a nonpositive rho^2, no slope. {per}")
                continue
            verdict = "holds (0 within 2 SE)" if abs(beta) <= 2 * se else "fails"
            member = min(1.0, max(0.5, 1 - beta / 2))
            print(f"{model} {kind} @{fraction}: beta {beta:+.3f} +- {se:.3f} -> {verdict}; alpha_inf {member:.2f}. {per}")
    print()


def optimum_shift(rows):
    """P2: pre-norm's k*(64) - k*(32) (per-seed quadratic vertices) against -log2 (R(64) / R(32)) at k = 0."""
    print("### P2: pre-norm optimum shift L = 32 -> 64\n")
    shifts = []
    for s in SEEDS:
        v = [fit_optimum(curve(rows, "prenorm", d, s)) for d in (32, 64)]
        print(f"seed {s}: k* {v[0][0]:+.2f}{v[0][1] and ' ' + v[0][1]} -> {v[1][0]:+.2f}{v[1][1] and ' ' + v[1][1]}")
        shifts.append(v[1][0] - v[0][0])
    shift, shift_se = mean_se(shifts)
    logs = [math.log2(probe(next(r for r in complete(rows) if r["model"] == "prenorm" and r["depth"] == 64
                                 and r["k"] == 0 and r["seed"] == s), 1.0)["sum_ratio"]
                      / probe(next(r for r in complete(rows) if r["model"] == "prenorm" and r["depth"] == 32
                                   and r["k"] == 0 and r["seed"] == s), 1.0)["sum_ratio"]) for s in SEEDS]
    predicted, predicted_se = mean_se([-x for x in logs])
    combined = math.hypot(shift_se, predicted_se)
    seed_mean = [fit_optimum(curve(rows, "prenorm", d)) for d in (32, 64)]
    print(f"seed-mean curves: k* {seed_mean[0][0]:+.2f} -> {seed_mean[1][0]:+.2f}")
    print(f"measured shift {shift:+.3f} +- {shift_se:.3f}; predicted -log2 R64/R32 {predicted:+.3f} +- {predicted_se:.3f}: "
          f"{'agree' if abs(shift - predicted) <= 2 * combined else 'disagree'} ({(shift - predicted) / combined:+.1f} SE)")
    for name, value in (("engine alpha = 1", 0.0), ("constant -0.83 (attnres_depth_rule)", 0.17)):
        print(f"  vs {name} ({value:+.2f}): {(shift - value) / shift_se:+.1f} SE")
    print()


def raw(rows):
    print("### raw\n")
    for r in sorted(complete(rows), key=lambda r: (r["model"], r["depth"], r["k"], r["seed"])):
        end = probe(r, 1.0)
        print(f"{r['model']} L={r['depth']} k={r['k']:+g} seed={r['seed']} val={r['val']:.4f} test={r['test']:.4f} "
              f"R={end['sum_ratio']:.3f} rho2={end['rho2']:.3f} {r['secs']}s")
    for r in rows:
        if r["status"] != "complete":
            print(f"{r['model']} L={r['depth']} k={r['k']:+g} seed={r['seed']} {r['status']}")


if __name__ == "__main__":
    rows = load(sys.argv[1])
    report_selector(rows)
    optimum_shift(rows)
    if "--raw" in sys.argv:
        raw(rows)
