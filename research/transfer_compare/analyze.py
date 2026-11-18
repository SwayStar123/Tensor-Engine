"""Tables for REPORT.md from logs/runs.jsonl: per arm and target, the octave shift of the transferred lr from the
target's own optimum and the seed-paired excess-CE regret of running it there."""
import json
import math
import sys

import numpy as np

from driver import ARMS, SEEDS, best_grid, load, seed_means

ROWS = [("width only", "dense", w) for w in (128, 256, 512)] + \
       [("arch only", a, 64) for a in ("gdn", "kda")] + \
       [("both", a, w) for w in (128, 256, 512) for a in ("gdn", "kda")] + [("proxy", "dense", 64)]
BOOT = 2000


def optimum(pts):
    """Parabola in log2 lr through the best grid point and its neighbours (the best point at an edge or beside a
    divergence: that point)."""
    k = min(pts, key=pts.get)
    lo, hi = pts.get(k - 0.5, math.inf), pts.get(k + 0.5, math.inf)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return k
    curv = lo + hi - 2 * pts[k]
    return k + 0.25 * (lo - hi) / curv if curv > 0 else k


def table(runs, cell, seeds):
    ks = sorted({key[3] for key in runs if key[:3] == cell})
    return {k: np.mean([runs[(*cell, k, s)] for s in seeds]) for k in ks if all((*cell, k, s) in runs for s in SEEDS)}


def boot_optimum(runs, cell, rng):
    draws = [optimum(table(runs, cell, rng.choice(SEEDS, len(SEEDS)))) for _ in range(BOOT)]
    return np.percentile(draws, [16, 84])


def main():
    runs = load()
    rng = np.random.default_rng(0)
    transfer = {arm: best_grid(runs, (arm, "dense", 64)) for arm in ARMS}
    out = ["## Proxy (dense, width 64): transferred log2 base lr per arm\n",
           "| arm | grid best (transferred) | parabola optimum [68% boot] | excess CE at it (mean ± SE) |", "|---|---|---|---|"]
    for arm in ARMS:
        cell = (arm, "dense", 64)
        lo, hi = boot_optimum(runs, cell, rng)
        v = [runs[(*cell, transfer[arm], s)] for s in SEEDS]
        out.append(f"| {arm} | {transfer[arm]:+.1f} | {optimum(seed_means(runs, cell)):+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                   f"{np.mean(v):.4f} ± {np.std(v, ddof=1) / math.sqrt(len(v)):.4f} |")
    out += ["\n## Transfer: shift (transferred − target optimum, octaves) and regret (excess CE, paired by seed)\n",
            "Regret vs own = L(transferred) − L(the arm's own seed-mean best grid point at the target); vs best = "
            "against the best grid point of any arm at the target. Mean ± SE over seeds 0–2, [min, max] of the "
            "per-seed differences.\n",
            "Drift = target optimum − proxy optimum (both parabola fits): the rule's own error, free of the "
            "transferred lr's grid rounding.\n",
            "| effect | target | arm | target optimum [68% boot] | shift | drift | regret vs own | regret vs best arm "
            "| grid |",
            "|---|---|---|---|---|---|---|---|---|"]
    proxy_opt = {arm: optimum(seed_means(runs, (arm, "dense", 64))) for arm in ARMS}
    summary = {}
    for effect, arch, width in ROWS:
        cells = {arm: (arm, arch, width) for arm in ARMS if seed_means(runs, (arm, arch, width))}
        if not cells:
            continue
        best_arm = min(cells, key=lambda a: min(seed_means(runs, cells[a]).values()))
        ref = (*cells[best_arm], best_grid(runs, cells[best_arm]))
        for arm, cell in cells.items():
            pts = seed_means(runs, cell)
            opt = optimum(pts)
            lo, hi = boot_optimum(runs, cell, rng)
            t = transfer[arm]
            own = (*cell, best_grid(runs, cell))

            def regret(base):
                d = np.array([runs.get((*cell, t, s), math.inf) - runs[(*base, s)] for s in SEEDS])
                if not np.all(np.isfinite(d)):
                    return "diverged", None
                return f"{d.mean():+.4f} ± {d.std(ddof=1) / math.sqrt(len(d)):.4f} [{d.min():+.4f}, {d.max():+.4f}]", d
            r_own, d_own = regret(own)
            r_best, d_best = regret(ref)
            grid = f"{min(pts):+.1f}..{max(pts):+.1f}"
            out.append(f"| {effect} | {arch} {width} | {arm} | {opt:+.2f} [{lo:+.2f}, {hi:+.2f}] | {t - opt:+.2f} | "
                       f"{opt - proxy_opt[arm]:+.2f} | "
                       f"{r_own} | {r_best} (best: {best_arm}) | {grid} |")
            summary[f"{arch}_{width}_{arm}"] = dict(effect=effect, optimum=opt, boot68=[lo, hi], transferred=t,
                                                     shift=t - opt, drift=opt - proxy_opt[arm], regret_own=None if d_own is None else d_own.tolist(),
                                                     regret_best=None if d_best is None else d_best.tolist(),
                                                     best_arm=best_arm, seed_means=pts)
    logged = [json.loads(line) for line in open("logs/runs.jsonl")]
    cpu = sum(r["seconds"] for r in logged if "seconds" in r)
    out.append(f"\nRuns: {len(runs)}; CPU time in timed runs: {cpu / 3600:.1f} h "
               f"({sum('seconds' not in r for r in logged)} early width-64 runs untimed).")
    text = "\n".join(out)
    open("logs/analysis.md", "w").write(text + "\n")
    json.dump(summary, open("logs/summary.json", "w"), indent=1, default=float)
    print(text)


if __name__ == "__main__":
    sys.exit(main())
