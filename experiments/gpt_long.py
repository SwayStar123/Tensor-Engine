"""A larger and longer GPT-style run (todo P2.17b): width transfer of the engine's rules, the lr-free gap and its
growth with length, on the same pre-norm transformer and byte-level TinyStories as `experiments.anytime_eval`.

``--sweep``: cosine-to-0 (5% warmup) over a log2 peak grid, per (width, depth, seed, T); one json line per run
(resumable). The anytime arm is `experiments.anytime_level` at the same width / depth (shipped schedule:
``--arms 0.5:1``). ``--report`` reads both files: per width and T the best peak on validation, the fitted optimum
(quadratic in log2 peak through the best point and its neighbours), the drift of the optimum per doubling of width,
the regret of transferring the smallest width's peak, and the anytime gap (r chosen on validation) to the tuned
cosine at each checkpoint T.

    python -m experiments.gpt_long --sweep --widths 4,16 --depth 4 --steps 4000 --peaks -8,-7.5,-7,-6.5,-6 --seeds 0
    python -m experiments.anytime_level --width 16 --depth 4 --arms 0.5:1 --checkpoints 2000,4000,8000 --out ...
    python -m experiments.gpt_long --report --sweep-out ... --anytime-out ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict

import numpy as np

from experiments.reporting import bootstrap_optimum, mean_spread, quadratic_optimum, regret
from experiments.anytime_eval import cosine


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]



def sweep(args):
    from experiments.geometry_presets import data
    split = data()
    done = {(r["width"], r["depth"], r["seed"], r["steps"], r["log2_peak"]) for r in load(args.sweep_out)}
    for T in (int(x) for x in args.steps.split(",")):
        for seed in (int(s) for s in args.seeds.split(",")):
            for w in (float(x) for x in args.widths.split(",")):
                for k in (float(x) for x in args.peaks.split(",")):
                    if (w, args.depth, seed, T, k) in done:
                        continue
                    start = time.time()
                    res = cosine(w, args.depth, seed, T, k, 0.0, split)
                    rec = {"width": w, "depth": args.depth, "seed": seed, "steps": T, "log2_peak": k, "floor": 0.0,
                           **res, "seconds": round(time.time() - start, 1)}
                    with open(args.sweep_out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(json.dumps(rec), flush=True)


def report(args):
    rows = load(args.sweep_out)
    cells = defaultdict(lambda: defaultdict(list))            # (width, depth, T) -> peak -> [(seed, val, test)]
    for r in rows:
        cells[(r["width"], r["depth"], r["steps"])][r["log2_peak"]].append((r["seed"], r["val"], r["test"]))
    best_test = {}
    print("Tuned cosine-to-0 (seed-mean val per log2 peak; best on val, its test mean ± sd):")
    by_T = defaultdict(dict)
    for (w, d, T), grid in sorted(cells.items(), key=lambda kv: (kv[0][2], kv[0][0])):
        means = {k: np.mean([v for _, v, _ in g]) for k, g in grid.items()}
        optimum = quadratic_optimum(means, [means[k] for k in means])
        best, fit, flag = optimum.grid, optimum.fit, optimum.flag
        tests = [t for _, _, t in grid[best]]
        by_T[(d, T)][w] = (means, best, fit)
        for s, _, t in grid[best]:
            best_test[(w, d, T, s)] = t
        print(f"  d_model {int(64 * w):5d} depth x{d:g} T {T:6d}: " + "  ".join(f"{k:g}: {v:.4f}" for k, v in sorted(means.items()))
              + f"  | best 2^{best:g} test {mean_spread(tests)}"
              + (f" fit 2^{fit:.2f}" if fit is not None else f" {flag}") + f" ({len(tests)} seeds)")
    print("\nWidth transfer (fitted optima; drift in octaves per doubling of width; regret of the smallest width's peak):")
    for (d, T), per in sorted(by_T.items()):
        ws = sorted(per)
        fits = [(w, per[w][2]) for w in ws if per[w][2] is not None]
        drift = np.polyfit(np.log2([w for w, _ in fits]), [f for _, f in fits], 1)[0] if len(fits) >= 2 else float("nan")
        seed_grids = {w: {seed: {k: val for k, runs in cells[(w, d, T)].items() for s, val, _ in runs if s == seed}
                          for seed in {s for runs in cells[(w, d, T)].values() for s, _, _ in runs}} for w in ws}
        fit_ci, drift_ci = bootstrap_optimum(seed_grids)
        uncertainty = "" if drift_ci is None else f" [68% {drift_ci[0]:+.2f}, {drift_ci[1]:+.2f}]"
        k0 = per[ws[0]][1]
        regrets = [f"{int(64 * w)}: {regret({k: runs for k, runs in cells[(w, d, T)].items()}, k0, lambda row: row[1]):+.4f}" if k0 in cells[(w, d, T)] else f"{int(64 * w)}: +nan" for w in ws]
        fits_text = ", ".join(f"{int(64 * w)} [{fit_ci[w][0]:+.2f}, {fit_ci[w][1]:+.2f}]" for w in ws if fit_ci[w])
        print(f"  depth x{d:g} T {T}: fitted optimum 68% {fits_text or 'n/a'}; drift {drift:+.2f}{uncertainty}  regret " + ", ".join(regrets))
    anytime = load(args.anytime_out)
    if anytime:
        print("\nAnytime (shipped: alpha 1/2, level 1) gap to the tuned cosine-to-0 of the same length, test, r on val:")
        for r in anytime:
            gaps = []
            for T, row in sorted(r["checkpoints"].items(), key=lambda kv: int(kv[0])):
                powers = [k for k in row if k.startswith("r")]
                rk = min(powers, key=lambda k: row[k]["val"])
                c = best_test.get((r["width"], r["depth"], int(T), r["seed"]))
                gaps.append(f"T {T}: {row[rk]['test']:.4f} ({rk}, last {row['last']['test']:.4f})"
                            + (f" gap {row[rk]['test'] - c:+.4f}" if c is not None else " gap -"))
            print(f"  d_model {int(64 * r['width'])} depth x{r['depth']:g} seed {r['seed']} alpha {r['alpha']:g} "
                  f"level {r['level']:g} t0 {r['t0']}: " + "; ".join(gaps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--widths", default="4,16")
    ap.add_argument("--depth", type=float, default=4.0)
    ap.add_argument("--steps", default="4000")
    ap.add_argument("--peaks", default="-8,-7.5,-7,-6.5,-6")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--sweep-out", default="results/gpt_long_sweep.jsonl")
    ap.add_argument("--anytime-out", default="results/gpt_long_anytime.jsonl")
    args = ap.parse_args()
    if args.sweep:
        sweep(args)
    if args.report:
        report(args)


if __name__ == "__main__":
    main()
