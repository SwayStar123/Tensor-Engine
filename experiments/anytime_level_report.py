"""Report for `experiments.anytime_level` (T6's predictions P1-P4 on the transformer).

Selection on validation, losses reported on test (CLAUDE.md protocol):
* the cosine baseline per (seed, T): the tuned peak of each floor (from the `anytime_eval` cache), then the floor with
  the lower validation loss;
* each anytime arm's averaging power r per (seed, T) on validation (P3 reads its drift with T);
* the best alpha per level and T: on the seed-mean validation loss; a quadratic fit in alpha where three alphas exist.

    python -m experiments.anytime_level_report --out results/anytime_level.jsonl
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.reporting import bootstrap_optimum, mean_spread, quadratic_optimum

CACHE = "results/anytime_eval_cache.json"


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def baseline(cache, width, depth, seed, T):
    cells = [cache[k] for k in (f"{width}_{depth}_{seed}_{T}_{fl}" for fl in (0.1, 0.0)) if k in cache]
    if not cells:
        return None
    return min(cells, key=lambda c: c[1])          # (log2 peak, val, test), floor chosen on val


def chosen(row, powers):
    key = min(powers, key=lambda k: row[k]["val"])
    return key, row[key]


def fmt(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "      -       "
    return ("+" if np.mean(xs) >= 0 else "") + mean_spread(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/anytime_level.jsonl")
    ap.add_argument("--cache", default=CACHE)
    args = ap.parse_args()
    rows = load(args.out)
    for row in rows:
        row["alpha"] = round(row["alpha"], 4)
        row["level"] = round(row["level"], 4)
    with open(args.cache, encoding="utf-8") as f:
        cache = json.load(f)
    width, depth = rows[0]["width"], rows[0]["depth"]
    Ts = sorted({int(T) for r in rows for T in r["checkpoints"]})
    powers = [k for k in rows[0]["checkpoints"][str(Ts[0])] if k.startswith("r")]
    arms = sorted({(r["alpha"], r["level"]) for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    by = {(r["seed"], r["alpha"], r["level"]): r for r in rows}

    print(f"d_model {int(64 * width)}, seeds {seeds}; switch (t0, DoG angle) per seed: " + ", ".join(
        sorted({f"s{r['seed']}: {r['t0']}, " +
                ("pending" if r["eta0_dog"] is None else f"2^{np.log2(r['eta0_dog']):.2f}") for r in rows})))
    print("\nTuned cosine per seed (floor and peak chosen on val; test loss):")
    for T in Ts:
        cells = [baseline(cache, width, depth, s, T) for s in seeds]
        print(f"  T {T:6d}: " + "  ".join("missing" if c is None else f"{c[2]:.4f} (2^{c[0]:g})" for c in cells))

    def gap(seed, arm, T, which="avg"):
        r = by.get((seed,) + arm)
        c = baseline(cache, width, depth, seed, T)
        if r is None or c is None or str(T) not in r["checkpoints"]:
            return None
        row = r["checkpoints"][str(T)]
        loss = chosen(row, powers)[1]["test"] if which == "avg" else row["last"]["test"]
        return loss - c[2]

    for which in ("avg", "last"):
        title = "averaged (r on val)" if which == "avg" else "last iterate"
        print(f"\nGap to tuned cosine, {title}: mean ± sd over seeds (test)")
        print("  alpha  level  " + "".join(f"T={T:<14d}" for T in Ts))
        for arm in arms:
            print(f"  {arm[0]:.3f}  {arm[1]:4g}   " + "".join(f"{fmt([gap(s, arm, T, which) for s in seeds]):16s}" for T in Ts))

    print("\nalpha 1/3 minus alpha 1/2 (averaged, test; per-seed values), per level:")
    levels = sorted({a[1] for a in arms})
    for lv in levels:
        a3, a2 = (round(1 / 3, 4), lv), (0.5, lv)
        if a3 not in {a for a in arms} or a2 not in {a for a in arms}:
            continue
        line = []
        for T in Ts:
            d = [None if gap(s, a3, T) is None or gap(s, a2, T) is None else gap(s, a3, T) - gap(s, a2, T) for s in seeds]
            line.append(f"{fmt(d)} [{','.join('%+.3f' % x for x in d if x is not None)}]")
        print(f"  level {lv:4g}: " + " | ".join(f"T={T}: {c}" for T, c in zip(Ts, line)))

    print("\nBest arm per T by seed-mean validation (averaged), and its test gap:")
    for T in Ts:
        vals = {}
        for arm in arms:
            v = [chosen(by[(s,) + arm]["checkpoints"][str(T)], powers)[1]["val"] for s in seeds
                 if (s,) + arm in by and str(T) in by[(s,) + arm]["checkpoints"]]
            if len(v) == len(seeds):
                vals[arm] = np.mean(v)
        if vals:
            best = min(vals, key=vals.get)
            print(f"  T {T:6d}: alpha {best[0]:.3f} level {best[1]:g}  gap {fmt([gap(s, best, T) for s in seeds])}")

    print("\nBest alpha at each level (seed-mean val; quadratic fit over the alphas where >= 3 exist):")
    for which in ("avg", "last"):
        for lv in levels:
            alphas = sorted(a for a, l in arms if l == lv)
            out = []
            for T in Ts:
                means = []
                for a in alphas:
                    v = []
                    for s in seeds:
                        r = by.get((s, a, lv))
                        if r and str(T) in r["checkpoints"]:
                            row = r["checkpoints"][str(T)]
                            v.append(chosen(row, powers)[1]["val"] if which == "avg" else row["last"]["val"])
                    means.append(np.mean(v) if len(v) == len(seeds) else np.nan)
                if np.any(np.isnan(means)):
                    out.append("-")
                    continue
                optimum = quadratic_optimum(alphas, means)
                seed_grid = {s: {a: (chosen(by[(s, a, lv)]["checkpoints"][str(T)], powers)[1]["val"]
                                           if which == "avg" else by[(s, a, lv)]["checkpoints"][str(T)]["last"]["val"])
                                  for a in alphas} for s in seeds}
                fit_ci = bootstrap_optimum({1: seed_grid})[0][1]
                interval = "" if fit_ci is None else f" [68% {fit_ci[0]:.2f}, {fit_ci[1]:.2f}]"
                fit = "" if optimum.fit is None else f"; fit {optimum.fit:.2f}{interval}"
                flag = f"; {optimum.flag}" if optimum.flag else ""
                out.append(f"grid {optimum.grid:.2f}{fit}{flag}")
            print(f"  {which:4s} level {lv:4g} alphas {alphas}: " + "  ".join(f"T={T}: {o}" for T, o in zip(Ts, out)))

    print("\nr chosen on validation (per seed), per arm and T (P3: drift up with T when alpha > gamma?):")
    for arm in arms:
        cells = []
        for T in Ts:
            rs = [chosen(by[(s,) + arm]["checkpoints"][str(T)], powers)[0][1:] for s in seeds
                  if (s,) + arm in by and str(T) in by[(s,) + arm]["checkpoints"]]
            cells.append("/".join(rs) or "-")
        print(f"  alpha {arm[0]:.3f} level {arm[1]:4g}: " + "  ".join(f"T={T}: {c:10s}" for T, c in zip(Ts, cells)))

    print("\nAverage minus last iterate (test, seed mean), per arm and T:")
    for arm in arms:
        cells = []
        for T in Ts:
            d = [gap(s, arm, T) - gap(s, arm, T, "last") for s in seeds
                 if gap(s, arm, T) is not None and gap(s, arm, T, "last") is not None]
            cells.append(f"{np.mean(d):+.4f}" if d else "-")
        print(f"  alpha {arm[0]:.3f} level {arm[1]:4g}: " + "  ".join(f"T={T}: {c}" for T, c in zip(Ts, cells)))


if __name__ == "__main__":
    main()
