"""The depth law's own model through the check's estimator, and the detector.

Law: n Gbar_l = -sum_{l' >= l} w_l' (exact), the write alignments w_l' independent across sublayers at init with mean
square s_kind / L^2. Null: Gaussian w over P positions (P from the spread of ms(w)
over one model's blocks) times one log-normal size per model (the seeds' spread of a model's mean ms(w)), both read on
the constants' seeds, the constants s_kind from the constants' seeds at their deepest depths, the same
depths and seed count as the tested seeds, slopes by `validate.fit`'s estimator.

    python null_walk.py CONSTANTS.pkl TESTED.pkl [TESTED.pkl ...]
"""
import pickle
import sys
from collections import defaultdict

import numpy as np

N = 4                                       # streams
KINDS = ("sinkhorn", "sinkhorn_1", "sinkhorn_2", "sinkhorn_3")     # enc attn, enc moe, dec attn, dec moe
REPLICATIONS = 400
STATISTICS = {"pooled": lambda L: range(L), "middle": lambda L: [L // 2], "last": lambda L: [L - 1]}
ALTERNATIVES = {"pooled": (0.0, -1.0), "middle": (0.0, -1.0), "last": (0.0, -0.5, -1.0)}

constants = pickle.load(open(sys.argv[1], "rb"))
tested = [row for path in sys.argv[2:] for row in pickle.load(open(path, "rb"))]
deep = sorted({r["depth"] for r in constants})[-2:]
seeds_c = sorted({r["seed"] for r in constants})
# per (kind, deep depth), the seeds' mean over the stack's blocks of L^2 ms(w)
scaled = {(kind, L): [np.mean([r["w"] * L ** 2 for r in constants
                               if r["seed"] == seed and r["name"] == kind and r["depth"] == L]) for seed in seeds_c]
          for kind in KINDS for L in deep}
s = {kind: float(np.mean([scaled[kind, L] for L in deep])) for kind in KINDS}
# P: within one model a kind's blocks spread in ms(w) by 2 / P (squared, relative); common: the spread over seeds of
# the log of a model's mean L^2 ms(w) / s over all its sublayers (one factor per model, every sublayer's size)
within = [np.var(v := [r["w"] for r in constants if r["seed"] == seed and r["name"] == kind and r["depth"] == L],
                 ddof=1) / np.mean(v) ** 2 for seed in seeds_c for kind in KINDS for L in deep]
positions = max(1, round(2 / float(np.median(within))))
models = [np.log(np.mean([scaled[kind, L][i] / s[kind] for kind in KINDS])) for L in deep for i in range(len(seeds_c))]
common = float(np.std(models, ddof=1))
print("constants L^2 ms(w):", {k: round(v, 2) for k, v in s.items()}, "from depths", deep, "| positions", positions,
      "| common log-spread", round(common, 3))


def slopes(values, xs):
    x = np.log(np.array(xs, dtype=float))
    weights = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return (weights[:, None] * np.log(np.asarray(values))).sum(0)


def walk(L, rng):
    """{(kind, block): ms(G)} of one seed's model at depth L under the law."""
    order = [(kind, block) for stack in (KINDS[:2], KINDS[2:]) for block in range(L) for kind in stack]
    size = np.exp(rng.normal(0, common) / 2)
    w = np.stack([rng.normal(0, size * np.sqrt(s[kind]) / L, positions) for kind, _ in order])
    later = np.cumsum(w[::-1], axis=0)[::-1]
    return {key: float((later[i] ** 2).mean()) / N ** 2 for i, key in enumerate(order)}


def measured(depths, seeds):
    by = {(r["name"], r["depth"], r["seed"], r["block"]): r["G"] for r in tested}
    return {(kind, L, seed): {(kind, b): by[kind, L, seed, b] for b in range(L)}
            for kind in KINDS for L in depths for seed in seeds}


def statistic(models, kind, what, depths, seeds):
    pick = STATISTICS[what]
    values = [[np.sqrt(np.mean([models[kind, L, seed][kind, b] for b in pick(L)])) for seed in seeds] for L in depths]
    found = slopes(values, depths)
    return found.mean(), found.std(ddof=1) / np.sqrt(len(found))


all_depths = sorted({r["depth"] for r in tested})
windows = [w for w in ([L for L in all_depths if L <= 8], [L for L in all_depths if L >= 8],
                       [L for L in all_depths if L >= 4], all_depths) if len(w) >= 3]
rng = np.random.default_rng(0)
print("kind statistic window seeds | measured se | null mean sd | z(null) | detector: alternative t")
for depths in dict.fromkeys(map(tuple, windows)):
    seeds = sorted(set.intersection(*({r["seed"] for r in tested if r["depth"] == L} for L in depths)))
    data = measured(depths, seeds)
    null = defaultdict(list)
    for _ in range(REPLICATIONS):
        drawn = {}
        for L in depths:
            for seed in seeds:
                model = walk(L, rng)
                drawn.update({(kind, L, seed): model for kind in KINDS})
        for kind in KINDS:
            for what in STATISTICS:
                null[kind, what].append(statistic(drawn, kind, what, depths, seeds)[0])
    for kind in KINDS:
        for what in STATISTICS:
            mean, se = statistic(data, kind, what, depths, seeds)
            centre, spread = np.mean(null[kind, what]), np.std(null[kind, what], ddof=1)
            fired = " ".join(f"{alt:+.1f}:{(mean - alt) / se:+.1f}" for alt in ALTERNATIVES[what])
            print(f"{kind:11s} {what:7s} {depths[0]}..{depths[-1]} {len(seeds):2d} | {mean:+.3f} {se:.3f} | "
                  f"{centre:+.3f} {spread:.3f} | {(mean - centre) / np.hypot(spread, se):+.1f} | {fired}")
