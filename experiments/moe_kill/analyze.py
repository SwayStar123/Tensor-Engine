"""Read the kill tests' runs as PREREGISTRATION.md fixes: K1's expert-lr optima, shifts and regrets; K2's
imbalance statistic per cell and arm."""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from statistics import mean, stdev

from experiments.moe_kill.model import K
from experiments.moe_kill.run import order_factor
from experiments.moe_kill.sweep import EXPERT_OCTAVES, EXPERTS, K2_TOKENS, REST_OCTAVES, SEEDS

HYPOTHESES = {"engine": 0.0, "iso-temperature": -2.0, "equal displacement": 2.0, "published shared-lr fit": -1.0}
WINDOWS = ((0, 200), (400, 600), (800, 1000))


def load(out, stage):
    runs = []
    for path in sorted(glob.glob(f"{out}/{stage}_*.json")):
        with open(path) as handle:
            runs.append(json.load(handle))
    return runs


def vertex(xs, ys):
    """(optimum, censored): the vertex of the parabola through the grid argmin and its neighbours; the argmin itself,
    censored, at an edge."""
    i = min(range(len(ys)), key=ys.__getitem__)
    if i in (0, len(ys) - 1) or not all(map(math.isfinite, ys[i - 1:i + 2])):
        return xs[i], True
    below, at, above = ys[i - 1:i + 2]
    return xs[i] + (xs[i + 1] - xs[i]) / 2 * (below - above) / (below - 2 * at + above), False


def k1(out):
    losses = defaultdict(dict)                 # (experts, seed, horizon) -> {(expert octaves, rest octaves): loss}
    balance = defaultdict(list)
    for run in load(out, "k1"):
        for horizon in ("16", "64", "256", "1024"):
            cell = losses[run["experts"], run["seed"], int(horizon)]
            cell[run["expert_octaves"], run["rest_octaves"]] = run["val"].get(horizon, math.inf)
        if run["loads"] and (run["expert_octaves"], run["rest_octaves"]) == (0.0, 0.0):
            last = run["loads"][-1]
            balance[run["experts"]].append((max(last["max_share"]), min(last["min_share"])))
    print("K1 runs:", sum(len(c) for c in losses.values()) // 4)
    for experts, shares in sorted(balance.items()):
        print(f"  E={experts}: last-window share of k/N at the grid centre, max {max(s[0] for s in shares):.2f} "
              f"min {min(s[1] for s in shares):.2f}")
    profile = lambda cell: [min(cell.get((e, r), math.inf) for r in REST_OCTAVES) for e in EXPERT_OCTAVES]
    diagonal = lambda cell: [cell.get((e, e), math.inf) for e in EXPERT_OCTAVES]
    for label, curve in (("expert group (profile over rest lr)", profile), ("shared lr (diagonal)", diagonal)):
        print(f"\n== {label}: optimum in octaves about the base lr, * = at the grid edge ==")
        for horizon in (16, 64, 256, 1024):
            optimum = {}
            for experts in EXPERTS:
                for seed in SEEDS:
                    optimum[experts, seed] = vertex(EXPERT_OCTAVES, curve(losses[experts, seed, horizon]))
                averaged = [mean(curve(losses[experts, seed, horizon])[i] for seed in SEEDS)
                            for i in range(len(EXPERT_OCTAVES))]
                optimum[experts, "mean"] = vertex(EXPERT_OCTAVES, averaged)
            show = lambda o: f"{o[0]:+.2f}{'*' if o[1] else ''}"
            for experts in EXPERTS:
                print(f"T={horizon:5d} E={experts:3d} seeds " + " ".join(show(optimum[experts, s]) for s in SEEDS)
                      + f" | seed-mean curve {show(optimum[experts, 'mean'])}")
            for experts in EXPERTS[1:]:
                shifts = [optimum[experts, s][0] - optimum[EXPERTS[0], s][0] for s in SEEDS]
                print(f"T={horizon:5d} shift E={EXPERTS[0]}->{experts}: " + " ".join(f"{x:+.2f}" for x in shifts)
                      + f" (mean {mean(shifts):+.2f}, sd {stdev(shifts):.2f}); seed-mean curve "
                      f"{optimum[experts, 'mean'][0] - optimum[EXPERTS[0], 'mean'][0]:+.2f}")
    print("\n== regret at E=64 (nats, seed mean): loss at E=4's optimum moved by each hypothesis minus E=64's best ==")
    for horizon in (16, 64, 256, 1024):
        grid = sorted(losses[EXPERTS[0], SEEDS[0], horizon])
        averaged = {e: {point: mean(losses[e, s, horizon].get(point, math.inf) for s in SEEDS) for point in grid}
                    for e in EXPERTS}
        base = min((p for p in grid if p[1] in REST_OCTAVES), key=averaged[EXPERTS[0]].__getitem__)
        target = averaged[EXPERTS[-1]]
        best = min(grid, key=target.__getitem__)
        scatter = stdev(losses[EXPERTS[-1], s, horizon][best] for s in SEEDS)
        row = []
        for name, shift in HYPOTHESES.items():
            moved = (base[0] + shift, base[1])
            row.append(f"{name} {target[moved] - target[best]:+.4f}" if moved in target else f"{name} off-grid")
        print(f"T={horizon:5d} E=4 optimum {base}, E=64 best {best} loss {target[best]:.4f} (seed sd {scatter:.4f}): "
              + "; ".join(row))
        curve = [min(target.get((e, r), math.inf) for r in REST_OCTAVES) for e in EXPERT_OCTAVES]
        print("        E=64 profile minus best: " + " ".join(f"{x - target[best]:+.3f}" for x in curve))
        curve = [min(averaged[EXPERTS[0]].get((e, r), math.inf) for r in REST_OCTAVES) for e in EXPERT_OCTAVES]
        print("        E=4  profile minus best: " + " ".join(f"{x - min(curve):+.3f}" for x in curve))


def k2(out):
    cells = defaultdict(list)
    for run in load(out, "k2"):
        arm = run["tag"].split("_")[1]
        cells[arm, run["experts"], run["tokens"]].append(run)
    reference = (EXPERTS[0], K2_TOKENS[0])
    for experts, tokens in [reference]:
        cells["fixed", experts, tokens] = cells["rule", experts, tokens]      # the arms coincide there
    print("\n== K2: S = systematic imbalance x sqrt(c) (seed mean, [per seed]); step-load = per-step load error x "
          "sqrt(c); sigma, sensitivity d ln p / d b and its Gaussian form lambda / sigma, last window ==")
    table = {}
    for (arm, experts, tokens), runs in sorted(cells.items()):
        c = tokens * K / experts
        for lo, hi in WINDOWS:
            per_seed = []
            for run in runs:
                cross = [x for probe in run["probes"] if lo < probe["step"] <= hi for x in probe["cross"]]
                per_seed.append(math.copysign(math.sqrt(abs(mean(cross)) * c), mean(cross)))
            table[arm, experts, tokens, hi] = mean(per_seed)
            loads = [mean(w["step_rms"]) * math.sqrt(c) for run in runs for w in run["loads"] if lo < w["step"] <= hi]
            scores = [s for run in runs for w in run["loads"] if w["step"] == hi for s in w["scores"]]
            sigma, sensitivity = mean(s["sigma"] for s in scores), mean(s["sensitivity"] for s in scores)
            step = runs[0]["step"]
            print(f"{arm:5s} E={experts:3d} P={tokens:6d} gamma={step:.2e} window<= {hi:4d}: S={mean(per_seed):.3f} "
                  f"[{' '.join(f'{x:.2f}' for x in per_seed)}] step-load={mean(loads):.2f} sigma={sigma:.3f} "
                  f"sens={sensitivity:.1f} (lambda/sigma {order_factor(experts) / sigma:.1f}) "
                  f"r_gauss={order_factor(experts) * step * math.sqrt(c) / sigma:.2f} "
                  f"r_measured={sensitivity * step * math.sqrt(c):.2f} "
                  f"val={mean(run['val'][str(max(map(int, run['val'])))] for run in runs):.4f}")
    for hi in (w[1] for w in WINDOWS):
        for arm in ("rule", "fixed"):
            values = {(e, p): table[arm, e, p, hi] for e in EXPERTS for p in K2_TOKENS if (arm, e, p, hi) in table}
            along_tokens = [values[e, K2_TOKENS[1]] / values[e, K2_TOKENS[0]] for e in EXPERTS]
            along_experts = [values[EXPERTS[-1], p] / values[EXPERTS[0], p] for p in K2_TOKENS]
            print(f"window<= {hi}: {arm} arm S max/min {max(values.values()) / min(values.values()):.2f}; along tokens "
                  f"x{' x'.join(f'{x:.2f}' for x in along_tokens)}; along E 4->64 "
                  f"x{' x'.join(f'{x:.2f}' for x in along_experts)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("k1", "k2"))
    p.add_argument("--out", required=True)
    args = p.parse_args()
    {"k1": k1, "k2": k2}[args.stage](args.out)
