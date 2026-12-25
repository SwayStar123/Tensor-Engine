"""F200-V20 post-hoc (not pre-registered; REPORT.md says why): the optimum estimate's between-cell noise, the power
table with it, and the divergence edge as an alternative statistic.

    python fleet/V20/posthoc.py RUNS.csv
"""
from __future__ import annotations

import math
import sys

import numpy as np

from analyze import DESIGNS, TAU, Z, load, optimum, power
from run import DELTAS, REFERENCE, SEEDS, WIDTHS


def main():
    search, _ = load(sys.argv[1])
    seeds = range(len(SEEDS))
    points = {key: np.array([optimum(cell, seed)[0] for seed in seeds]) for key, cell in search.items()}
    # the plant is an exact reparametrisation: every arm's optimum plus δ·log2(n/64) estimates the control's optimum
    aligned = {(arm, w): points[arm, w].mean() + float(DELTAS[arm]) * math.log2(w / REFERENCE)
               for arm in range(len(DELTAS)) for w in WIDTHS}
    between = {w: np.var([aligned[arm, w] for arm in range(len(DELTAS))], ddof=1) for w in WIDTHS}
    within = {w: np.mean([points[arm, w].var(ddof=1) for arm in range(len(DELTAS))]) for w in WIDTHS}
    print("| width | s.d. of the 4 arms' aligned cell means | expected from seeds alone (σ/√5) |\n|---|---|---|")
    for w in WIDTHS:
        print(f"| {w} | {math.sqrt(between[w]):.3f} | {math.sqrt(within[w] / len(SEEDS)):.3f} |")
    sigma2 = float(np.mean(list(within.values())))
    cell2 = max(float(np.mean(list(between.values()))) - sigma2 / len(SEEDS), 0.0)
    print(f"\npooled: seed σ = {math.sqrt(sigma2):.3f}, cell-level σ_c = {math.sqrt(cell2):.3f} octaves "
          f"(18 d.f.; does not shrink with seeds)\n")

    print("| design | " + " | ".join(f"δ = {d}: power S=3 / 5 / 8 / ∞; least S for 0.8" for d in DELTAS[1:]) + " |")
    print("|---|" + "---|" * (len(DELTAS) - 1))
    for design in DESIGNS:
        xs = np.log2(design)
        span, sxx = xs.max() - xs.min(), ((xs - xs.mean()) ** 2).sum()
        se = lambda s: span * math.sqrt((cell2 + (sigma2 / s if s else 0.0)) / sxx)
        cells = []
        for delta in DELTAS[1:]:
            shift = float(delta) * span
            least = next((s for s in range(2, 2001) if power(shift, se(s)) >= 0.8), "unreachable")
            cells.append(" / ".join(f"{power(shift, se(s)):.2f}" for s in (3, 5, 8, 0)) + f"; {least}")
        print(f"| {'–'.join(map(str, design))} | " + " | ".join(cells) + " |")

    print("\nDivergence edge (largest coarse-grid log2 lr, step 1 octave, with a finite final loss; seed mean):\n")
    print("| δ | " + " | ".join(map(str, WIDTHS)) + " | slope | predicted |\n|---|" + "---|" * (len(WIDTHS) + 2))
    for arm, delta in enumerate(DELTAS):
        edge = [np.mean([max(lr for lr in search[arm, w] if lr == round(lr) and math.isfinite(search[arm, w][lr][s]))
                         for s in seeds]) for w in WIDTHS]
        print(f"| {delta} | " + " | ".join(f"{e:+.1f}" for e in edge)
              + f" | {np.polyfit(np.log2(WIDTHS), edge, 1)[0]:+.3f} | {-float(delta):+.3f} |")


if __name__ == "__main__":
    main()
