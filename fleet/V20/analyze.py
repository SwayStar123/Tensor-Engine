"""F200-V20 analysis (PREREG.md): per-seed optimum estimates, P1 regret, P2 planted shifts, P3 control drift and the
power table, as markdown on stdout.

    python fleet/V20/analyze.py RUNS.csv
"""
from __future__ import annotations

import csv
import math
import sys
from statistics import NormalDist, mean, stdev

import numpy as np

from run import DELTAS, REFERENCE, SEEDS, WIDTHS, mean_argmin, transferred

TAU, Z, STEP = 1 / 12, 1.645, 0.25
NORMAL = NormalDist()
DESIGNS = ((64, 128), (64, 256), (64, 512), (64, 2048), (1024, 2048), (256, 2048), (64, 256, 1024),
           (512, 1024, 2048), (256, 512, 1024, 2048), WIDTHS)
RNG = np.random.default_rng(20)
BOOT = 4000


def load(path):
    """{(arm, width): {log2 lr: [loss per seed]}} over the search rows, and the control arm's with the transfer rows."""
    search, everything = {}, {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            key, lr = (int(row["arm"]), int(row["width"])), float(row["log2_lr"])
            everything.setdefault(key, {}).setdefault(lr, []).append(float(row["loss"]))
            if row["stage"] != "transfer":
                search.setdefault(key, {}).setdefault(lr, []).append(float(row["loss"]))
    return search, everything


def optimum(cell, seed):
    """One seed's optimum (PREREG): the quarter-octave grid's argmin of log loss, parabola-refined; and whether it
    was refined."""
    best = mean_argmin(cell, list(cell))
    fine = [best]
    while fine[0] - STEP in cell:
        fine.insert(0, fine[0] - STEP)
    while fine[-1] + STEP in cell:
        fine.append(fine[-1] + STEP)
    value = {lr: math.log(cell[lr][seed]) if math.isfinite(cell[lr][seed]) else math.inf for lr in fine}
    at = min(fine, key=value.get)
    left, right = value.get(at - STEP, math.inf), value.get(at + STEP, math.inf)
    curvature = left + right - 2 * value[at]
    if not math.isfinite(curvature) or curvature <= 0:
        return at, False
    return at + STEP * (left - right) / (2 * curvature), True


def slope(xs, ys):
    return float(np.polyfit(xs, ys, 1)[0])


def interval(samples, level=0.95):
    return np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])


def power(shift, se):
    """P(|D̂| − Z·se > τ) for D̂ ~ N(shift, se²)."""
    return NORMAL.cdf((shift - TAU) / se - Z) + NORMAL.cdf((-shift - TAU) / se - Z)


def least_seeds(shift, unit_se, target):
    return next((s for s in range(2, 2001) if power(shift, unit_se / math.sqrt(s)) >= target), None)


def main():
    search, everything = load(sys.argv[1])
    seeds = range(len(SEEDS))
    estimates = {key: [optimum(cell, seed) for seed in seeds] for key, cell in search.items()}
    points = {key: np.array([value for value, _ in cell]) for key, cell in estimates.items()}
    log_n = {width: math.log2(width) for width in WIDTHS}

    print("## Optimum estimates (log2 base lr; mean ± s.d. over seeds; parabola-refined seeds of 5)\n")
    print("| δ | " + " | ".join(str(width) for width in WIDTHS) + " |")
    print("|---|" + "---|" * len(WIDTHS))
    for arm, delta in enumerate(DELTAS):
        cells = [f"{points[arm, w].mean():.3f} ± {points[arm, w].std(ddof=1):.3f} ({sum(r for _, r in estimates[arm, w])})"
                 for w in WIDTHS]
        print(f"| {delta} | " + " | ".join(cells) + " |")

    sigma = {width: math.sqrt(mean(points[arm, width].var(ddof=1) for arm in range(len(DELTAS)))) for width in WIDTHS}
    print("\nNoise σ per width (pooled over arms, octaves): "
          + ", ".join(f"{width}: {sigma[width]:.3f}" for width in WIDTHS))

    def resampled(arm):
        return {width: RNG.choice(points[arm, width], len(SEEDS)) for width in WIDTHS}

    def drift(sample, widths=WIDTHS):
        return slope([log_n[w] for w in widths for _ in sample[w]], [v for w in widths for v in sample[w]])

    control = {width: points[0, width] for width in WIDTHS}
    control_slope = drift(control)
    low, high = interval([drift(resampled(0)) for _ in range(BOOT)])
    print(f"\n## P3 control drift\n\nslope of the δ = 0 optimum against log2 n over 64..2048: {control_slope:+.4f} "
          f"octave/octave, 95% seed-bootstrap [{low:+.4f}, {high:+.4f}]; over 256..2048: "
          f"{drift(control, WIDTHS[2:]):+.4f}")

    print("\n## P2 planted shift (arm optimum − control optimum, octaves)\n")
    print("| δ | " + " | ".join(f"{w}: measured (s.e.) / predicted" for w in WIDTHS)
          + " | slope [95%] | predicted | verdict |")
    print("|---|" + "---|" * (len(WIDTHS) + 3))
    for arm, delta in list(enumerate(DELTAS))[1:]:
        cells, inside = [], True
        for width in WIDTHS:
            shift = points[arm, width].mean() - points[0, width].mean()
            se = math.sqrt((points[arm, width].var(ddof=1) + points[0, width].var(ddof=1)) / len(SEEDS))
            predicted = -float(delta) * math.log2(width / REFERENCE)
            inside &= abs(shift - predicted) <= 2 * se
            cells.append(f"{shift:+.3f} ({se:.3f}) / {predicted:+.3f}")
        fitted = drift({w: points[arm, w] for w in WIDTHS}) - control_slope
        low, high = interval([drift(resampled(arm)) - drift(resampled(0)) for _ in range(BOOT)])
        verdict = "holds" if inside and low <= -float(delta) <= high else "fails"
        print(f"| {delta} | " + " | ".join(cells)
              + f" | {fitted:+.4f} [{low:+.4f}, {high:+.4f}] | {-float(delta):+.4f} | {verdict} |")

    print("\n## P1 regret of the transferred lr (control arm, relative to the leave-one-seed-out grid winner)\n")
    with open(sys.argv[1], newline="") as handle:
        wanted, _ = transferred([row for row in csv.DictReader(handle) if row["stage"] != "transfer"])
    winner = {width: mean_argmin(search[0, width], list(search[0, width])) for width in WIDTHS}

    def regrets(width, lr):
        cell, out = everything[0, width], []
        for seed in seeds:
            others = {point: [loss for k, loss in enumerate(losses) if k != seed]
                      for point, losses in search[0, width].items()}
            best = cell[mean_argmin(others, list(others))][seed]
            out.append((cell[lr][seed] - best) / best)
        return np.array(out)

    print("| width | grid winner | from 64: lr, regret (s.e.) | from n/2: lr, regret (s.e.) |")
    print("|---|---|---|---|")
    table = {}
    for width in WIDTHS[1:]:
        table[width] = [regrets(width, winner[source]) for source in (REFERENCE, width // 2)]
        print(f"| {width} | {winner[width]:+.2f} | " + " | ".join(
            f"{winner[source]:+.2f}, {r.mean():+.4f} ({r.std(ddof=1) / math.sqrt(len(r)):.4f})"
            for source, r in zip((REFERENCE, width // 2), table[width])) + " |")
    for column, label in enumerate(("from 64", "from n/2")):
        widths = [w for w in WIDTHS[1:] if not (column and w == 2 * REFERENCE)] if column else list(WIDTHS[1:])
        means = np.array([table[w][column].mean() for w in widths])
        xs = [log_n[w] for w in widths]
        draws = []
        for _ in range(BOOT):
            picks = RNG.integers(len(SEEDS), size=(len(widths), len(SEEDS)))
            draws.append([table[w][column][pick].mean() for w, pick in zip(widths, picks)])
        draws = np.array(draws)
        low, high = interval([slope(xs, row) for row in draws], 0.90)
        line = f"{label}: linear slope of regret per octave of width {slope(xs, means):+.5f}, 90% [{low:+.5f}, {high:+.5f}]"
        if (means > 0).all():
            positive = draws[(draws > 0).all(axis=1)]
            low, high = interval([slope(xs, np.log2(row)) for row in positive], 0.90)
            line += (f"; log-log slope {slope(xs, np.log2(means)):+.3f}, 90% [{low:+.3f}, {high:+.3f}] "
                     f"({len(positive)}/{BOOT} all-positive draws)")
        else:
            line += "; log-log slope undefined (a mean regret ≤ 0)"
        print("\n" + line)

    print(f"\n## Power table (τ = 1/12 octave, one-sided z = {Z}, σ pooled over the design's widths)\n")
    print("End-to-end reading: detect when |D̂| − z·se > τ, D̂ = b̂·log2(n_max/n_min). Cells: normal-theory power at "
          "S = 3 / 5 / 8 seeds per width; least S for power ≥ 0.8 / ≥ 0.9; seed-bootstrap detection rate of the "
          "planted arm's own estimates at S = 3 / 5 (control-arm mean subtracted per width, so the control's drift "
          "is not counted as signal).\n")
    print("| design | σ | δ = 0 false alarm S=5 (zero drift / measured control drift) | "
          + " | ".join(f"δ = {delta}" for delta in DELTAS[1:]) + " |")
    print("|---|---|---|" + "---|" * (len(DELTAS) - 1))
    slope_rows = []
    for design in DESIGNS:
        xs = np.array([log_n[w] for w in design])
        span, sxx = xs.max() - xs.min(), ((xs - xs.mean()) ** 2).sum()
        noise = math.sqrt(mean(sigma[w] ** 2 for w in design))
        unit_b = noise / math.sqrt(sxx)
        unit = unit_b * span
        measured = drift(control, design) * span
        cells = [f"{power(0, unit / math.sqrt(5)):.3f} / {power(measured, unit / math.sqrt(5)):.3f} (D = {measured:+.3f})"]
        slope_cells = []
        for arm, delta in list(enumerate(DELTAS))[1:]:
            shift = float(delta) * span
            theory = " / ".join(f"{power(shift, unit / math.sqrt(s)):.2f}" for s in (3, 5, 8))
            least = " / ".join(str(least_seeds(shift, unit, target)) for target in (0.8, 0.9))
            rates = []
            for s in (3, 5):
                hits = 0
                for _ in range(BOOT):
                    ys = [RNG.choice(points[arm, w], s).mean() - points[0, w].mean() for w in design]
                    hits += abs(slope(xs, ys)) * span - Z * unit / math.sqrt(s) > TAU
                rates.append(f"{hits / BOOT:.2f}")
            cells.append(f"{theory}; S ≥ {least}; boot {' / '.join(rates)}")
            slope_cells.append(" / ".join(f"{power(float(delta), unit_b / math.sqrt(s)):.2f}" for s in (3, 5, 8))
                               + "; S ≥ " + " / ".join(str(least_seeds(float(delta), unit_b, t)) for t in (0.8, 0.9)))
        name = "–".join(str(w) for w in design)
        print(f"| {name} | {noise:.3f} | " + " | ".join(cells) + " |")
        slope_rows.append(f"| {name} | " + " | ".join(slope_cells) + " |")
    print("\nPer-octave-slope reading (detect when |b̂| − z·se_b > τ): power at S = 3 / 5 / 8; least S for ≥ 0.8 / ≥ 0.9.\n")
    print("| design | " + " | ".join(f"δ = {delta}" for delta in DELTAS[1:]) + " |")
    print("|---|" + "---|" * (len(DELTAS) - 1))
    print("\n".join(slope_rows))


if __name__ == "__main__":
    main()
