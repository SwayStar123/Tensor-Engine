"""Compare phase 2 (`measured.json`) with the frozen phase 1 (`predictions.json`): prints the report's tables.

    python fleet/V31/analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import BATCHES, GAINS, HIGH, LOW, O4, RATIOS, SEEDS, crossover, slope

HERE = Path(__file__).parent
meas, pred = json.loads((HERE / "measured.json").read_text()), json.loads((HERE / "predictions.json").read_text())
WIDTHS = [16 * r for r in RATIOS]
WINDOWS = (("16-128", O4), ("32-256", LOW), ("256-2048", HIGH))


def series(batch, seed, gain, key):
    return [meas[f"{batch}/{r}/{seed}"][gain][key] for r in RATIOS]


def slopes(batch, gain, key, keep):
    """RMS slope (half the ms slope) per seed: mean, sd."""
    s = [0.5 * slope(WIDTHS, series(batch, seed, gain, key), keep) for seed in SEEDS]
    return np.mean(s), np.std(s, ddof=1)


def rho(batch, gain):
    """Per width: the seeds' geometric mean of ms(M) / ms(N)."""
    return [float(np.exp(np.mean([np.log(meas[f"{batch}/{r}/{s}"][gain]["M"] / meas[f"{batch}/{r}/{s}"][gain]["N"])
                                  for s in SEEDS]))) for r in RATIOS]


for batch in BATCHES:
    p = pred["results"][str(batch)]
    print(f"\n## B = {batch} (P = {batch * 16})\n")
    print("ln_f rho = ms(M)/ms(N) per width: measured | predicted | ratio")
    got = rho(batch, "ln_f")
    for w, m, row in zip(WIDTHS, got, p["rows"]):
        print(f"  n {w:5d}: {m:.3g} | {row['rho']:.3g} | {m / row['rho']:.2f}")
    print(f"n*: measured {crossover(WIDTHS, got):.1f} | predicted {p['summary']['n_star']:.1f}")
    print("slopes (RMS, mean +- seed sd): window: ln_f total | predicted | ln_f noise N | ln_f linear loss")
    for label, keep in WINDOWS:
        key = {"16-128": "o4", "32-256": "low", "256-2048": "high"}[label]
        t, n, l = slopes(batch, "ln_f", "g", keep), slopes(batch, "ln_f", "N", keep), slopes(batch, "ln_f", "lin", keep)
        print(f"  {label}: {t[0]:+.3f}+-{t[1]:.3f} | {-1 + p['summary'][f'bend_rho_{key}']:+.3f} | {n[0]:+.3f}+-{n[1]:.3f} "
              f"| {l[0]:+.3f}+-{l[1]:.3f}")
    print("controls: gain: rho at 32, 64 (ratio to ln_f's) | slope(g) - slope(N) over 32-256 | total slope 32-256 | rho's slope 32-2048")
    for gain in GAINS[1:]:
        r = rho(batch, gain)
        bend = np.mean([0.5 * (slope(WIDTHS, series(batch, s, gain, "g"), LOW) - slope(WIDTHS, series(batch, s, gain, "N"), LOW))
                        for s in SEEDS])
        print(f"  {gain}: {r[1]:.3g} ({r[1] / got[1]:.3f}), {r[2]:.3g} ({r[2] / got[2]:.3f}) | {bend:+.3f} | "
              f"{slopes(batch, gain, 'g', LOW)[0]:+.3f} | {slope(WIDTHS, r, set(WIDTHS[1:])):+.2f}")
    print(f"  ln_f rho's slope 32-128: {slope(WIDTHS, got, (32, 64, 128)):+.2f}, 512-2048: {slope(WIDTHS, got, (512, 1024, 2048)):+.2f}")
stars = {b: crossover(WIDTHS, rho(b, "ln_f")) for b in BATCHES}
print(f"\nP4: n*(B=32)/n*(B=2) = {stars[32] / stars[2]:.2f} (predicted "
      f"{pred['results']['32']['summary']['n_star'] / pred['results']['2']['summary']['n_star']:.2f}; sqrt(16) = 4)")
