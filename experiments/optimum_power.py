"""Monte Carlo check of the release protocol's power analysis (PROTOCOL.md, "Noise floor and power").

Runs the protocol's own estimator on a synthetic quadratic landscape L = κ(x − x*)²/2 in log2 lr (κ = 1, x* = d)
with independent per-run loss noise σ = r·κh² and a per-seed common loss shift of std offset·σ: a 7-point half-octave
grid (2-point edge extension), seed 1 on the full grid, the other seeds at seed 1's best point ± 1, seeds averaged,
`analyze.parabola_optimum`; gate 2.1 through `analyze.drift_slope`; the claim rule through `analyze.claim_verdict`.
Validation of the derived formulas only; nothing here feeds the protocol.

    python -m experiments.optimum_power     # ~3 min
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.release.analyze import claim_verdict, drift_slope, parabola_optimum

H = 0.5
WIDTHS = (256, 512, 1024, 2048)


def se_formula(r, d, seeds):
    """Small-noise SE of the 3-point vertex: σ √((1 + 12 d²/h²) / (2 s)) / (κ h), with σ/(κh) = r h."""
    return r * H * math.sqrt((1 + 12 * d**2 / H**2) / (2 * seeds))


def vertex(centre, means):
    """Vertex of the parabola through (centre − h, centre, centre + h); no argmin re-selection, no fallback."""
    low, mid, high = means
    return centre + H * (low - high) / (2 * (low - 2 * mid + high))


def fixed_window(rng, r, d, seeds):
    """The vertex fit alone: points −h, 0, h around a known centre, every seed at each, no selection."""
    return vertex(0.0, [(x - d) ** 2 / 2 + r * H**2 * rng.standard_normal(seeds).mean() for x in (-H, 0.0, H)])


def estimate(rng, r, d, seeds, offset, restricted=False):
    """One landscape through the protocol's sweep and fit; restricted fits the vertex on the points every seed ran."""
    sigma = r * H**2

    def run(x, shift):
        return (x - d) ** 2 / 2 + shift + sigma * rng.standard_normal()

    shifts = offset * sigma * rng.standard_normal(seeds)
    curve = {x: [run(x, shifts[0])] for x in (H * (i - 3) for i in range(7))}
    while True:
        xs = sorted(curve)
        best = min(xs, key=lambda x: curve[x][0])
        if best not in (xs[0], xs[-1]):
            break
        step = -H if best == xs[0] else H
        for k in (1, 2):
            curve[best + k * step] = [run(best + k * step, shifts[0])]
    for seed in range(1, seeds):
        for x in (best - H, best, best + H):
            curve[x].append(run(x, shifts[seed]))
    if restricted:
        return vertex(best, [float(np.mean(curve[x])) for x in (best - H, best, best + H)])
    xs = sorted(curve)
    return parabola_optimum(xs, [float(np.mean(curve[x])) for x in xs])


def spread(sample, d):
    return float(np.std(np.asarray(sample) - d))


def robust_spread(sample):
    """The 5-95% half-width over 1.645: the sd of a normal, insensitive to the vertex ratio's heavy tails."""
    low, high = np.quantile(sample, (0.05, 0.95))
    return float((high - low) / (2 * 1.645))


def main():
    rng = np.random.default_rng(0)
    print("Vertex SE (octaves), fixed window, s = 3: small-noise formula vs MC robust sd (20000 draws)")
    for r in (0.05, 0.1, 0.25, 0.5):
        cells = []
        for d in (0.0, 0.125, 0.25):
            mc = robust_spread([fixed_window(rng, r, d, 3) for _ in range(20000)])
            cells.append(f"d={d}: {se_formula(r, d, 3):.4f} vs {mc:.4f}")
        print(f"  r={r:<5} " + "  ".join(cells))

    print("Protocol estimator SE (octaves) vs seeds; offset 0 / 1σ; [restricted fit, offset 1σ, robust sd] (5000 draws)")
    for r in (0.25, 0.5, 1.0):
        for d in (0.0, 0.25):
            cells = []
            for seeds in (3, 8, 16):
                full = [spread([estimate(rng, r, d, seeds, off) for _ in range(5000)], d) for off in (0.0, 1.0)]
                restricted = robust_spread([estimate(rng, r, d, seeds, 1.0, True) for _ in range(5000)])
                cells.append(f"s={seeds}: {full[0]:.3f}/{full[1]:.3f} [{restricted:.3f}]")
            print(f"  r={r:<5} d={d:<5} " + "  ".join(cells))

    print("Gate 2.1 under its null (optimum fixed at all 4 widths), s = 3, offset 1σ: P(fail) range / slope (4000)")
    for r in (0.25, 0.5, 0.75, 1.0):
        for d in (0.0, 0.25):
            fails = np.zeros(2)
            for _ in range(4000):
                optima = [estimate(rng, r, d, 3, 1.0) for _ in WIDTHS]
                fails += [max(optima) - min(optima) > 0.75, abs(drift_slope(WIDTHS, optima)) > 0.25]
            print(f"  r={r:<5} d={d:<5} range {fails[0] / 4000:.3f}  slope {fails[1] / 4000:.3f}")

    print("Claim rule ('matches' iff |mean gap| <= larger range): P(matches) vs true gap δ/σ (20000)")
    for seeds in (3, 5, 10):
        cells = []
        for gap in (0, 1, 2, 3, 4):
            hits = [claim_verdict(gap + rng.standard_normal(seeds), rng.standard_normal(seeds))["matches"] for _ in range(20000)]
            cells.append(f"δ={gap}σ: {np.mean(hits):.3f}")
        print(f"  s={seeds:<3} " + "  ".join(cells))


if __name__ == "__main__":
    main()
