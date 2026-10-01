"""Measure gamma: how the tuned peak lr of a cosine-to-0 schedule shrinks with the run length T.

The anytime theory (findings, 2026-10-02) says a duration-free schedule keeps a bounded loss ratio to
per-length tuning only if its decay exponent equals gamma, the horizon exponent of the tuned peak
(eta_peak* ~ T^-gamma), a landscape quantity the SDE argument does not fix (the engine's duration rule
assumed 1/2). This tunes cosine-to-0 per T on a quarter-octave grid (extended while the best is at an
edge), locates the peak by a quadratic fit in log2-lr on validation loss, and fits gamma across T.

    python -m experiments.peak_horizon --width 2 --steps 1000,4000,16000
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from experiments.anytime_eval import CENTRE, cosine
from experiments.geometry_presets import BASE, data


def tuned_peak(width, depth, seed, steps, split, start):
    """log2 peak on validation (quadratic fit around the best grid point), the grid, and its losses."""
    results = {k: cosine(width, depth, seed, steps, k, 0.0, split)["val"] for k in (start - 0.25, start, start + 0.25)}
    for _ in range(8):
        best = min(results, key=results.get)
        if best == min(results):
            results[best - 0.25] = cosine(width, depth, seed, steps, best - 0.25, 0.0, split)["val"]
        elif best == max(results):
            results[best + 0.25] = cosine(width, depth, seed, steps, best + 0.25, 0.0, split)["val"]
        else:
            break
    best = min(results, key=results.get)
    near = sorted(results, key=lambda k: abs(k - best))[:3]
    a, b, _ = np.polyfit(near, [results[k] for k in near], 2)
    peak = -b / (2 * a) if a > 0 else best
    return peak, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--depth", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", default="1000,4000,16000")
    args = ap.parse_args()
    split = data()
    peaks = {}
    for T in (int(x) for x in args.steps.split(",")):
        start = round((CENTRE[args.width] - 0.4 * math.log2(T / 2000)) * 4) / 4   # between the 1/3 and 1/2 guesses
        peak, grid = tuned_peak(args.width, args.depth, args.seed, T, split, start)
        peaks[T] = peak
        print(f"d_model {int(BASE['d_model'] * args.width)} seed {args.seed} T {T}: tuned peak 2^{peak:.2f}  "
              f"(val by log2 lr: " + ", ".join(f"{k:g}: {v:.4f}" for k, v in sorted(grid.items())) + ")", flush=True)
    Ts = sorted(peaks)
    gamma = -np.polyfit(np.log2(Ts), [peaks[T] for T in Ts], 1)[0]
    print(f"gamma (peak ~ T^-gamma) = {gamma:.3f}", flush=True)


if __name__ == "__main__":
    main()
