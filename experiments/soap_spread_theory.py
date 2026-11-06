"""SOAP's rotated-gradient spread from random-matrix theory vs the shipped optimizer step (validation, CPU).

`tensor_engine.gradient_spectrum` derives the participation ratio of the gradient's energy over SOAP's eigenbases
from the covariance spectra of the backward signals and the layer inputs. This runs the shipped transform
(`calculus.Rotated().execute`: EMA statistics, eigenbases refreshed every 10 steps, damped, float64) on gradients drawn
from that model, and measures the participation ratio of a fresh gradient's rotated energy per side, as a ratio of
expectations (the theory's statistic; the mean of per-realisation ratios is printed too).

    python -m experiments.soap_spread_theory --table size       # theory vs simulation, per width
    python -m experiments.soap_spread_theory --table exponent   # local exponents vs clip(2 (1 - a), 0, 1)
    python -m experiments.soap_spread_theory --table starved    # few samples: the identification threshold
    python -m experiments.soap_spread_theory --table implied    # decays implied by the measured spread (0.75, 0.2)

Spectra are power laws i^-a, the structural inputs; nothing is fitted. Seeds: 4 (mean +- sd over seeds).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import gradient_spectrum as gs
from tensor_engine.calculus import Rotated

EPS = 1e-5            # damping; float64 below, so eps / ||G||_F is far above the arithmetic's resolution
BETAS = (0.9, 0.99)


def gradient_factors(n_out: int, n_in: int, decay_out: float, decay_in: float, gen):
    """Square roots of the two covariances: random orthogonal frames times sqrt(spectrum)."""
    def factor(n, a):
        q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
        return q * torch.tensor(np.sqrt(gs.power_law(n, a)))
    return factor(n_out, decay_out), factor(n_in, decay_in)


def draw(factors, positions: int, gen) -> torch.Tensor:
    f_out, f_in = factors
    delta = f_out @ torch.randn(f_out.shape[0], positions, generator=gen, dtype=torch.float64)
    x = f_in @ torch.randn(f_in.shape[0], positions, generator=gen, dtype=torch.float64)
    return delta @ x.T / math.sqrt(positions)


def measure(n_out, n_in, decay_out, decay_in, positions, beta=0.99, steps=None, seed=0, reps=60, transform=None):
    """Energy statistics of fresh gradients over the executed eigenbases: (PR_left, PR_right) as ratios of expectations
    and as means of ratios. ``beta`` is the executed second-moment clock."""
    transform = transform or Rotated()
    steps = steps or math.ceil(8 / (1 - beta))
    gen = torch.Generator().manual_seed(seed)
    factors = gradient_factors(n_out, n_in, decay_out, decay_in, gen)
    state: dict = {}
    for t in range(1, steps + 1):
        transform.execute(draw(factors, positions, gen), state, t, (BETAS[0], beta), EPS)
    sums = np.zeros(4)
    ratios = np.zeros(2)
    for _ in range(reps):
        rotated = state["QL"].T @ draw(factors, positions, gen) @ state["QR"]
        left, right = (rotated ** 2).sum(1), (rotated ** 2).sum(0)
        sums += [float(left.sum() ** 2), float((left ** 2).sum()), float(right.sum() ** 2), float((right ** 2).sum())]
        ratios += [float(left.sum() ** 2 / (left ** 2).sum()), float(right.sum() ** 2 / (right ** 2).sum())]
    return np.array([sums[0] / sums[1], sums[2] / sums[3], *(ratios / reps)])


def theory(n_out, n_in, decay_out, decay_in, positions, beta=0.99, steps=None, population_basis=False):
    lam, mu = gs.power_law(n_out, decay_out), gs.power_law(n_in, decay_in)
    return (gs.participation(lam, mu, positions, beta, steps, population_basis),
            gs.participation(mu, lam, positions, beta, steps, population_basis))


def sweep(widths, decay_out, decay_in, positions, beta=0.99, seeds=4, steps=None, reps=60):
    rows = []
    for n in widths:
        runs = np.array([measure(n, n, decay_out, decay_in, positions, beta, steps, seed, reps) for seed in range(seeds)])
        rows.append((n, runs.mean(axis=0), runs.std(axis=0), theory(n, n, decay_out, decay_in, positions, beta, steps),
                     theory(n, n, decay_out, decay_in, positions, beta, steps, population_basis=True)))
    return rows


def print_sweep(title, widths, decay_out, decay_in, positions, beta=0.99, seeds=4, steps=None):
    print(f"\n{title}: a_out = {decay_out}, a_in = {decay_in}, P = {positions}, beta = {beta}")
    print("   n | left: sim +- sd   theory  pop-basis | right: sim +- sd   theory  pop-basis | mean-of-ratios L / R")
    rows = sweep(widths, decay_out, decay_in, positions, beta, seeds, steps)
    for n, m, sd, th, pop in rows:
        print(f"{n:4d} | {m[0]:7.1f} +- {sd[0]:4.1f} {th[0]:8.1f} {pop[0]:8.1f} | {m[1]:7.1f} +- {sd[1]:4.1f} "
              f"{th[1]:8.1f} {pop[1]:8.1f} | {m[2]:6.1f} / {m[3]:5.1f}", flush=True)
    return rows


def slope(widths, values):
    return float(np.polyfit(np.log(widths), np.log(values), 1)[0])


def exponent_table(widths=(64, 128, 256, 512), seeds=4, steps=None):
    print("\nLocal exponent of PR over width (a_in = 1.3 fixed, P = 8, beta = 0.99, left side, a = a_out)")
    print("   a | clip(2 (1 - a), 0, 1) | simulated slope | theory slope | population-basis slope")
    for a in (0.3, 0.625, 0.8, 0.9, 1.3):
        rows = sweep(widths, a, 1.3, 8, seeds=seeds, steps=steps, reps=40)
        sim = slope(widths, [r[1][0] for r in rows])
        th = slope(widths, [r[3][0] for r in rows])
        pop = slope(widths, [r[4][0] for r in rows])
        print(f"{a:5.3f} | {float(gs.spread_exponent(a)):21.2f} | {sim:15.2f} | {th:12.2f} | {pop:.2f}", flush=True)


def local_slope(decay, other_decay, positions, widths, beta=0.99, steps=500):
    """Theory's log-log slope of PR over ``widths`` for covariance decay ``decay`` (the other side's ``other_decay``)."""
    values = [gs.participation(gs.power_law(n, decay), gs.power_law(n, other_decay), positions, beta, steps)
              for n in widths]
    return slope(widths, values)


def implied_decay(measured, other_decay, positions, widths=(128, 256, 512), beta=0.99,
                  grid=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)):
    """The decay a whose theory slope over ``widths`` is the measured one: the slope is computed on ``grid`` and
    interpolated (it falls with a)."""
    slopes = [local_slope(a, other_decay, positions, widths, beta) for a in grid]
    return float(np.interp(measured, slopes[::-1], grid[::-1]))


def implied_table(positions=2048):
    print("\nSpectral decay implied by the spread measured on the trained transformer (findings 2026-10-01: PR slopes "
          "0.75 / 0.20 over widths 128-512), P = %d positions per step, beta = 0.99" % positions)
    print("  Inferred, not predicted: the spectra are structural inputs, and the transformer is not a Gaussian model.")
    print("  side     measured slope   a from the asymptote 2 (1 - a)   a from the finite-width theory   asymptotic spread there")
    a_out = implied_decay(0.75, 1.3, positions)
    a_in = implied_decay(0.20, a_out, positions)
    for side, measured, a in (("output (backward signals)", 0.75, a_out), ("input (layer inputs)", 0.20, a_in)):
        print(f"  {side:26s} {measured:5.2f}    {1 - measured / 2:30.3f} {a:32.3f} {float(gs.spread_exponent(round(a, 3))):26.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="size", choices=("size", "exponent", "starved", "implied"))
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=None, help="statistics steps (default: 8 memories)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.table == "size":
        print_sweep("many samples (P = 8 per step)", (32, 64, 128, 256), 0.6, 1.2, 8, seeds=args.seeds)
        print_sweep("heavy tails", (32, 64, 128, 256), 0.3, 0.3, 4, seeds=args.seeds)
        print_sweep("fast decay", (32, 64, 128, 256), 1.2, 1.5, 2, seeds=args.seeds)
        print_sweep("short memory", (64, 128, 256, 512), 0.8, 1.3, 8, beta=0.9, seeds=args.seeds)
    elif args.table == "exponent":
        exponent_table(seeds=args.seeds, steps=args.steps)
    elif args.table == "starved":
        print_sweep("starved: one position, short memory", (64, 128, 256, 512, 1024), 0.8, 1.3, 1, beta=0.9,
                    seeds=args.seeds, steps=args.steps)
    else:
        implied_table()


if __name__ == "__main__":
    main()
