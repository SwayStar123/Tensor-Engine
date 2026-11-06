"""Calibration of the release protocol's paired verdicts (experiments/release/paired.py), Monte Carlo through the shipped
functions: size at the null boundary, power against a worse arm, the power rule, and the removed range rule's flip.
Validation only; nothing here feeds the protocol.

    python -m experiments.paired_power     # ~1 min
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from experiments.release.paired import LEVEL, equivalence_power, equivalent, non_inferior, seed_count

DRAWS = 4000
FIXED_COUNTS = (2, 3, 5, 10, 20)
RATIOS = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0)


def ratio_delta(r):
    """Δ/σ_d for r = σ/(κh²): σ_d = √2 σ, Δ = κh²/8."""
    return 1 / (8 * math.sqrt(2) * r)


def draws(rng, law, seeds, count):
    """Unit-sd per-seed difference noise, (count, seeds); 't3' is Student-t with 3 df scaled to sd 1."""
    if law == "normal":
        return rng.standard_normal((count, seeds))
    return rng.standard_t(3, (count, seeds)) / math.sqrt(3)


def rate(test, noise, mean, delta):
    """Fraction of draws on which ``test`` passes when the true mean difference is ``mean``."""
    reference = {seed: 0.0 for seed in range(noise.shape[1])}
    return sum(test({seed: float(x) for seed, x in enumerate(row + mean)}, reference, delta) for row in noise) / len(noise)


def binomial_interval(p, trials, level=0.999):
    return tuple(float(x) / trials for x in stats.binom.interval(level, trials, p))


def size_table(rng, delta, counts):
    for law in ("normal", "t3"):
        print(f"  {law}")
        print("    n    non_inferior(+D)  equivalent(+D)  equivalent(-D)")
        for n in counts:
            noise = draws(rng, law, n, DRAWS)
            row = (rate(non_inferior, noise, delta, delta), rate(equivalent, noise, delta, delta),
                   rate(equivalent, noise, -delta, delta))
            print(f"    {n:<4} {row[0]:<17.4f} {row[1]:<15.4f} {row[2]:.4f}")


def mutant_table(rng, ratios):
    print("  r     n    Delta/sd  mutant  non_inferior fails  equivalent fails  theory(non_inferior fails)")
    for r in ratios:
        delta = ratio_delta(r)
        n = seed_count(delta, 1.0)
        noise = draws(rng, "normal", n, DRAWS)
        for factor in (1.5, 2.0):
            ni = 1 - rate(non_inferior, noise, factor * delta, delta)
            eq = 1 - rate(equivalent, noise, factor * delta, delta)
            theory = 1 - stats.nct.cdf(-stats.t.isf(LEVEL, n - 1), n - 1, (factor - 1) * delta * math.sqrt(n))
            print(f"  {r:<5} {n:<4} {delta:<9.3f} {factor}D    {ni:<19.4f} {eq:<17.4f} {theory:.4f}")


def power_table(rng, points):
    print("  n    Delta/sd  equivalence_power  Monte Carlo")
    for n, delta in points:
        noise = draws(rng, "normal", n, DRAWS)
        print(f"  {n:<4} {delta:<9} {equivalence_power(delta, 1.0, n):<18.4f} {rate(equivalent, noise, 0.0, delta):.4f}")


def count_table():
    print("  r = sigma/(kappa h^2)   Delta/sigma_d   seeds n")
    for r in RATIOS:
        print(f"  {r:<22} {ratio_delta(r):<15.3f} {seed_count(ratio_delta(r), 1.0)}")


def removed_range_rule(losses, reference):
    """The removed rule, for contrast only: |mean gap| <= the larger arm's seed range."""
    gap = abs(sum(losses.values()) / len(losses) - sum(reference.values()) / len(reference))
    return gap <= max(max(v.values()) - min(v.values()) for v in (losses, reference))


def flip_example():
    reference = {1: 1.0, 2: 2.0, 3: 3.0}
    engine = {seed: loss + 3 for seed, loss in reference.items()}
    print("  seeds  removed range rule  non_inferior(D=1, 2.99)  equivalent(D=1, 2.99)")
    for label in ("1..3", "1..5"):
        if label == "1..5":
            reference = {**reference, 4: 0.0, 5: 5.0}
            engine = {**engine, 4: 3.0, 5: 8.0}
        verdicts = [f(engine, reference, delta) for f in (non_inferior, equivalent) for delta in (1.0, 2.99)]
        print(f"  {label:<6} {'matches' if removed_range_rule(engine, reference) else 'fails':<19} "
              f"{verdicts[0]}/{verdicts[1]}                   {verdicts[2]}/{verdicts[3]}")


def main():
    rng = np.random.default_rng(0)
    delta = ratio_delta(0.1)
    counts = FIXED_COUNTS + tuple(seed_count(ratio_delta(r), 1.0) for r in (0.1, 0.25))
    print(f"Size at the null boundary (true mean difference = D, D/sd = {delta:.3f}; expected <= 0.05; {DRAWS} draws)")
    size_table(rng, delta, counts)
    print("Fire rate on a worse mutant at the power-rule count (normal)")
    mutant_table(rng, (0.1, 0.25))
    print("equivalence_power vs Monte Carlo (true difference 0)")
    power_table(rng, ((3, 2.0), (5, 1.0), (10, 0.8), (20, 0.6)))
    print("Seed-count table")
    count_table()
    print("Range rule flip (reference 1,2,3; engine +3 each; then seeds 4,5: reference 0 / 5, engine 3 / 8)")
    flip_example()


if __name__ == "__main__":
    main()
