"""Calibration of the release protocol's paired verdicts (experiments/verdicts.py), Monte Carlo through the shipped
functions: size at the null boundary, power against a worse arm, the power rule, the removed range rule's flip, and the
whole chain (synthetic P curves -> Δ from the curvature's lower bound and n through `analyze` -> the paired verdict).
Validation only; nothing here feeds the protocol.

    python -m experiments.paired_power     # a few minutes
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from experiments import verdicts
from experiments.release import analyze, sweep
from experiments.verdicts import LEVEL, equivalence_power, equivalent, non_inferior, seed_count

DRAWS = 4000
CHAIN_DRAWS = 100    # per r for the verdict rows (about 1 min each at the largest n): a rate near 0.3 is ±0.09 (95% binomial)
TOLERANCE_DRAWS = 3000    # per r for Δ's rows, from `arch_tolerance` alone
TOLERANCE_RATIOS = (0.1, 0.25, 0.5, 1.0)
CHAIN_RATIOS = (0.1, 0.25, 0.5)
KAPPA = 1.0    # the chain's curvature (nats per octave²)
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


def proxy_rows(rng, r, offset):
    """Synthetic P rows of the Engine and SP arms at r = σ/(κh²): L(x) = κ(x − x*)²/2 plus a per-seed shift (common to
    its lrs) and independent per-run noise, each of sd σ/√2 so a run's across-seed sd is σ; x* is ``offset`` from the
    arm's registered grid centre; seed 1 on the 9-point grid, seeds 2 and 3 at its best ± 1."""
    sigma = r * KAPPA * verdicts.STEP**2
    rows = []
    for arm in ("engine", "sp"):
        centre = sweep.PROTOCOL["centres"]["llama"][arm]
        optimum = centre + offset
        shift = rng.normal(0, sigma / math.sqrt(2), 4)
        draw = lambda seed, x: KAPPA * (x - optimum) ** 2 / 2 + shift[seed] + rng.normal(0, sigma / math.sqrt(2))

        def row(seed, x):
            return {"name": f"{arm}-{x}-s{seed}", "stage": "P", "arch": "llama", "arm": arm, "seed": seed,
                    "log2_lr": x, "val_loss": draw(seed, x)}

        rows += [row(1, x) for x in sweep.half_grid(centre, 9)]
        best = analyze.best_lr(rows[-9:])
        rows += [row(seed, best + step) for seed in (2, 3) for step in (-verdicts.STEP, 0, verdicts.STEP)]
    return rows


def tolerance_table(rng, r):
    """`arch_tolerance` alone over synthetic P curves: how often Δ is undetermined, its lower bound against the true Δ, and
    the coverage P(Δ_lcb <= Δ) by construction (expected >= 0.95)."""
    delta = KAPPA * verdicts.STEP**2 / 8
    undetermined, ratios = 0, []
    for _ in range(TOLERANCE_DRAWS):
        rows = proxy_rows(rng, r, rng.uniform(-verdicts.STEP / 2, verdicts.STEP / 2))
        try:
            ratios.append(analyze.arch_tolerance(rows, "llama") / delta)
        except ValueError:
            undetermined += 1
    below = sum(x <= 1 for x in ratios)
    half = 1.96 * math.sqrt(0.05 * 0.95 / TOLERANCE_DRAWS)
    print(f"  r={r}: P(undetermined) {undetermined / TOLERANCE_DRAWS:.3f}, median Δ_lcb/Δ {np.median(ratios) if ratios else math.nan:.3f}, "
          f"P(Δ_lcb <= Δ | determined) {below / max(len(ratios), 1):.3f}, coverage unconditional "
          f"{(below + undetermined) / TOLERANCE_DRAWS:.3f} (expected >= 0.95; {TOLERANCE_DRAWS} draws, ±{half:.3f} at 0.95)")


def chain_table(rng, r):
    """The shipped path end to end: rows -> `arch_tolerance` / `arch_seed_count` -> `non_inferior` of targets whose true
    gap is the true Δ (the null boundary) and 2Δ (a mutant); Engine − tuned SP per-seed differences have sd √2σ. An
    undetermined Δ or n is no rejection (gates 2.3 / 2.4 would FAIL on it)."""
    delta, sigma = KAPPA * verdicts.STEP**2 / 8, r * KAPPA * verdicts.STEP**2
    undetermined, ratios, counts, lcb_below, rejects, mutant_fails = 0, [], [], 0, 0, 0
    for _ in range(CHAIN_DRAWS):
        rows = proxy_rows(rng, r, rng.uniform(-verdicts.STEP / 2, verdicts.STEP / 2))
        try:
            bound, count = analyze.arch_tolerance(rows, "llama"), analyze.arch_seed_count(rows, "llama")
        except ValueError:
            undetermined += 1
            continue
        ratios.append(bound / delta)
        counts.append(count)
        lcb_below += bound <= delta
        reference = {seed: 0.0 for seed in range(1, count + 1)}
        gap = lambda factor: {seed: factor * delta + math.sqrt(2) * sigma * rng.standard_normal() for seed in reference}
        rejects += non_inferior(gap(1), reference, bound)
        mutant_fails += not non_inferior(gap(2), reference, bound)
    done = len(counts)
    q1, median, q3 = np.percentile(counts, [25, 50, 75]) if done else (math.nan,) * 3
    print(f"  r={r}: P(undetermined) {undetermined / CHAIN_DRAWS:.3f}, median Δ_lcb/Δ {np.median(ratios) if done else math.nan:.3f}, "
          f"n median {median:.0f} (quartiles {q1:.0f}, {q3:.0f}), P(Δ_lcb <= Δ | determined) {lcb_below / max(done, 1):.3f}")
    print(f"    NI rejects at the true boundary (gap = Δ): {rejects / CHAIN_DRAWS:.4f} unconditional   (expected <= 0.10)")
    print(f"    fails on the 2Δ mutant: {(mutant_fails + undetermined) / CHAIN_DRAWS:.4f} unconditional "
          f"({mutant_fails / max(done, 1):.4f} given determined)")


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
    print("Δ from `arch_tolerance` over synthetic P curves (κ from seeds 2..3; seed 1 chose the anchor)")
    for r in TOLERANCE_RATIOS:
        tolerance_table(rng, r)
    print(f"Whole chain through analyze (Δ from κ_lcb, n from the power rule, then the paired verdict; {CHAIN_DRAWS} draws per r)")
    for r in CHAIN_RATIOS:
        chain_table(rng, r)
    print("Range rule flip (reference 1,2,3; engine +3 each; then seeds 4,5: reference 0 / 5, engine 3 / 8)")
    flip_example()


if __name__ == "__main__":
    main()
