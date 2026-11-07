"""Calibration of the release protocol's paired verdicts (experiments/verdicts.py), Monte Carlo through the shipped
functions: size at the null boundary, power against a worse arm, the power rule, the removed range rule's flip, and the
whole chain (synthetic P curves -> the sequential κ looks, Δ from the walk's largest bound and n through `analyze`
-> the paired verdict), under plain, per-seed tilted and heteroscedastic noise.
Synthetic runs: L(x) = κ(x − x*)²/2 plus a per-seed shift (sd σ) and independent run noise (sd σ), r = σ/(κh²) (PROTOCOL
"Noise floor and power"): a run's across-seed sd is √2σ, a paired difference's 2σ.
Validation only; nothing here feeds the protocol.

    python -m experiments.paired_power     # a few minutes
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from experiments import verdicts
from experiments.release import analyze, sweep
from experiments.verdicts import LEVEL, equivalence_power, equivalent, non_inferior, seed_count

DRAWS = 4000
CHAIN_DRAWS = 60    # per r for the verdict rows (the largest n take ~1 s a draw): a rate of 0.1 is ±0.08 (95% binomial)
TOLERANCE_DRAWS = 2000    # per r for the look rows, from the sequential design alone
TOLERANCE_RATIOS = (0.1, 0.25, 0.5, 1.0)
CHAIN_VARIANT_RATIOS = (0.25, 0.5)    # the tilted and heteroscedastic chains
KAPPA = 1.0    # the chain's curvature (nats per octave²)
FIXED_COUNTS = (2, 3, 5, 10, 20)
RATIOS = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
VARIANTS = ("plain", "tilt", "hetero")    # tilt: per-seed slope of sd σ/h (σ across one grid step); hetero: the anchor's middle lr 2× noisier


def ratio_delta(r):
    """Δ/σ_d for r = σ/(κh²): σ_d = 2σ, Δ = κh²/8."""
    return 1 / (16 * r)


def draws(rng, law, seeds, count):
    """Unit-sd per-seed difference noise, (count, seeds); 't3' is Student-t with 3 df scaled to sd 1."""
    if law == "normal":
        return rng.standard_normal((count, seeds))
    return rng.standard_t(3, (count, seeds)) / math.sqrt(3)


def rate(test, noise, mean, delta):
    """Fraction of draws on which ``test`` passes when the true mean difference is ``mean``."""
    reference = {seed: 0.0 for seed in range(noise.shape[1])}
    return sum(test({seed: float(x) for seed, x in enumerate(row + mean)}, reference, delta) for row in noise) / len(noise)


def non_inferior_passes(rng, count, gap, spread, bound):
    """One draw of `non_inferior` on ``count`` paired differences N(gap, spread²) against Δ = ``bound``, from the sample mean
    and variance's laws (normal, spread² χ²/df): the same law without materialising ``count`` seeds, which a barely
    positive κ bound makes astronomical. `test_release_paired` checks it against `non_inferior`."""
    mean = rng.normal(gap, spread / math.sqrt(count))
    variance = spread**2 * rng.chisquare(count - 1) / (count - 1)
    return mean + stats.t.isf(LEVEL, count - 1) * math.sqrt(variance / count) < bound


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


def run_loss(rng, variant, sigma, shift, tilt, x, middle):
    """One synthetic run's val loss at ``x`` from the optimum (κ = KAPPA): the curve, the seed's shift and tilt, run noise
    (``middle``: the anchor's middle lr, 2σ under 'hetero')."""
    noise = 2 * sigma if variant == "hetero" and middle else sigma
    return KAPPA * x**2 / 2 + shift + tilt * x + rng.normal(0, noise)


def seed_terms(rng, variant, sigma, count):
    """Per-seed shift (sd σ) and tilt (sd σ/h under 'tilt', else 0), ``count`` seeds."""
    return rng.normal(0, sigma, count), rng.normal(0, sigma / verdicts.STEP if variant == "tilt" else 0.0, count)


def anchor_tables(rng, variant, sigma, seeds, count):
    """``count`` synthetic anchor tables, seeds × the anchor's three lrs (best ± 1), at κ = KAPPA."""
    shift, tilt = (term.reshape(count, seeds) for term in seed_terms(rng, variant, sigma, count * seeds))
    xs = (-verdicts.STEP, 0.0, verdicts.STEP)
    return np.array([[[run_loss(rng, variant, sigma, shift[c, s], tilt[c, s], x, x == 0.0) for x in xs] for s in range(seeds)]
                     for c in range(count)])


def proxy_rows(rng, r, offset, variant="plain"):
    """Synthetic P rows of the Engine and SP arms at r = σ/(κh²): x* is ``offset`` from the arm's registered grid centre;
    seed 1 on the 9-point grid, then the anchor's three lrs (best ± 1) for the seeds 2..3 of both arms and, for the
    Engine arm, every seed of the looks (the analysis reads only up to the last look walked)."""
    sigma = r * KAPPA * verdicts.STEP**2
    top = 1 + verdicts.LOOKS[-1]
    rows = []
    for arm, last in (("engine", top), ("sp", 3)):
        centre = sweep.PROTOCOL["centres"]["llama"][arm]
        optimum = centre + offset
        shift, tilt = seed_terms(rng, variant, sigma, top + 1)

        def row(seed, x, middle=False):
            return {"name": f"{arm}-{x}-s{seed}", "stage": "P", "arch": "llama", "arm": arm, "seed": seed, "log2_lr": x,
                    "val_loss": run_loss(rng, variant, sigma, shift[seed], tilt[seed], x - optimum, middle)}

        rows += [row(1, x) for x in sweep.half_grid(centre, 9)]
        best = analyze.best_lr(rows[-9:])
        rows += [row(seed, best + step, step == 0) for seed in range(2, last + 1) for step in (-verdicts.STEP, 0, verdicts.STEP)]
    return rows


def sequential_draws(rng, r, count, variant="plain"):
    """Per draw over synthetic P curves: (the last look walked by `analyze.kappa_walk` (1-based), Δ_lcb/Δ or None when
    undetermined, the rows)."""
    delta = KAPPA * verdicts.STEP**2 / 8
    for _ in range(count):
        rows = proxy_rows(rng, r, rng.uniform(-verdicts.STEP / 2, verdicts.STEP / 2), variant)
        walked = analyze.kappa_walk(rows, "llama")
        yield walked.last, None if walked.bound is None else verdicts.tolerance(walked.bound) / delta, rows


def look_distribution(lasts, ratios):
    """'look: share' of the last look walked (1-based) over the registered looks, undetermined draws apart."""
    shares = {look: sum(last == look and ratio is not None for last, ratio in zip(lasts, ratios)) / len(lasts)
              for look in range(1, len(verdicts.LOOKS) + 1)}
    shares["undetermined"] = sum(ratio is None for ratio in ratios) / len(lasts)
    return ", ".join(f"{look if look == 'undetermined' else f'look {look} ({verdicts.LOOKS[look - 1]} seeds)'} {share:.3f}"
                     for look, share in shares.items() if share)


def extra_runs(lasts):
    """Extra P Engine runs per architecture beyond P's seeds 2..3: the walk's looks to the last one, at the anchor's 3 lrs
    (undetermined walks ran every look)."""
    return [3 * (verdicts.LOOKS[last - 1] - (len(sweep.PROTOCOL["seeds"]) - 1)) for last in lasts]


def tolerance_table(rng, r, variant):
    """The sequential κ design alone over synthetic P curves: how often Δ is undetermined after all looks, where it
    stops, its lower bound against the true Δ, the coverage P(Δ_lcb <= Δ or undetermined) (expected >= 0.95) and the
    extra P runs."""
    lasts, ratios = [], []
    for last, ratio, _ in sequential_draws(rng, r, TOLERANCE_DRAWS, variant):
        lasts.append(last)
        ratios.append(ratio)
    found = [x for x in ratios if x is not None]
    covered = sum(x is None or x <= 1 for x in ratios)
    extra = extra_runs(lasts)
    half = 1.96 * math.sqrt(0.05 * 0.95 / TOLERANCE_DRAWS)
    print(f"  {variant} r={r}: P(undetermined) {(len(ratios) - len(found)) / TOLERANCE_DRAWS:.3f}; stops: {look_distribution(lasts, ratios)}; "
          f"median Δ_lcb/Δ {np.median(found) if found else math.nan:.3f}; coverage P(Δ_lcb <= Δ or undetermined) "
          f"{covered / TOLERANCE_DRAWS:.3f} (expected >= 0.95; {TOLERANCE_DRAWS} draws, ±{half:.3f} at 0.95)")
    print(f"    extra P Engine runs per architecture: median {np.median(extra):.0f}, mean {np.mean(extra):.1f}, max {max(extra)}")


def chain_table(rng, r, variant):
    """The shipped path end to end: rows -> `arch_tolerance` / `arch_seed_count` -> `non_inferior` of targets whose true
    gap is the true Δ (the null boundary) and 2Δ (a mutant); Engine − tuned SP per-seed differences have sd 2σ. An
    undetermined Δ or n is no rejection (gates 2.3 / 2.4 would FAIL on it)."""
    delta, sigma = KAPPA * verdicts.STEP**2 / 8, r * KAPPA * verdicts.STEP**2
    counts, rejects, mutant_fails = [], 0, 0
    for _, ratio, rows in sequential_draws(rng, r, CHAIN_DRAWS, variant):
        if ratio is None:
            continue
        bound, count = analyze.arch_tolerance(rows, "llama"), analyze.arch_seed_count(rows, "llama")
        counts.append(count)
        rejects += non_inferior_passes(rng, count, delta, 2 * sigma, bound)
        mutant_fails += not non_inferior_passes(rng, count, 2 * delta, 2 * sigma, bound)
    done = len(counts)
    q1, median, q3 = np.percentile(counts, [25, 50, 75]) if done else (math.nan,) * 3
    half = 1.96 * math.sqrt(0.1 * 0.9 / CHAIN_DRAWS)
    print(f"  {variant} r={r}: P(undetermined) {(CHAIN_DRAWS - done) / CHAIN_DRAWS:.3f}; realised n median {median:.0f} (quartiles {q1:.0f}, {q3:.0f})")
    print(f"    NI rejects at the true boundary (gap = Δ): {rejects / CHAIN_DRAWS:.4f} unconditional "
          f"(expected <= 0.10; {CHAIN_DRAWS} draws, ±{half:.3f} at 0.95)")
    print(f"    fails on the 2Δ mutant: {(mutant_fails + CHAIN_DRAWS - done) / CHAIN_DRAWS:.4f} unconditional "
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
    print(f"Sequential κ looks over synthetic P curves (looks at {verdicts.LOOKS} seeds besides seed 1, each at level {verdicts.LOOK_LEVEL:.4f}; stop at a bound within {verdicts.PRECISION:.3f} of its estimate)")
    for variant in VARIANTS:
        for r in TOLERANCE_RATIOS:
            tolerance_table(rng, r, variant)
    print(f"Whole chain through analyze (Δ from κ_lcb, n from the power rule, then the paired verdict; {CHAIN_DRAWS} draws per r)")
    for variant in VARIANTS:
        for r in TOLERANCE_RATIOS if variant == "plain" else CHAIN_VARIANT_RATIOS:
            chain_table(rng, r, variant)
    print("Range rule flip (reference 1,2,3; engine +3 each; then seeds 4,5: reference 0 / 5, engine 3 / 8)")
    flip_example()


if __name__ == "__main__":
    main()
