"""Exact group-sequential boundaries (`experiments.sequential`): the t's recursion against the cosine's law and a Monte
Carlo of the nested t, the sign walk against enumeration."""
from fractions import Fraction
import itertools
import math

import numpy as np
import pytest
from scipy import special, stats

from experiments import sequential, verdicts
from experiments.demos import plan

REGISTERED = sequential.Looks((8, 16, 24, 40), tuple(Fraction(k, 20) for k in (1, 4, 10, 20)))


@pytest.mark.parametrize("n, m", [(8, 8), (16, 8), (24, 16)])
def test_exceed_carries_the_cosines_law_to_the_next_look(n, m):
    """Averaged over s's law on n seeds, P(s' > e | s) is s' 's law on n + m (`cosine_sf`), to 1e-8."""
    s = np.linspace(-1, 1, 20001)[1:-1]
    density = np.exp((n - 3) / 2 * np.log1p(-s * s) - (n - 2) * math.log(2) - special.betaln((n - 1) / 2, (n - 1) / 2))
    for e in (-0.4, 0.1, 0.5, 0.8):
        assert np.sum(sequential.exceed(e, s, n, m) * density) * (s[1] - s[0]) == pytest.approx(
            sequential.cosine_sf(e, n + m), abs=1e-8)


def test_cosine_cuts_the_t_where_the_t_does():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1000, 12))
    t = x.mean(axis=1) / x.std(axis=1, ddof=1) * math.sqrt(12)
    s = x.sum(axis=1) / np.sqrt(12 * (x * x).sum(axis=1))
    assert np.array_equal(t > 2.5, s > sequential.cosine(2.5, 12))


def test_t_levels_spend_the_level_between_bonferroni_and_the_cumulative_share():
    """Look 1 spends its share exactly; each later look's nominal level is at least its Bonferroni increment and at
    most its cumulative share; one look is the level itself."""
    level = 0.0015
    found = sequential.t_levels(level, REGISTERED)
    assert found[0] == level * REGISTERED.spent[0]
    for k in range(1, 4):
        assert level * (REGISTERED.spent[k] - REGISTERED.spent[k - 1]) < found[k] < level * REGISTERED.spent[k]
    assert sequential.Looks((40,), (Fraction(1),)).t_level(level, 40) == level


def test_nested_t_crosses_its_boundaries_at_the_spent_level():
    """Nested standard Gaussian seeds (the t is pivotal at mean 0): the t on each look's seeds crosses its `t_levels` boundary by
    look k at level × spent[k] within 4 Monte Carlo standard errors (2 × 10⁶ draws)."""
    level, draws = 0.05, 2_000_000
    crossed = sum((np.cumsum(cross, axis=1) > 0).sum(axis=0)
                  for cross in _nested_t(sequential.t_levels(level, REGISTERED), draws, np.random.default_rng(17)))
    rate = crossed / draws
    target = level * np.array([float(share) for share in REGISTERED.spent])
    assert np.all(np.abs(rate - target) < 4 * np.sqrt(target * (1 - target) / draws))


def _nested_t(levels, draws, rng, chunk=1_000_000):
    """Per chunk of ``draws`` nested Gaussian seeds at REGISTERED's looks, whether each look's t crosses its boundary at
    ``levels`` (draws × looks), from the sufficient statistics: block sums and within-block sums of squares."""
    seeds = np.array(REGISTERED.seeds)
    block = np.diff(seeds, prepend=0)
    cuts = np.array([stats.t.isf(a, n - 1) for a, n in zip(levels, seeds)])
    for _ in range(draws // chunk):
        sums = rng.standard_normal((chunk, len(seeds))) * np.sqrt(block)
        total = np.cumsum(sums, axis=1)
        spread = (np.cumsum(rng.chisquare(block - 1, (chunk, len(seeds))), axis=1)
                  + np.cumsum(sums**2 / block, axis=1) - total**2 / seeds)
        yield total / np.sqrt(seeds * spread / (seeds - 1)) > cuts


def test_nested_t_crosses_its_boundaries_at_a_shipped_tiny_level():
    """At level 5 × 10⁻⁴ (a gap test's), 2 × 10⁷ draws, with the exact marginals as control variates: P(some look ≤ k
    crosses) = Σ_{j ≤ k} P(t_j crosses) − E[crossing looks − 1 if any], estimated through the overlap alone; it is
    level × spent[k] within 4 standard errors."""
    level, draws = 5e-4, 20_000_000
    levels = sequential.t_levels(level, REGISTERED)
    seeds = np.array(REGISTERED.seeds)
    marginal = np.cumsum([stats.t.sf(stats.t.isf(a, n - 1), n - 1) for a, n in zip(levels, seeds)])
    excess, squares = np.zeros(len(seeds)), np.zeros(len(seeds))
    for crossed in _nested_t(levels, draws, np.random.default_rng(29)):
        extra = np.cumsum(crossed, axis=1) - (np.cumsum(crossed, axis=1) > 0)
        excess += extra.sum(axis=0)
        squares += (extra**2).sum(axis=0)
    mean = excess / draws
    error = np.sqrt((squares / draws - mean**2) / draws)
    target = level * np.array([float(share) for share in REGISTERED.spent])
    assert np.all(np.abs(marginal - mean - target) < 4 * error + 1e-12)
    assert np.all(error[1:] < 0.01 * target[1:])    # the control variates make the check sharp


@pytest.mark.parametrize("level", [0.05, 0.0015])
def test_finer_bins_cross_less_so_half_the_bins_bound_the_error_from_above(level):
    """At the boundaries `t_levels` chose, the recursion's cumulative crossing on BINS bins is below BINS // 2's at
    every look after the first (the charge `t_levels` adds is their distance), and within 2 × 10⁻³ of it relatively."""
    seeds = REGISTERED.seeds
    tops = [sequential.cosine(stats.t.isf(a, n - 1), n) for a, n in zip(sequential.t_levels(level, REGISTERED), seeds)]
    found = {}
    for bins in (sequential.BINS, sequential.BINS // 2):
        state, crossed = sequential._start(tops[0], seeds[0], bins), []
        for k in range(1, len(seeds)):
            crossed.append(sequential._crossing(state, seeds[k - 1], seeds[k] - seeds[k - 1], tops[k]))
            state = sequential._step(state, seeds[k - 1], seeds[k] - seeds[k - 1], tops[k], bins)
        found[bins] = np.cumsum(crossed)
    fine, coarse = found[sequential.BINS], found[sequential.BINS // 2]
    assert np.all(fine < coarse) and np.all(coarse - fine < 2e-3 * fine)


def test_exceed_refuses_a_one_seed_look():
    with pytest.raises(ValueError, match="at least 2 seeds"):
        sequential.exceed(0.5, 0.2, 8, 1)


def _enumerated(looks, counts):
    """P(the latent count of some look reaches its count by look k), per k, over every sign sequence at p = ½."""
    total = looks.seeds[-1]
    crossed = [Fraction(0)] * len(counts)
    for signs in itertools.product((0, 1), repeat=total):
        partial = np.cumsum(signs)
        first = next((k for k, n in enumerate(looks.seeds) if partial[n - 1] >= counts[k]), None)
        if first is not None:
            for k in range(first, len(counts)):
                crossed[k] += Fraction(1, 2**total)
    return crossed


@pytest.mark.parametrize("level", [Fraction(1, 20), Fraction(1, 100)])
def test_sign_counts_are_the_least_counts_the_enumerated_walk_allows(level):
    """Over all 2¹⁴ sign sequences of looks 4 / 8 / 14: each look's count keeps the crossing by it within level ×
    spent exactly, and one less at that look (the earlier counts kept) exceeds it; one look is `verdicts.sign_count`."""
    looks = sequential.Looks((4, 8, 14), (Fraction(1, 5), Fraction(1, 2), Fraction(1)))
    counts = sequential.sign_counts(level, looks)
    crossed = _enumerated(looks, counts)
    for k, share in enumerate(looks.spent):
        assert crossed[k] <= level * share
        if counts[k] > 0:
            lower = (*counts[:k], counts[k] - 1, *counts[k + 1:])
            assert _enumerated(looks, lower)[k] > level * share
    for n in (8, 16, 40):
        assert sequential.Looks((n,), (Fraction(1),)).count(level, n) == verdicts.sign_count(n, level)


def test_a_zero_level_never_cuts_at_any_look():
    levels = sequential.t_levels(0.0, plan.SCHEDULE)
    assert levels == (0.0,) * len(plan.LOOKS)
    assert list(verdicts._kappa(plan.LOOKS[-1], list(levels))) == [0.0] * len(levels)
