"""Hypotheses the P40 / P41 statements need: each counterexample runs through the shipped transform or probe and
breaks the identity or bound once the hypothesis is dropped; the statement must name it."""
import itertools
import math

import torch

from tensor_engine.assumptions import (ATTAINED_STEP_MAGNITUDE, CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE,
                                       TESTED_USE_NONCANCELLATION, declared_positions)
from tensor_engine.calculus import ADAM, LION
from tensor_engine.claims.step_share import DAMPED_ENTRY_SHARE
from tensor_engine.exponents import Mono
from tensor_engine.probes import effective_positions
from tensor_engine.probes import tested_use_noncancellation as action_ratio

BETAS = (0.9, 0.999)


def _sign(g: torch.Tensor) -> torch.Tensor:
    """The shipped sign step (Lion's first step), sign(0) = 0."""
    return LION.transform.execute(g.double().reshape(1, -1), {}, 1, BETAS, 0.0).reshape(g.shape)


def _sum_moments(law):
    """(E y^2, per-coordinate mu_j) of y = sum_j x_j sign G_j over an exact finite law [(prob, x, G)]."""
    second = sum(p * float((x * _sign(g)).sum()) ** 2 for p, x, g in law)
    mu = [sum(p * float(x[j] * _sign(g)[j]) for p, x, g in law) for j in range(len(law[0][1]))]
    return second, mu


def _rademacher(n, scale=1.0, gradient=lambda x: x):
    return [(2.0 ** -n, x, gradient(x)) for x in (scale * torch.tensor(s, dtype=torch.double)
                                                  for s in itertools.product((-1.0, 1.0), repeat=n))]


def _identity(n, mu):
    """`sign_response_sum`'s right side."""
    return n + n * (n - 1) * mu ** 2


def test_sign_response_sum_needs_its_hypotheses():
    assert _sum_moments(_rademacher(2)) == (4.0, [1.0, 1.0]) == (_identity(2, 1.0), [1.0, 1.0])  # all hypotheses
    assert _sum_moments(_rademacher(1, gradient=torch.zeros_like)) == (0.0, [0.0]) and _identity(1, 0.0) == 1  # tie
    assert _sum_moments(_rademacher(1, scale=2.0)) == (4.0, [2.0]) and _identity(1, 2.0) == 1     # E x^2 = 4
    flipped = _rademacher(2, gradient=lambda x: x * torch.tensor([1.0, -1.0], dtype=x.dtype))
    assert _sum_moments(flipped) == (0.0, [1.0, -1.0]) and _identity(2, 1.0) == _identity(2, -1.0) == 4  # mu_j differ
    text = CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE.statement
    assert all(s in text for s in ("E x_j^2 = 1", "a common mu", "G_j != 0 almost surely", "sign(0) = 0"))


def test_kernel_bounds_bind_both_directions():
    """R: 1/2 uniform on (-1, 0), 1/2 uniform on (0, L); x = 1, so mu(c) = h(c) = E sign(c + R). h(t) = t (t <= 1)
    meets q_1 = 1/2, q_2 = 1, v = 1, and -h(-t) = t / L meets the upper bound, yet mu(-t) / t = -1/L -> 0."""
    t, cells = 0.5, 2000
    for big in (10.0, 100.0):
        midpoints = torch.arange(cells, dtype=torch.double) + 0.5
        r = torch.cat((-1 + midpoints / cells, big * midpoints / cells))     # t, -t on cell edges: exact
        h = lambda s: float(_sign(s + r).mean())
        assert math.isclose(h(t), t) and h(0.0) == 0.0 and 0.5 * t <= h(t) <= t
        assert math.isclose(-h(-t), t / big) and -h(-t) <= t and -h(-t) < 0.5 * t
    assert "both h(t) and -h(-t)" in CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE.statement


def test_tested_use_bound_needs_unit_inputs():
    """x_j = +-eps independent, c = 0 (G = R Gaussian, so sign G is an independent Rademacher): kappa = 1, tau = 1
    and the conditions hold, but E y^2 = n eps^2 < tau n. The probe, which carries rms(x), is not fooled."""
    n, eps = 2, 0.1
    draws = [(eps * torch.tensor(x, dtype=torch.double), torch.tensor(s, dtype=torch.double))
             for x in itertools.product((-1.0, 1.0), repeat=n) for s in itertools.product((-1.0, 1.0), repeat=n)]
    updates = [_sign(s).reshape(1, n) for _, s in draws]
    second = sum(float((u @ x).square()) for u, (x, _) in zip(updates, draws)) / len(draws)
    assert math.isclose(second, n * eps ** 2) and second < 1 * n
    ratios = [float(action_ratio(u, x, math.inf)) ** 2 for u, (x, _) in zip(updates, draws)]
    assert math.isclose(sum(ratios) / len(ratios), 1.0)
    text = TESTED_USE_NONCANCELLATION.statement
    assert -1 < text.find("E x_j^2 = 1") < text.find("G_j = c x_j + R_j") < text.find("P_eff = infinity")
    assert "uniform in width" in text


def test_comparable_contributions_are_sufficient_only():
    """sigma = 1, g_1 = 1/P, g_2..g_P = 1: contributions not comparable (ratio 1/P), yet P_eff = 1 + P^2 (P - 1)."""
    for p in (4, 8, 16):
        g = torch.ones(p, dtype=torch.double)
        g[0] = 1 / p
        uses = list(torch.diag(g))
        assert math.isclose(float(effective_positions(uses, query=0)), 1 + p ** 2 * (p - 1))
    text = declared_positions(Mono()).statement
    assert "sufficient, not necessary" in text and "only while" not in text


def test_damped_entry_share_is_the_bias_corrected_step():
    """The shipped Adam's first step is g / (|g| + eps); uncorrected moments (1 - b1) g / (sqrt(1 - b2) |g| + eps)
    break the claim's sharp witness (g = r = c = d = eps = eta = 1, bound 1/4)."""
    step = float(ADAM.transform.execute(torch.ones(1, 1, dtype=torch.double), {}, 1, BETAS, 1.0))
    assert math.isclose(step, 1 / 2)
    uncorrected = (1 - BETAS[0]) / (math.sqrt(1 - BETAS[1]) + 1)
    assert uncorrected ** 2 < 1 / 4
    assert "bias-corrected first step" in DAMPED_ENTRY_SHARE.statement
    assert "any bias correction" not in DAMPED_ENTRY_SHARE.statement


def test_band_criterion_is_proved_not_open():
    """P40 (`pro_answers_compare/P40.md` 2(c)) proves the m^T A m > 0 criterion; only its formalisation is missing."""
    assert "band criterion is not formalised (the reconciliation proves it)" in ATTAINED_STEP_MAGNITUDE.statement
