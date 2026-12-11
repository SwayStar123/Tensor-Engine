"""Hypotheses the sign-coherence and step-attainment premises need: each counterexample runs through the shipped
transform or probe and breaks the identity or bound once the hypothesis is dropped; the claim the premise cites must
name it (the premise itself is one plain sentence)."""
import itertools
import math
from fractions import Fraction

import torch

from tensor_engine.assumptions import (ATTAINED_STEP_MAGNITUDE, CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE,
                                       TESTED_USE_NONCANCELLATION, declared_positions)
from tensor_engine.calculus import ADAM, LION
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.step_share import DAMPED_ENTRY_SHARE
from tensor_engine.exponents import Mono
from tensor_engine.newton_schulz import polar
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
    assert {"sign_response_sum", "sign_update_coherence"} <= set(CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE.consequence)
    text = CLAIMS["sign_response_sum"].statement
    assert all(s in text for s in ("E x_j^2 = 1", "the common actual response mu", "G_j != 0 almost surely"))
    assert "sign(0) = 0" in CLAIMS["sign_update_coherence"].statement


def test_kernel_bounds_bind_both_directions():
    """R: 1/2 uniform on (-1, 0), 1/2 uniform on (0, L); x = 1, so mu(c) = h(c) = E sign(c + R). h(t) = t (t <= 1)
    meets q_1 = 1/2, q_2 = 1, v = 1, and -h(-t) = t / L meets the upper bound, yet mu(-t) / t = -1/L -> 0. The
    cells put every +-t on an edge, so 2 cells h is an exact integer sum of signs."""
    cells = 2000
    midpoints = torch.arange(cells, dtype=torch.double) + 0.5
    for big in (10, 100):
        r = torch.cat((-1 + midpoints / cells, big * midpoints / cells))
        total = lambda s: Fraction(int(_sign(s + r).sum()), 2 * cells)       # h(s), exact
        assert total(0.0) == 0
        for t in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
            assert total(float(t)) == t                                       # h(t) = t: within [t/2, t]
            assert -total(-float(t)) == t / big < t / 2                       # -h(-t) below the lower one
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
    assert "rms(U) rms(x) sqrt(n + n^2 / P_sign)" in text and "uniformly in width" in text      # carries rms(x)
    assert "P_eff" not in text                                      # P_sign, not the covariance P_eff
    for name in TESTED_USE_NONCANCELLATION.special_cases:
        assert "P_sign = mu^-2 (infinite at mu = 0)" in CLAIMS[name].statement


def _positions(g):
    """Diagonal-covariance P_eff of position 1 (sigma = 1) through the probe: one use gradient g_p e_p per position."""
    return float(effective_positions(list(torch.diag(torch.tensor(g, dtype=torch.double))), query=0))


def test_comparable_contributions_are_sufficient_only():
    """Neither direction needs comparability: contributions of ratio 1/P give P_eff = 1 + P^2 (P - 1) (g_1 = 1/P,
    the rest 1) and P_eff = P/2 + 1/(2P) = Theta(P) (half 1 with g_1 = 1, half 1/P)."""
    for p in (4, 8, 16):
        assert math.isclose(_positions([1 / p] + [1.0] * (p - 1)), 1 + p ** 2 * (p - 1), rel_tol=1e-14)
        assert math.isclose(_positions([1.0] * (p // 2) + [1 / p] * (p // 2)), p / 2 + 1 / (2 * p), rel_tol=1e-14)
    text = declared_positions(Mono()).statement
    assert "P_eff = 1 effective independent positions" in text
    assert "if the contributions |g_p| sigma_p stay comparable" in text                  # sufficient condition
    assert "only if" not in text and "only while" not in text                           # never necessary
    assert "nor does vanishing covariance" in text                                      # insufficient on its own
    text = CLAIMS["gaussian_effective_positions"].statement
    assert "Theta(P) only where the products stay comparable" in text                    # sufficient condition
    assert "Vanishing covariance alone does not make P_eff diverge" in text              # insufficient on its own


def test_damped_entry_share_is_the_bias_corrected_step():
    """The shipped Adam's first step is the claim's D = g / (|g| + eps). No shipped transform runs Adam's moments
    uncorrected (`Elementwise.bias_corrected` is `damped`), so the statement names the corrected step."""
    g = torch.tensor([[1.0, -2.0, 0.5, 0.0]], dtype=torch.double)
    for eps in (0.5, 1.0, 2.0):
        step = ADAM.transform.execute(g, {}, 1, BETAS, eps)
        assert torch.allclose(step, g / (g.abs() + eps), rtol=1e-15, atol=0)
    assert "bias-corrected first step" in DAMPED_ENTRY_SHARE.statement


def test_band_criterion_is_labelled_unformalised():
    """Finite form of P40 2(c): G = U V^T, tested x, m = V^T x, A = U^T U. The shipped polar factor of the damped
    G / (|G|_F + eps) carries tested energy |O x|^2 = sum over positive singular directions of (p.x)^2, which is
    at least |G x|^2 / s_max^2 >= m^T A m / |G|_F^2 and 0 when m^T A m = 0: a positive band exactly when m^T A m > 0."""
    generator = torch.Generator().manual_seed(0)
    outcomes = set()
    for _ in range(200):
        u = torch.randint(-1, 2, (2, 2), generator=generator).double()
        v = torch.randint(-1, 2, (3, 2), generator=generator).double()
        x = torch.randint(-1, 2, (3,), generator=generator).double()
        m = [sum(Fraction(int(x[j])) * int(v[j, k]) for j in range(3)) for k in range(2)]
        criterion = sum((sum(int(u[i, k]) * m[k] for k in range(2))) ** 2 for i in range(2))    # m^T A m, exact
        g = u @ v.T
        energy = float((polar(g / (g.norm() + 0.5)) @ x).square().sum())
        if criterion > 0:
            assert energy >= float(criterion) / float(g.square().sum()) * (1 - 1e-12)
        else:
            assert energy <= 1e-28
        outcomes.add(criterion > 0)
    assert outcomes == {True, False}
    assert "entry_attainment_criterion" in ATTAINED_STEP_MAGNITUDE.special_cases
    assert "the m^T A m > 0 band criterion itself is not formalised" in CLAIMS["entry_attainment_criterion"].statement
