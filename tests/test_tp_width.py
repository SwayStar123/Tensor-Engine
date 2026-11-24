"""Width certificates (`tp.width`) on noiseless and noisy synthetic replicas whose limits come from their formulas, the
shipped three-width extrapolation (`kappa._particle`) as the negative control, and `first_steps`' `FirstStep.limits`."""
import math
from dataclasses import dataclass

import pytest
import torch
from scipy import stats

from tensor_engine import ADAM
from tensor_engine.assumptions import KAPPA_SAMPLING_NORMAL, width_certificate
from tensor_engine.sde import Undetermined
from tensor_engine.tp import kappa, width

from .tp_kappa_helpers import MLP_BASE, PROBE, _model, mlp

V, R, TAIL = 64, 12, 0.00135
WIDTHS = (V // 2, V, 2 * V)


def rows(f, widths, replicas=R):
    """Noiseless paired replicas of the mean X(w) = f(1 / w)."""
    return torch.tensor([[f(1 / w) for w in widths]] * replicas, dtype=torch.float64)


def lagrange(t):
    return [math.prod(u / (u - s) for j, u in enumerate(t) if j != i) for i, s in enumerate(t)]


def divided(t):
    return [1 / math.prod(s - u for j, u in enumerate(t) if j != i) for i, s in enumerate(t)]


@dataclass(frozen=True)
class Remainder:
    """A test certificate exercising `bounded`'s box, slack and checks: X = L + c1 / w + c2 / w^2 + r, |r| <= M / w^3
    (P411): T +- M sum |a_i| t_i^3, each 4-width window's third divided difference within M sum |d_i| t_i^3."""
    M: float
    nodes = 3

    def covers(self, w):
        return True

    def contrasts(self, t):
        return [lagrange(t)]

    def bounds(self, t, c):
        r = self.M * sum(abs(a) * s ** 3 for a, s in zip(lagrange(t), t))
        return c[0] - r, c[0] + r

    def checks(self, t):
        out = []
        for i in range(len(t) - 3):
            u, d = t[i:i + 4], divided(t[i:i + 4])
            r = self.M * sum(abs(x) * s ** 3 for x, s in zip(d, u))
            out.append(("order-3 divided difference", [0.0] * i + d + [0.0] * (len(t) - i - 4), -r, r))
        return out

    def premise(self):
        return width_certificate(f"|r(w)| <= {self.M:g} / w^3", "test")


def test_the_three_width_extrapolation_is_no_bound_on_a_cubic_and_no_certificate_refuses():
    """P410's control F = 1 + 0.2 (x - 2)(x - 1)(x - 1/2), x = V / w: node values 1, 1, 1 at V/2, V, 2V, limit 0.8.
    `kappa._particle`, the reported uncertified extrapolation, reads ~0 against the true gap 0.2 (why it bounds nothing,
    `KAPPA_PARTICLE_BIAS`); without a certificate the width limit is undetermined, saying why."""
    def f(t):
        x = V * t
        return 1 + 0.2 * (x - 2) * (x - 1) * (x - 0.5)
    gap = f(1 / (2 * V)) - f(0)
    assert gap == pytest.approx(0.2)
    y = torch.zeros(R, 1, dtype=torch.float64)
    assert abs(kappa._particle(y, lambda m, i: f(1 / WIDTHS[i]) + 0 * m.sum())) < 1e-12
    found = width.bounded(rows(f, WIDTHS), WIDTHS, None, TAIL)
    assert isinstance(found, Undetermined) and found.reason == width.NO_CERTIFICATE


def test_a_limit_certificate_reads_no_width_and_misses_nothing():
    """`Limit` (a limit derived directly): its interval whatever the rows, no sampling premise, miss 0."""
    found = width.bounded(torch.randn(R, 3, dtype=torch.float64), WIDTHS, width.Limit(0.9, 1.1, "derived"), TAIL)
    assert found == width.Bounded(1.0, (0.9, 1.1), 0.0, (width_certificate("limit in [0.9, 1.1]", "derived"),))
    with pytest.raises(ValueError, match="lower"):
        width.Limit(1.1, 0.9, "crossed")


def test_a_remainder_on_the_cubic_contains_its_limit_and_its_slack_widens_the_box():
    """The cubic, r = c3 / w^3 exactly with M = |c3|: the interval contains the limit (T - L = M h^3 at h = 1 / V, the
    half-width 5 M h^3, the nodewise extremal); a per-width slack s widens each side by s sum |a_i| = 5 s (Lagrange
    weights 1/3, -2, 8/3)."""
    c3 = -0.2 * V ** 3       # the cubic's t^3 coefficient

    def f(t):
        x = V * t
        return 1 + 0.2 * (x - 2) * (x - 1) * (x - 0.5)
    found = width.bounded(rows(f, WIDTHS), WIDTHS, Remainder(abs(c3)), TAIL)
    assert found.bounds[0] <= f(0) <= found.bounds[1], found
    assert found.value - f(0) == pytest.approx(abs(c3) / V ** 3) and found.value == pytest.approx(1.0), found
    assert found.stated == (Remainder(abs(c3)).premise(), KAPPA_SAMPLING_NORMAL) and found.miss == 2 * TAIL
    slack = width.bounded(rows(f, WIDTHS), WIDTHS, Remainder(abs(c3)), TAIL, slack=[1e-3] * 3)
    assert slack.bounds == pytest.approx((found.bounds[0] - 5e-3, found.bounds[1] + 5e-3), abs=1e-12)


def test_a_fourth_width_refutes_a_too_small_remainder_beyond_its_box_only():
    """M a tenth of the cubic's at V/4, V/2, V, 2V: the third divided difference refutes it; the same data with a slack
    covering the violation are not refuted."""
    c3 = 0.2 * V ** 3
    widths = (V // 4, *WIDTHS)

    def f(t):
        return 1 + 3 * t + c3 * t ** 3
    found = width.bounded(rows(f, widths), widths, Remainder(c3 / 10), TAIL)
    assert isinstance(found, Undetermined) and "contradicted by the widths" in found.reason, found
    excess = c3 - c3 / 10 * sum(abs(d) * s ** 3 for d, s in zip(divided([1 / w for w in widths]),
                                                                 [1 / w for w in widths]))
    loose = width.bounded(rows(f, widths), widths, Remainder(c3 / 10), TAIL, slack=[excess] * 4)
    assert isinstance(loose, width.Bounded), loose


def test_the_sampling_box_covers_at_its_nominal_rate_with_a_check_in_its_budget():
    """Noisy replicas at four widths (one contrast, one check: m = 2) of 1 + 3t + 10 t^3 with M its own (a radius far
    below the noise): a draw shared across widths (sd 0.05) plus per-width noise; over 2000 sets at a two-sided miss of
    5% the misses (not covering, or refuting the true premise) stay within 5% plus 3 binomial sds; at a two-sided
    miss of 1 (z ~ 0.7) the box misses far more."""
    gen = torch.Generator().manual_seed(1)
    widths = (V // 4, *WIDTHS)
    c3 = 10.0
    exact = rows(lambda t: 1 + 3 * t + c3 * t ** 3, widths)
    misses, naive = 0, 0
    for _ in range(2000):
        noisy = exact + 0.05 * torch.randn(R, 1, generator=gen, dtype=torch.float64) + 0.05 * torch.randn(
            R, 4, generator=gen, dtype=torch.float64)
        for tail, counter in ((0.025, "misses"), (0.5, "naive")):
            found = width.bounded(noisy, widths, Remainder(c3), tail)
            hit = isinstance(found, width.Bounded) and found.bounds[0] <= 1 <= found.bounds[1]
            if counter == "misses":
                misses += not hit
            else:
                naive += not hit
    assert misses / 2000 <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / 2000), misses
    assert naive / 2000 > 0.3, naive
    assert stats.binomtest(misses, 2000, 0.05, alternative="greater").pvalue > 1e-3


def test_bounded_refuses_degenerate_inputs():
    """One replica has no sampling box; a repeated width has no divided difference."""
    with pytest.raises(ValueError, match="two replicas"):
        width.bounded(torch.ones(1, 3, dtype=torch.float64), WIDTHS, Remainder(1.0), TAIL)
    with pytest.raises(ValueError, match="repeat"):
        width.bounded(torch.ones(R, 3, dtype=torch.float64), (V, V, 2 * V), Remainder(1.0), TAIL)


def test_a_ratio_projects_positive_intervals_and_refuses_one_reaching_zero():
    """[prod L_n / prod U_d, prod U_n / prod L_d] with the misses summed; a mean's interval not positive refuses."""
    a, b = width.Bounded(2.0, (1.0, 3.0), 0.01, ()), width.Bounded(4.0, (3.0, 5.0), 0.02, ())
    found = width.ratio((b,), (a,))
    assert found.value == 2.0 and found.bounds == (1.0, 5.0) and found.miss == pytest.approx(0.03), found
    zero = width.Bounded(1.0, (-1.0, 3.0), 0.0, ())
    assert "not positive" in width.ratio((b,), (zero,)).reason
    assert width.ratio((b,), (Undetermined("why"),)) == Undetermined("why")


def test_first_steps_carries_a_means_derived_certificate_and_says_why_the_others_have_none():
    """W_h of the spherical-readout MLP with a `Limit` for E[b]: `FirstStep.limits` holds it as derived; E[a] and
    kappa's width limits are undetermined for want of a certificate (kappa's finite-2V value unchanged)."""
    model = _model(mlp(), ADAM, MLP_BASE)
    limit = width.Limit(0.5, 0.7, "a test derivation")
    found = kappa.first_steps(model, ADAM, **PROBE, replicas=2, groups={"W_h"},
                              certificates={"W_h": {"b": limit}})["W_h"]
    found = found.estimate if isinstance(found, kappa.Unbounded) else found
    assert found.limits["b"] == width.Bounded(0.6, (0.5, 0.7), 0.0, (limit.premise(),)), found.limits
    assert found.limits["a"] == found.limits["kappa"] == Undetermined(width.NO_CERTIFICATE), found.limits
