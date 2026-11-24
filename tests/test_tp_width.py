"""Width certificates (`tp.width`), the three-width extrapolation (`kappa._particle`) refuted as a bound by a cubic, and
`first_steps`' `FirstStep.limits`."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM
from tensor_engine.assumptions import width_certificate
from tensor_engine.sde import Undetermined
from tensor_engine.tp import kappa, width

from .tp_kappa_helpers import MLP_BASE, PROBE, _model, mlp

V, R = 64, 12
WIDTHS = (V // 2, V, 2 * V)


def test_the_three_width_extrapolation_is_no_bound_on_a_cubic():
    """P410's control F = 1 + 0.2 (x - 2)(x - 1)(x - 1/2), x = V / w: node values 1, 1, 1 at V/2, V, 2V, limit 0.8.
    `kappa._particle`, the reported uncertified extrapolation, reads ~0 against the true gap 0.2 (why it bounds nothing,
    `KAPPA_PARTICLE_BIAS`)."""
    def f(t):
        x = V * t
        return 1 + 0.2 * (x - 2) * (x - 1) * (x - 0.5)
    gap = f(1 / (2 * V)) - f(0)
    assert gap == pytest.approx(0.2)
    nodes = torch.tensor([[f(1 / w) for w in WIDTHS]] * R, dtype=torch.float64)
    assert abs(kappa._particle(nodes, lambda m, i: m[i])) < 1e-12


def test_a_limit_certificate_reads_no_width_and_misses_nothing():
    """`Limit` (a limit derived directly): its interval, centred, with its premise only and miss 0."""
    assert width.Limit(0.9, 1.1, "derived").bounds() == width.Bounded(
        1.0, (0.9, 1.1), 0.0, (width_certificate("limit in [0.9, 1.1]", "derived"),))
    with pytest.raises(ValueError, match="lower"):
        width.Limit(1.1, 0.9, "crossed")


def test_a_ratio_projects_positive_intervals_and_refuses_one_reaching_zero():
    """[prod L_n / prod U_d, prod U_n / prod L_d] rounded outward, the misses summed: Limit(1, 1) / Limit(3, 3) holds
    1/3, which the float quotient alone does not; a mean's interval not positive refuses."""
    a, b = width.Bounded(2.0, (1.0, 3.0), 0.01, ()), width.Bounded(4.0, (3.0, 5.0), 0.02, ())
    found = width.ratio((b,), (a,))
    assert found.value == 2.0 and found.miss == pytest.approx(0.03), found
    assert found.bounds[0] < 1.0 == pytest.approx(found.bounds[0]) and 5.0 < found.bounds[1] == pytest.approx(5.0)
    third = width.ratio((width.Limit(1, 1, "one").bounds(),), (width.Limit(3, 3, "three").bounds(),))
    assert third.bounds[0] < third.bounds[1] and Fraction(third.bounds[0]) <= Fraction(1, 3) <= Fraction(third.bounds[1])
    zero = width.Bounded(1.0, (-1.0, 3.0), 0.0, ())
    assert "not positive" in width.ratio((b,), (zero,)).reason
    assert width.ratio((b,), (Undetermined("why"),)) == Undetermined("why")


def test_first_steps_carries_a_means_derived_certificate_and_says_why_the_others_have_none():
    """W_h of the spherical-readout MLP with a `Limit` for E[b]: `FirstStep.limits` holds it as derived; E[a] and
    kappa's width limits are undetermined for want of a certificate."""
    model = _model(mlp(), ADAM, MLP_BASE)
    limit = width.Limit(0.5, 0.7, "a test derivation")
    found = kappa.first_steps(model, ADAM, **PROBE, replicas=2, groups={"W_h"},
                              certificates={"W_h": {"b": limit}})["W_h"]
    found = found.estimate if isinstance(found, kappa.Unbounded) else found
    assert found.limits["b"] == limit.bounds(), found.limits
    assert found.limits["a"] == found.limits["kappa"] == Undetermined(width.NO_CERTIFICATE), found.limits
