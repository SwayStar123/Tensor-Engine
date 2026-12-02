"""Exact expectations of roots and ratios of Gaussian quadratic forms (`tensor_engine.quadratic_forms`)."""

import math

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import quadratic_forms as qf
from tests import bands

mp.mp.dps = 25

STRESS_WEIGHTS = [1e-4, 1.0, 1e4]
STRESS_COUNTS = [1e6, 5, 3]


def chi_square_closed_forms(a, d):
    """(E sqrt Q, E[z^2 / sqrt Q], E[z^2 / Q]) of a * chi-square(d), by mpmath's Gamma."""
    a, d = mp.mpf(a), mp.mpf(d)
    root = mp.sqrt(2 * a) * mp.gamma((d + 1) / 2) / mp.gamma(d / 2)
    return float(root), float(root / (a * d)), float(1 / (a * d))


def reference(kind, values, counts, query=0.0):
    """The kind's integral in x = ln s by mpmath tanh-sinh at 25 digits, split at integer points around the scales."""
    values = [mp.mpf(v) for v in values]
    counts = [mp.mpf(c) for c in counts]
    query = mp.mpf(query)

    def log_laplace(x):
        return -sum(c / 2 * mp.log(1 + 2 * a * mp.exp(x)) for a, c in zip(values, counts) if a > 0)

    def integrand(x):
        if kind == "root":
            return -mp.expm1(log_laplace(x)) * mp.exp(-x / 2)
        shift = x / 2 if kind == "inverse_root" else x
        return mp.exp(log_laplace(x) + shift) / (1 + 2 * query * mp.exp(x))

    scales = [-mp.log(2 * a) for a in values if a > 0]
    low = int(min(scales) - math.log(sum(counts)) - 90)
    high = int(max(scales) + 60)
    integral = mp.quad(integrand, [-mp.inf, *range(low, high, 5), mp.inf])
    scale = {"root": 0.5 / mp.sqrt(mp.pi), "inverse_root": 1 / mp.sqrt(mp.pi), "inverse": 1}[kind]
    return float(scale * integral)


def closed_form_gap(forms):
    """Largest relative gap of `forms` (`_quadrature`'s kinds) from the chi-square closed forms."""
    gap = 0.0
    for d in (1.0, 2.0, 3.0, 10.0, 1e6):
        a = 0.7
        root, inverse_root, inverse = chi_square_closed_forms(a, d)
        queries = np.array([a])
        for kind, expected in ((qf._ROOT, root), (qf._INVERSE_ROOT, inverse_root), (qf._INVERSE, inverse)):
            value, _ = forms(kind, np.array([a]), np.array([d]), np.zeros(1) if kind is qf._ROOT else queries)
            gap = max(gap, abs(value[0] / expected - 1))
    return gap


def test_quadrature_reproduces_chi_square_closed_forms():
    assert closed_form_gap(qf._quadrature) < 1e-12


def test_public_closed_form_matches_mpmath_gamma():
    for d in (1, 2, 3, 10, 1000, 10**6, 10**9):
        root, inverse_root, inverse = chi_square_closed_forms(2.5, d)
        assert qf.root_mean([2.5, 0.0], [d, 3]).value == pytest.approx(root, rel=1e-12)
        assert qf.inverse_root_weights([2.5], [d]).value[0] == pytest.approx(inverse_root, rel=1e-12)
        assert qf.inverse_weights([2.5], [d]).value[0] == pytest.approx(inverse, rel=1e-12)


def test_planted_laplace_exponent_fault_is_detected(monkeypatch):
    def wrong(x, log_two_a, counts):
        return -(1.0 / 3.0) * (np.logaddexp(0.0, log_two_a + x[:, None]) @ counts)

    monkeypatch.setattr(qf, "_log_laplace", wrong)
    assert closed_form_gap(qf._quadrature) > 1e-3


@pytest.mark.parametrize(
    ("values", "counts"),
    [
        ([1.0, 4.0, 0.25], [3, 2, 5]),
        ([0.0, 1.0, 3.0], [4, 6, 2]),
        ([1e-3, 2.0, 7.0, 0.5], [1.5, 0.5, 2.25, 8.0]),
        (STRESS_WEIGHTS, STRESS_COUNTS),
    ],
)
def test_identities(values, counts):
    values, counts = np.array(values), np.array(counts)
    root = qf.root_mean(values, counts).value
    inverse_root = qf.inverse_root_weights(values, counts).value
    inverse = qf.inverse_weights(values, counts).value
    positive = values > 0
    assert (counts * values * inverse_root)[positive].sum() == pytest.approx(root, rel=1e-11)
    assert (counts * values * inverse)[positive].sum() == pytest.approx(1.0, rel=1e-11)


@pytest.mark.parametrize(("a1", "a2"), [(4.0, 1.0), (1.0, 4.0), (1.0, 100.0), (3.0, 3.5), (1e4, 1e-4)])
def test_two_weights_against_elliptic_integral(a1, a2):
    # polar coordinates: E sqrt(Q) = E[r] (2 / pi) sqrt(a1) E(m), m = 1 - a2 / a1, E[r] = sqrt(pi / 2)
    expected = float(mp.sqrt(2 * mp.mpf(a1) / mp.pi) * mp.ellipe(1 - mp.mpf(a2) / a1))
    bounded = qf.root_mean([a1, a2], [1, 1])
    assert bounded.value == pytest.approx(expected, rel=1e-12)
    assert abs(bounded.value - expected) <= bounded.error


@pytest.mark.parametrize("kind", ["root", "inverse_root", "inverse"])
def test_stress_weights_against_mpmath(kind):
    values, counts = STRESS_WEIGHTS + [0.0], STRESS_COUNTS + [2.0]
    if kind == "root":
        bounded = qf.root_mean(values, counts)
        expected = [reference(kind, values, counts)]
        got = [bounded.value]
        errors = [bounded.error]
    else:
        function = qf.inverse_root_weights if kind == "inverse_root" else qf.inverse_weights
        bounded = function(values, counts)
        expected = [reference(kind, values, counts, query) for query in values]
        got, errors = list(bounded.value), list(bounded.error)
    for value, error, truth in zip(got, errors, expected):
        assert value == pytest.approx(truth, rel=1e-11)
        assert abs(value - truth) <= error
        assert error <= 1e-11 * truth


def test_non_integer_effective_counts_against_mpmath():
    values, counts = [0.0, 0.3, 2.0], [1.0, 1.7, 2.9]
    assert qf.inverse_mean(values, counts).value == pytest.approx(reference("inverse", values, counts), rel=1e-11)
    assert qf.inverse_root_weights(values, counts).value[0] == pytest.approx(
        reference("inverse_root", values, counts), rel=1e-11
    )


def test_monte_carlo_agrees_within_measured_standard_error():
    values, counts = np.array([1.0, 4.0, 0.25]), np.array([3, 2, 5])
    z = np.random.default_rng(7).standard_normal((10**6, int(counts.sum())))
    weights = np.repeat(values, counts)
    q = (z**2) @ weights
    first_of_four = int(counts[0])  # a coordinate carrying weight 4
    samples = {
        "root": np.sqrt(q),
        "inverse_root": z[:, first_of_four] ** 2 / np.sqrt(q),
        "inverse": z[:, first_of_four] ** 2 / q,
    }
    exact = {
        "root": qf.root_mean(values, counts).value,
        "inverse_root": qf.inverse_root_weights(values, counts).value[1],
        "inverse": qf.inverse_weights(values, counts).value[1],
    }
    for kind, draws in samples.items():
        standard_error = draws.std() / math.sqrt(draws.size)
        assert standard_error < 2e-3 * exact[kind]
        assert abs(draws.mean() - exact[kind]) <= bands.mean(draws, tests=len(samples))


def test_zero_weight_expectations_diverge_by_the_tail_exponent():
    assert qf.inverse_root_weights([0.0, 1.0], [3, 1]).value[0] == math.inf
    assert qf.inverse_root_weights([0.0, 1.0, 2.0], [3, 0.4, 0.6]).value[0] == math.inf
    assert qf.inverse_mean([0.0, 1.0, 2.0], [3, 1, 1]).value == math.inf
    assert qf.inverse_mean([0.0, 1.0], [3, 2]).value == math.inf
    assert qf.inverse_root_weights([0.0, 1.0], [2, 1]).value[0] == math.inf
    assert math.isfinite(qf.inverse_root_weights([0.0, 1.0], [2, 1]).value[1])
    assert math.isfinite(qf.inverse_root_weights([0.0, 1.0, 2.0], [3, 1, 1]).value[0])
    assert math.isfinite(qf.inverse_mean([0.0, 1.0, 2.0], [3, 1, 1.5]).value)
    assert qf.inverse_mean([0.0], [3]).value == math.inf
    assert qf.root_mean([0.0], [3]).value == 0.0


def test_just_above_divergence_needs_too_many_nodes_and_raises():
    with pytest.raises(qf.QuadratureError, match="nodes"):
        qf.inverse_root_weights([0.0, 1.0, 2.0], [3, 0.5, 0.50003])


def test_error_above_tolerance_raises(monkeypatch):
    monkeypatch.setattr(qf, "RELATIVE_TOLERANCE", 1e-30)
    with pytest.raises(qf.QuadratureError, match="error bound"):
        qf.root_mean([1.0, 2.0], [3, 4])


def test_error_bound_is_tight_and_equal_values_merge():
    bounded = qf.root_mean([1.0, 2.0, 1.0], [3, 4, 2])
    assert 0 < bounded.error < 1e-11 * bounded.value
    assert bounded.value == qf.root_mean([1.0, 2.0], [5, 4]).value


@pytest.mark.parametrize(
    ("values", "counts"), [([1.0, -1.0], [1, 1]), ([1.0, 2.0], [1, 0]), ([1.0], [1, 1]), ([math.nan], [1])]
)
def test_invalid_input_is_refused(values, counts):
    with pytest.raises(ValueError):
        qf.root_mean(values, counts)
