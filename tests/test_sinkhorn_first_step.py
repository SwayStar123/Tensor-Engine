"""Sinkhorn's first step (`Sinkhorn.first_step`, `sinkhorn_moments`): its sigma^2 coefficients and remainders against
an independently checked table, predicted gains against float64 execution, and its refusals end to end."""
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine import ADAM, LION, derive_for, parameterize
from tensor_engine import sinkhorn_moments as moments
from tensor_engine.relative import LAMB
from tensor_engine.sinkhorn_defect import gradient_moment
from tensor_engine.errors import FirstStepRefused
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests.first_step_mhc_cases import BASE, BATCH, SEQ, _copied_streams, _misses, _predict, _sinkhorn_mix

T, EPS, I = 20, 1e-6, np.eye(16)


def _values(sigma: float) -> dict:
    f = moments.forward(T, EPS, sigma)
    q = moments.backward(T, EPS, sigma, I)[0, 0]
    root, square = moments.backward_roots(T, EPS, sigma, I)
    crossed = moments.backward_correlation(T, EPS, sigma, I)
    return {"E B^2": f.second[0, 0], "E B^4": f.fourth, "E q": q, "E q^2": square, "E sqrt q": root,
            **{f"E (J^T J')_bb, c = {c}": q * float(crossed(c)) for c in (-0.5, 0.0, 0.5)}}


def _referee(zero: dict) -> dict:
    """The independently checked table (n = 4, T = 20, eps = 1e-6): each moment's sigma^2 coefficient and its K, |E f -
    f(0) - coef sigma^2| <= K sigma^4 for 0 < sigma <= 0.05 (b = B(0), g = |J(0) e_b|^2)."""
    b2, g = zero["E B^2"], zero["E q"]
    return {"E B^2": (0.03515589844, 0.2814 * b2), "E B^4": (0.01318343555, 0.9506 * b2 ** 2),
            "E q": (-0.01318349707, 0.3533 * g), "E q^2": (-3.776477509e-4, 0.5725 * g ** 2),
            "E sqrt q": (-0.04557282422, 0.2395 * g ** 0.5),
            **{f"E (J^T J')_bb, c = {c}": (g * (-0.625001 + 0.25 * c), 0.9328 * g) for c in (-0.5, 0.0, 0.5)}}


def test_the_moments_match_the_referee_s_coefficients_and_remainders():
    """At sigma = 1e-3 the residual pins each sigma^2 coefficient to K sigma^2 (the table's digits); at 0.05 it is
    within the referee's K sigma^4. The crossed Jacobians pin the backward correlation's c-dependence."""
    zero = _values(0.0)
    for sigma in (1e-3, 0.05):
        values = _values(sigma)
        for name, (coef, k) in _referee(zero).items():
            residual = values[name] - zero[name] - coef * sigma ** 2
            assert abs(residual) <= k * sigma ** 4 + 1e-14 * abs(zero[name]), (name, sigma, residual / sigma ** 4, k)


def test_the_correlation_maps_end_at_their_moments():
    """c = 0: two independent draws, E[B] ^ 2 / E[B^2] and |E J|_S^2 / E tr(J^T S J); c = 1: one draw."""
    f = moments.forward(T, EPS, 0.05)
    assert moments.forward_correlation(T, EPS, 0.05)(0.0) == pytest.approx(f.mean ** 2 / f.second[0, 0], abs=1e-12)
    assert moments.forward_correlation(T, EPS, 0.05)(1.0) == 1.0
    assert moments.backward_correlation(T, EPS, 0.05, I)(1.0) == 1.0
    with moments._arb():
        whole, chaos0, _, _ = moments._gradient_parts(T, EPS, 0.05, moments._key(I))
        independent = float((chaos0 / whole).mid())
    assert moments.backward_correlation(T, EPS, 0.05, I)(0.0) == pytest.approx(independent, abs=1e-9)


def test_a_cotangent_direction_the_jacobian_annihilates_leaves_the_roots_enclosure_unchanged():
    """S = I - J/16 differs from I by the all-ones direction, which J^T annihilates (column sums held): its root
    moments' enclosures equal I's, the linear term read in ||S||_2 units (not the larger sqrt(||S||_1 ||S||_inf))."""
    eye, centred = (Fraction(1), Fraction(0), Fraction(0), Fraction(0)), (Fraction(1), Fraction(0), Fraction(0),
                                                                         Fraction(-1, 16))
    with moments._arb():
        for a, b in zip(moments._roots(T, EPS, 0.05, eye), moments._roots(T, EPS, 0.05, centred)):
            assert b.mid() - b.rad() <= a.mid() <= b.mid() + b.rad()
            assert float(b.rad()) == pytest.approx(float(a.rad()), rel=1e-6)


@pytest.mark.parametrize("case, name", [("sinkhorn_mix_edge", "adam"), ("sinkhorn_mix", "sgd"),
                                        ("sinkhorn_copies", "adam"), ("sinkhorn_copies", "sgd")])
def test_the_first_step_matches_execution(case, name):
    assert _misses(case, name, _predict(case, name)) == []


def _model(build, base, optimizer=ADAM):
    graph = build()
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    return GraphModel(graph, derivation, parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": 1}), {}))


@pytest.mark.parametrize("build, base, error, match", [
    (lambda: _sinkhorn_mix(0.25), BASE, FirstStepRefused, "logit RMS 0.25 outside"),
    (_sinkhorn_mix, {**BASE, "n": 3}, UnsupportedFirstStepError, "3 x 3 logits")])
def test_the_first_step_is_refused_outside_the_certificate(build, base, error, match):
    with pytest.raises(error, match=match):
        step_constants(_model(build, base), ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def test_the_column_defect_bound_matches_its_referee():
    """E max_j |g_j|^2 at the certificate's corner: the referee's E h^2 <= 1.01e-58 ||Sigma||_2 at n ||Sigma||_2 =
    ||S||_2 = 1; the fourth moment past Jensen over the second's square; both 0 at eps = 0 (column sums 1)."""
    assert 4 * gradient_moment(20, 1e-6, 0.05) == pytest.approx(1.0077e-58, rel=1e-3)
    assert gradient_moment(20, 1e-6, 0.05, 4) >= gradient_moment(20, 1e-6, 0.05) ** 2
    assert gradient_moment(20, 0.0, 0.05) == gradient_moment(20, 0.0, 0.05, 4) == 0.0


@pytest.mark.parametrize("optimizer", [LION, LAMB])
def test_copied_streams_refuse_a_step_normalising_the_defect(optimizer):
    with pytest.raises(FirstStepRefused, match="sub-damping gradient residue under"):
        step_constants(_model(_copied_streams, BASE, optimizer), optimizer, batch=BATCH, seq_len=SEQ,
                       betas=DEFAULT_BETAS)
