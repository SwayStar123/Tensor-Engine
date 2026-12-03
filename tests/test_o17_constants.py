"""Independent identities and high-precision references for the scalar constants."""
import math
from dataclasses import replace
from fractions import Fraction as F
from types import SimpleNamespace

import json
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import constants, gaussian_forms
from tensor_engine.activations import ACTIVATIONS, key, resolve
from tensor_engine.errors import DerivationError
from tensor_engine.formats import E4M3, E5M2, BlockScaled
from tensor_engine.gaussian_forms import Piecewise, moment
from tensor_engine.precision.range import block_fractions
from tensor_engine import scalar_integrals
from tensor_engine.scalar_integrals import GaussianImage, interpolation_root, laplace_root
from tests import bands
from tensor_engine.step_constants import (MOMENT_MATCHED_NORM, GradientLaw, Stat, StepContext, block_rank_one_step,
                                          dense_columns, expected_l1)


def determined(actual, reference, scale=None):
    """``actual`` is the float an enclosure of ``reference`` (exact to 40 digits) determines
    (`scalar_integrals.determined`: within one float spacing, at ``scale`` or else at the value, of every point of the
    enclosure)."""
    spacing = math.ulp(abs(float(actual)) if scale is None else scale)
    with mp.workdps(40):
        assert abs(mp.mpf(actual) - mp.mpf(reference)) <= spacing, (actual, reference)


def rounded(actual, reference, operations):
    """``actual`` is a float formula of ``operations`` correctly rounded operations (libm's within one ulp: two) away
    from the exact ``reference``: within (1 + 2^-53)^operations - 1 relative."""
    with mp.workdps(40):
        reference = mp.mpf(reference)
        assert abs(mp.mpf(actual) - reference) <= ((1 + mp.mpf(2) ** -53) ** operations - 1) * abs(reference), \
            (actual, reference)


def checked(actual, reference, tolerance=2e-12):
    reference = float(reference)
    assert actual == pytest.approx(reference, rel=tolerance, abs=tolerance)
    assert actual != pytest.approx(reference + 100 * tolerance * max(1, abs(reference)), rel=tolerance, abs=tolerance)


@pytest.mark.parametrize("name", ["silu", "gelu"])
@pytest.mark.parametrize("scale", [0.0, 0.03, 1.3, 1000.0])
def test_absolute_mean_reads_the_claim_without_quadrature(monkeypatch, name, scale):
    def forbidden(*args, **kwargs):
        raise AssertionError("the claim needs no quadrature")

    monkeypatch.setattr(constants, "moment", forbidden)
    with mp.workdps(60):
        # r sqrt(2 / pi) / divisor: a division and sqrt inside, a product and a division outside
        rounded(constants.act_abs(name, scale), mp.mpf(scale) / mp.sqrt(2 * mp.pi), 4)


@pytest.mark.parametrize("name,derivative", [
    ("tanh", lambda x: 1 / mp.cosh(x) ** 2),
    ("silu", lambda x: 1 / (1 + mp.exp(-x)) + x * mp.exp(-x) / (1 + mp.exp(-x)) ** 2),
    ("gelu", lambda x: (1 + mp.erf(x / mp.sqrt(2))) / 2 + x * mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)),
    ("sin", mp.cos),
    ("sigmoid", lambda x: 1 / (4 * mp.cosh(x / 2) ** 2)),
])
def test_derivative_moments_against_independent_exact_derivatives(name, derivative):
    scale = 1.7
    with mp.workdps(50):
        def moment(power, absolute=False):
            def integrand(z):
                d = derivative(scale * z)
                return (abs(d) if absolute else d) ** power * mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)

            grid = [mp.mpf(k) / 8 for k in range(-160, 161)]
            zeros = [mp.findroot(lambda z: derivative(scale * z), (a, b), solver="anderson")
                     for a, b in zip(grid, grid[1:]) if derivative(scale * a) * derivative(scale * b) < 0]
            return mp.quad(integrand, [-mp.inf, *sorted(set(zeros) | {0}), mp.inf])

        second = moment(2)
        determined(constants.act_derivative_rms(name, scale), mp.sqrt(second))
        determined(constants.act_derivative_abs(name, scale), moment(1, True))
        determined(constants.act_derivative_kurtosis(name, scale), moment(4) / second ** 2)


def _autograd(name, x):
    """The torch executor's derivative at ``x`` (float64), with its choices at kinks."""
    import torch
    z = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    (dy,) = torch.autograd.grad(resolve(ACTIVATIONS[name].torch)(z).sum(), z)
    return dy.numpy()


@pytest.mark.parametrize("name", ["relu", "abs", "identity", key("leaky_relu", {"negative_slope": 0.2})])
def test_declared_linear_halves_and_autograd_kinks(name):
    activation = ACTIVATIONS[name]
    slopes = activation.linear_halves
    actual = _autograd(name, np.array([-2.0, 0.0, 3.0]))
    np.testing.assert_array_equal(actual, [slopes[0], activation.derivative_at_zero, slopes[1]])
    assert actual[0] != slopes[0] + 0.25
    with mp.workdps(40):
        exact = [mp.mpf(v) for v in slopes]
        # (|a|^p + |b|^p) / 2: two powers, a sum and a halving; then a sqrt, or a quotient of a square
        rounded(constants.act_derivative_rms(name, 2.3), mp.sqrt(sum(v * v for v in exact) / 2), 5)
        rounded(constants.act_derivative_abs(name, 2.3), sum(abs(v) for v in exact) / 2, 3)
        rounded(constants.act_derivative_kurtosis(name, 2.3), 2 * sum(v ** 4 for v in exact) / sum(v * v for v in exact)
                ** 2, 10)


@pytest.mark.parametrize("scale", [0.0, 1.3, 9.0])
def test_declared_exponential_uses_the_gaussian_moment_generating_function(monkeypatch, scale):
    def forbidden(*args, **kwargs):
        raise AssertionError("exponential Gaussian moments are analytic")

    monkeypatch.setattr(gaussian_forms, "_integral", forbidden)
    with mp.workdps(60):
        variance = mp.mpf(scale) ** 2
        determined(constants.act_abs("exp", scale), mp.exp(variance / 2))
        determined(constants.act_rms("exp", scale), mp.exp(variance))
        determined(constants.act_moment("exp", 4, scale), mp.exp(8 * variance))
        determined(constants.act_derivative_abs("exp", scale), mp.exp(variance / 2))
        determined(constants.act_derivative_rms("exp", scale), mp.exp(variance))
        determined(constants.act_derivative_kurtosis("exp", scale), mp.exp(4 * variance))
        for derivative in (False, True):
            determined(constants.act_corr_map("exp", scale, derivative)(0.7), mp.exp(variance * (mp.mpf(0.7) - 1)),
                       1.0)


@pytest.mark.parametrize("rho", [-0.999999, -0.3, 0.6, 0.999999])
def test_declared_halfline_kernels_against_arccosine_and_arcsine(rho):
    with mp.workdps(60):
        angle = mp.acos(rho)
        kernel = (mp.sin(angle) + (mp.pi - angle) * rho) / mp.pi
        checked(constants.act_corr("relu", 1000, rho), kernel, 2e-15)
        checked(constants.act_corr_map("abs", 2, True)(rho), 2 * mp.asin(rho) / mp.pi, 2e-15)
        slope = mp.mpf("0.2")
        name = key("leaky_relu", {"negative_slope": float(slope)})
        checked(constants.act_corr(name, 0.1, rho), (2 * slope * rho + (1 - slope) ** 2 * kernel) / (1 + slope ** 2),
                2e-15)


INTERPOLATIONS = [(0.7, 1.2, 0.4), (0.7, 1.0, 1e-12), (0.7, 1.0, 0.0), (0.7, 0.0, 1.0), (1e-6, 1.0, 1.0),
                  (1e3, 1.0, 1e-30), (2.0, 1e-100, 3e-100), (0.0, 2.0, 5.0)]


def _interpolation_reference(s, ma, mb):
    """E sqrt((1 - sZ)^2 ma + (sZ)^2 mb) by 40-digit mpmath quadrature at unit ma + mb, split at 0 and where the
    energy is least."""
    with mp.workdps(40):
        s, ma, mb = mp.mpf(s), mp.mpf(ma), mp.mpf(mb)
        if s == 0:
            return mp.sqrt(ma)
        scale, ma, mb = ma + mb, ma / (ma + mb), mb / (ma + mb)
        return mp.sqrt(scale) * mp.quad(lambda z: mp.sqrt((1 - s * z) ** 2 * ma + (s * z) ** 2 * mb) * mp.npdf(z),
                       [-mp.inf, *sorted({mp.mpf(0), ma / (s * (ma + mb))}), mp.inf])


@pytest.mark.parametrize("s,ma,mb", INTERPOLATIONS)
def test_interpolation_root_is_within_a_float_spacing_of_high_precision_quadrature(s, ma, mb):
    value = interpolation_root(s, ma, mb)
    assert abs(mp.mpf(value) - _interpolation_reference(s, ma, mb)) <= math.ulp(value)


def test_interpolation_root_against_monte_carlo():
    s, ma, mb = INTERPOLATIONS[0]
    w = s * np.random.default_rng(5).standard_normal(2_000_000)
    draws = np.sqrt((1 - w) ** 2 * ma + w ** 2 * mb)
    assert abs(draws.mean() - interpolation_root(s, ma, mb)) <= bands.mean(draws)


def test_the_interpolation_reference_rejects_an_integrand_blind_to_its_branch_cut(monkeypatch):
    """Planted: an integrand ignoring `acb.integral`'s analytic flag (its square root's branch points 1e-6 off the
    line) returns a narrow, wrong ball, which the reference comparison above rejects."""
    real = scalar_integrals.integral
    monkeypatch.setattr(scalar_integrals, "integral",
                        lambda integrand, ends: real(lambda z, analytic: integrand(z, False), ends))
    value = interpolation_root(*INTERPOLATIONS[1])
    assert abs(mp.mpf(value) - _interpolation_reference(*INTERPOLATIONS[1])) > math.ulp(value)


def test_norm_readings_are_exact_where_the_law_is_known_and_stated_elsewhere():
    """Gaussian factors read the chi mean, constant magnitudes sqrt(K), both unstated; anything else is Gamma-matched,
    inside Hoelder's bracket, and stated (`MOMENT_MATCHED_NORM`)."""
    def context():
        return StepContext(None, 1, 1, frozenset())

    with mp.workdps(50):
        chi = lambda k: mp.sqrt(2) * mp.gamma(mp.mpf(k + 1) / 2) / mp.gamma(mp.mpf(k) / 2)
        x, d = Stat(0.4), Stat(0.3)
        sc = context()
        law = GradientLaw(2, dense_columns(5, 1, x), -2, d, 1, True, x, context=sc)
        checked(block_rank_one_step(law, True).gain, 2 * 2 * d.abs * mp.sqrt(5) * mp.mpf("0.4") * chi(5), 3e-15)
        checked(block_rank_one_step(law, False).gain, 2 * 5 * x.abs * mp.sqrt(2) * mp.mpf("0.3") * chi(2), 3e-15)
        several = GradientLaw(2, dense_columns(5, 6, x), -2, d, 6, True, x, context=sc)
        checked(expected_l1(several), 2 * 5 * 2 * mp.sqrt(2 / mp.pi) * mp.mpf("0.12") * chi(6), 3e-15)
        constant = Stat(0.4, abs_mean=0.4, kurt=1)
        checked(expected_l1(replace(several, x=constant, columns=dense_columns(5, 6, constant))),
                2 * 5 * 2 * mp.sqrt(2 / mp.pi) * mp.mpf("0.12") * mp.sqrt(6), 3e-15)
        assert not sc.stated
    heavy = Stat(0.4, abs_mean=0.25, kurt=6)
    for read in (lambda law: block_rank_one_step(law, True), expected_l1):
        sc = context()
        read(GradientLaw(2, dense_columns(5, 6 if read is expected_l1 else 1, heavy), -2, d, 6 if read is expected_l1
                         else 1, True, heavy, context=sc))
        assert list(sc.stated) == [MOMENT_MATCHED_NORM]
    with pytest.raises(DerivationError, match="not derived"):
        dense_columns(5, 6, x)[0].root_mean()


def test_derived_gaussians_stay_gaussian_and_other_readings_are_stated():
    """A sum of Gaussians and a scaled Gaussian keep the Gaussian law (propagated, not inferred: Gaussian moments given
    as numbers do not make one); a non-Gaussian signal and correlated uses state their readings; a zero tensor's norm
    is 0."""
    from tensor_engine.step_constants import (EFFECTIVE_USES_NORM, SCALE_MIXTURE_SIGNAL, scaled, sign_mean,
                                              sum_kurtosis, vector_norm)
    summed = Stat(math.sqrt(0.3 ** 2 + 0.7 ** 2), kurt=sum_kurtosis(Stat(0.3), Stat(0.7)))
    assert summed.gaussian and scaled(Stat(0.4), 3.7).gaussian
    assert not Stat(0.4, kurt=3.001).gaussian and not Stat(0.4, abs_mean=0.3).gaussian
    assert not Stat(0.4, abs_mean=sign_mean() * 0.4).gaussian
    sc = StepContext(None, 1, 1, frozenset())
    assert vector_norm(Stat(0.0, abs_mean=0.0, kurt=0.0), 5, sc) == 0.0
    x, heavy = Stat(0.4), Stat(0.3, abs_mean=0.2, kurt=6)
    expected_l1(GradientLaw(2, dense_columns(5, 6, x), 1, heavy, 6, True, x, context=sc))
    assert set(sc.stated) == {SCALE_MIXTURE_SIGNAL, MOMENT_MATCHED_NORM}

    class Correlated:
        effective_uses, batch, signals = 3.5, 0, None
    sc = StepContext(None, 1, 1, frozenset())
    expected_l1(GradientLaw(2, dense_columns(5, 6, x), 1, Stat(0.3), 6, True, x, coherence=Correlated(), context=sc))
    assert list(sc.stated) == [EFFECTIVE_USES_NORM]


def test_identical_supplied_moments_do_not_determine_the_norm_mean():
    with mp.workdps(70):
        base = [mp.mpf(1) / 5] * 5
        other = [p + mp.mpf(v) / 240 for p, v in zip(base, [5, -18, 24, -14, 3])]
        for power in (0, 1, 2, 4):
            checked(sum(p * j ** power for j, p in enumerate(base)), sum(p * j ** power for j, p in enumerate(other)),
                    1e-15)
        norm = lambda ps: sum(p * q * mp.sqrt(i * i + j * j) for i, p in enumerate(ps) for j, q in enumerate(ps))
        assert abs(norm(base) - norm(other)) > mp.mpf("1e-6")


# ----- the mean norm of i.i.d. entries by the Laplace transform (`scalar_integrals.laplace_root`) -----------------------

NORM_LAWS = [("relu", 1.0), (key("leaky_relu", {"negative_slope": 0.2}), 1.3), ("abs", 0.7), ("relu6", 3.0),
             ("hardsigmoid", 2.0), ("relu6", 300.0)]


def _image(name, r):
    return GaussianImage(ACTIVATIONS[name].gaussian_form, ACTIVATIONS[name].magnitude, r)


def _mp_pieces(form, r):
    """(lo, hi, alpha, b) of f(rz) = alpha z + b in mpmath (None: infinite)."""
    edges = [None, *(mp.mpf(e.numerator) / e.denominator / r for e in form.edges), None]
    for lo, hi, p in zip(edges, edges[1:], form.polynomials):
        p = [mp.mpf(F(c).numerator) / F(c).denominator for c in p] + [0, 0]
        yield lo, hi, p[1] * r, p[0]


def _mp_law(form, r):
    """f(rz) and the breakpoints in z, in mpmath."""
    pieces = list(_mp_pieces(form, mp.mpf(r)))

    def f(z):
        return next(a * z + b for lo, hi, a, b in pieces if (lo is None or z >= lo) and (hi is None or z <= hi))
    return f, [-mp.inf, *(hi for _, hi, _, _ in pieces[:-1]), mp.inf]


@pytest.mark.parametrize("name,r", NORM_LAWS)
def test_laplace_transform_encloses_direct_quadrature(name, r):
    """The completed-square closed form of E exp(-t w) holds the 40-digit quadrature of its definition."""
    from flint import acb, arb
    law = _image(name, r)
    with mp.workdps(40):
        f, kinks = _mp_law(law.form, r)
        energy = mp.quad(lambda z: f(z) ** 2 * mp.npdf(z), kinks)
        for t in ("0.001", "1", "37.5", "1e6"):
            reference, error = mp.quad(lambda z: mp.exp(-mp.mpf(t) * f(z) ** 2 / energy) * mp.npdf(z), kinks,
                                       error=True)
            ball = law.laplace(acb(arb(t)), False).real
            assert abs(mp.mpf(ball.mid().str(40, radius=False)) - reference) <= float(ball.rad()) + error


@pytest.mark.parametrize("name,r", NORM_LAWS)
def test_one_entry_s_norm_is_its_absolute_mean(name, r):
    with mp.workdps(40):
        f, kinks = _mp_law(ACTIVATIONS[name].gaussian_form, r)
        reference = (mp.quad(lambda z: abs(f(z)) * mp.npdf(z), kinks)
                     / mp.sqrt(mp.quad(lambda z: f(z) ** 2 * mp.npdf(z), kinks)))
    value = laplace_root(_image(name, r), 1)
    assert abs(mp.mpf(value) - reference) <= math.ulp(value)


@pytest.mark.parametrize("k", [2, 8, 64])
def test_relu_and_abs_norms_are_chi_mixtures(k):
    """relu(Z)^2 / E relu^2 = 2 Z^2 on a Binomial(k, 1/2) count of entries: E sqrt(S) = Sum_j C(k, j) 2^-k sqrt(2) chi_j;
    |Z|'s is the chi mean."""
    with mp.workdps(40):
        chi = lambda j: mp.sqrt(2) * mp.gamma(mp.mpf(j + 1) / 2) / mp.gamma(mp.mpf(j) / 2) if j else 0
        relu = sum(mp.binomial(k, j) * mp.mpf(2) ** -k * mp.sqrt(2) * chi(j) for j in range(k + 1))
        for value, reference in ((laplace_root(_image("relu", 0.6), k), relu), (laplace_root(_image("abs", 2.0), k),
                                                                                 chi(k))):
            assert abs(mp.mpf(value) - reference) <= math.ulp(value)


def test_laplace_norm_against_a_high_precision_outer_integral(name="relu6", r=3.0, k=2):
    """(2 sqrt(pi))^-1 Int_0^inf 2 (1 - L(v^2)^k) v^-2 dv at 25 digits, L by quadrature of its definition."""
    with mp.workdps(25):
        f, kinks = _mp_law(ACTIVATIONS[name].gaussian_form, r)
        energy = mp.quad(lambda z: f(z) ** 2 * mp.npdf(z), kinks)

        def outer(v):
            if v == 0:
                return 2 * k
            laplace = mp.quad(lambda z: mp.exp(-v * v * f(z) ** 2 / energy) * mp.npdf(z), kinks)
            return 2 * -mp.expm1(k * mp.log(laplace)) / (v * v)
        reference, error = mp.quad(outer, [0, 0.25, 0.5, 1, 2, 4, 8, 16, 64, mp.inf], error=True)
        value = laplace_root(_image(name, r), k)
        assert abs(mp.mpf(value) - reference / (2 * mp.sqrt(mp.pi))) <= math.ulp(value) + error


@pytest.mark.parametrize("name,r,k", [("relu", 1.0, 2), ("relu6", 3.0, 8), ("hardsigmoid", 2.0, 2)])
def test_laplace_norm_against_monte_carlo(name, r, k):
    f = ACTIVATIONS[name]
    rng = np.random.default_rng(11)
    draws = np.concatenate([np.sqrt((f.numpy(r * rng.standard_normal((200_000, k))) ** 2).sum(1)) for _ in range(10)])
    with mp.workdps(30):
        g, kinks = _mp_law(f.gaussian_form, r)
        rms = float(mp.sqrt(mp.quad(lambda z: g(z) ** 2 * mp.npdf(z), kinks)))
    assert abs(draws.mean() - rms * laplace_root(_image(name, r), k)) <= bands.mean(draws, tests=3)


@pytest.mark.parametrize("k", [2 ** 19, 10 ** 6, 10 ** 7])
def test_laplace_norm_at_many_entries(k):
    """The working precision grows with log k (1 - L^k cancels): |Z|'s norm is the chi mean; relu's the outer integral
    of its closed L(t) = (1 + (1 + 4t)^-1/2) / 2 by 40-digit mpmath quadrature."""
    with mp.workdps(40):
        chi = mp.sqrt(2) * mp.exp(mp.loggamma(mp.mpf(k + 1) / 2) - mp.loggamma(mp.mpf(k) / 2))
        value = laplace_root(_image("abs", 1.0), k)
        assert abs(mp.mpf(value) - chi) <= math.ulp(value)

        def outer(v):
            return 2 * k if v == 0 else 2 * -mp.expm1(k * mp.log((1 + 1 / mp.sqrt(1 + 4 * v * v)) / 2)) / (v * v)
        reference, error = mp.quad(outer, [0, *(mp.mpf(10) ** (e / 2) for e in range(-20, 9)), mp.inf], error=True)
        value = laplace_root(_image("relu", 1.0), k)
        assert abs(mp.mpf(value) - reference / (2 * mp.sqrt(mp.pi))) <= math.ulp(value) + error


def test_laplace_norm_reads_the_atom_and_refuses_an_overstated_one():
    """relu's atom at 0 (P = 1/2) sets the upper tail bound. Planted: an atom dropped from it leaves a looser bound that
    still holds the value; one overstated (above L(t) at the cut) is refused."""
    from flint import arb

    class Dropped(GaussianImage):
        def zero(self):
            return arb(0)

    class Overstated(GaussianImage):
        def zero(self):
            return arb(3) / 4
    relu = (ACTIVATIONS["relu"].gaussian_form, ACTIVATIONS["relu"].magnitude, 1.0)
    assert laplace_root(Dropped(*relu), 2) == laplace_root(_image("relu", 1.0), 2)
    with pytest.raises(DerivationError, match="atom above"):
        laplace_root(Overstated(*relu), 2)


def test_norm_root_reads_a_declared_law_exactly_and_drops_it_with_the_moments():
    """An activation output's declared law (`Stat.law`) gives the exact Laplace norm, unstated, through a rescaling;
    a rule that changes its moments drops it (Moment-matched, stated). Planted: the law kept through such a change
    reads the relu value where the entries are relu(Z) times an independent N(0, 1) factor, off its own Monte Carlo."""
    from tensor_engine.step_constants import declared, scaled, sign_mean, vector_norm
    law = _image("relu", 1.0)
    relu = declared(Stat(math.sqrt(0.5), abs_mean=1 / math.sqrt(2 * math.pi), kurt=6.0), law)
    sc = StepContext(None, 1, 1, frozenset())
    assert vector_norm(scaled(relu, 3.0), 2, sc) == 3.0 * math.sqrt(0.5) * laplace_root(law, 2)
    assert not sc.stated
    times = replace(relu, abs_mean=relu.abs * sign_mean(), kurt=3 * relu.kurt)    # relu(Z) Z', Z' an N(0, 1) factor
    assert times.law is None
    matched = vector_norm(times, 2, sc)
    assert list(sc.stated) == [MOMENT_MATCHED_NORM]
    rng = np.random.default_rng(12)
    draws = np.sqrt(((np.maximum(rng.standard_normal((2_000_000, 2)), 0) * rng.standard_normal((2_000_000, 2))) ** 2)
                    .sum(1))
    kept = vector_norm(replace(times, law=law, law_at=(times.kurt, times.abs_mean, times.rms)), 2, sc)
    assert abs(draws.mean() - kept) > bands.mean(draws, tests=2)
    assert abs(draws.mean() - matched) > bands.mean(draws, tests=2)      # moments do not determine it either


@pytest.mark.parametrize("fn,exact", [("relu", True), ("relu6", True), ("gelu", False), ("hardswish", False)])
def test_an_activation_of_a_gaussian_declares_its_law_for_the_norms(fn, exact):
    """`Act.first_step` declares f(rZ) on a Gaussian input: a piecewise-linear f's norm is the Laplace value, unstated;
    a smooth or quadratic piece's stays the stated Gamma match. A non-Gaussian input declares nothing."""
    from tensor_engine import Graph
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine.step_constants import declared, vector_norm
    from tensor_engine.use_kernels import Uses
    g = Graph()
    op = g.act(g.input("x", g.dim("d", width=1)), fn, name=fn).producer
    sc = SimpleNamespace(uses_of=lambda stat: Uses(np.eye(2), 0.0), state=lambda s: None)
    rule = PRIMITIVES["act"].first_step(op, [Stat(1.5)], None, sc)
    assert rule.law == GaussianImage(ACTIVATIONS[fn].gaussian_form, ACTIVATIONS[fn].magnitude, 1.5)
    rms = math.sqrt(float(gaussian_forms.moment(rule.law.form, rule.law.bound, 1.5, gaussian_forms.SQUARE).mid()))
    context = StepContext(None, 1, 1, frozenset())
    norm = vector_norm(declared(Stat(rms, abs_mean=rule.abs_mean, kurt=rule.kurt), rule.law), 4, context)
    assert rule.law.enclosed == exact
    assert list(context.stated) == ([] if exact else [MOMENT_MATCHED_NORM])
    if exact:
        assert norm == rms * laplace_root(rule.law, 4)
    assert PRIMITIVES["act"].first_step(op, [Stat(1.5, abs_mean=0.9, kurt=4.0)], None, sc).law is None


def test_atoms_and_per_use_factors_are_not_read_as_gaussian():
    """Kurtosis 3 alone does not make the Gaussian law of assumption (1): entries with an atom, a row atom or per-use
    factors (a fixed-size sum's scale mixture, `Stat.gated`) carry no law, so an activation of them declares none."""
    from tensor_engine import Graph
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine.step_constants import PointMass
    from tensor_engine.use_kernels import Uses
    g = Graph()
    op = g.act(g.input("x", g.dim("d", width=1)), "relu", name="relu").producer
    sc = SimpleNamespace(uses_of=lambda stat: Uses(np.eye(2), 0.0), state=lambda s: None)
    assert Stat(1.0).gaussian
    for stat in (Stat(1.0, atom=PointMass(0.5, zero=True)), Stat(1.0, row_atom=PointMass(0.1)), Stat(1.0, gated=True)):
        assert not stat.gaussian
        assert PRIMITIVES["act"].first_step(op, [stat], None, sc).law is None


@pytest.mark.parametrize("kind", ["stream", "stop_gradient"])
def test_an_identity_keeps_its_input_s_law(kind):
    """An op that copies its entries declares its input's law (a Gaussian's, or an activation's), so a norm downstream
    reads it exactly; the Gaussian is not re-inferred from moments."""
    from tensor_engine import Graph, Mono
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine.scalar_integrals import GAUSSIAN
    from tensor_engine.step_constants import declared
    g = Graph()
    x = g.input("x", g.dim("d", width=1))
    op = (g.stream(x, "s", Mono.of(depth=1)) if kind == "stream" else g.stop_gradient(x)).producer
    relu = declared(Stat(math.sqrt(0.5), abs_mean=1 / math.sqrt(2 * math.pi), kurt=6.0), _image("relu", 1.0))
    for stat, law in ((Stat(1.0), GAUSSIAN), (relu, _image("relu", 1.0))):
        assert PRIMITIVES[kind].first_step(op, [stat], None, None).law == law


def test_zero_energy_variance_determines_norms_without_a_gaussian_declaration():
    x, d = Stat(2.0, abs_mean=2.0, kurt=1), Stat(3.0, abs_mean=3.0, kurt=1)
    sc = StepContext(None, 1, 1, frozenset())
    law = GradientLaw(2, dense_columns(3, 1, x), 1, d, 1, True, x, context=sc)
    with mp.workdps(50):
        checked(block_rank_one_step(law, True).gain, 2 * 3 * mp.sqrt(3) * 2 * mp.sqrt(3), 2e-15)
        checked(block_rank_one_step(law, False).gain, 3 * 2 * mp.sqrt(2) * 3 * mp.sqrt(2), 2e-15)
    assert not sc.stated


@pytest.mark.parametrize("scale,ma,mb", [(0.0, 1.0, 0.5), (0.7, 1.2, 0.4), (2.0, 0.0, 1.0), (1.0, 0.0, 0.0)])
def test_lerp_first_step_against_gaussian_integrals(monkeypatch, scale, ma, mb):
    from tensor_engine.primitives.lerp import Lerp
    from tensor_engine.step_constants import StepContext

    monkeypatch.setattr("tensor_engine.primitives.lerp.weight_std", lambda op, ctx: scale)
    sc = StepContext(SimpleNamespace(), 1, 1, frozenset())
    rule = Lerp().first_step(None, [Stat(math.sqrt(ma)), Stat(math.sqrt(mb))], None, sc)
    with mp.workdps(60):
        density = lambda z: mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)
        energy = lambda z: (1 - scale * z) ** 2 * ma + (scale * z) ** 2 * mb
        first = mp.quad(lambda z: energy(z) * density(z), [-mp.inf, 0, mp.inf])
        fourth = 3 * mp.quad(lambda z: energy(z) ** 2 * density(z), [-mp.inf, 0, mp.inf])
        absolute = mp.sqrt(2 / mp.pi) * mp.quad(lambda z: mp.sqrt(energy(z)) * density(z), [-mp.inf, 0, mp.inf])
        checked(rule.abs_mean, absolute, 3e-12)
        checked(rule.kurt, fourth / first ** 2 if first else 3, 3e-12)
        for result, mean in zip(rule.backward(Stat(1)), (1, 0)):
            moment = mp.quad(lambda z: (mean + scale * z) ** 2 * density(z), [-mp.inf, 0, mp.inf])
            absolute = mp.quad(lambda z: abs(mean + scale * z) * density(z),
                               [-mp.inf, -mean / scale, mp.inf] if scale else [-mp.inf, 0, mp.inf])
            fourth = 3 * mp.quad(lambda z: (mean + scale * z) ** 4 * density(z), [-mp.inf, 0, mp.inf])
            checked(result.rms, mp.sqrt(moment), 2e-14)
            checked(result.abs, mp.sqrt(2 / mp.pi) * absolute, 2e-14)
            checked(result.kurt, fourth / moment ** 2 if moment else 3, 2e-14)


@pytest.mark.parametrize("element", [E4M3, E5M2])
@pytest.mark.parametrize("block", [1, 2, 32])
def test_block_binades_against_independent_high_precision_order_statistics(element, block):
    fmt, rms = BlockScaled(element, block=block), 1.3
    with mp.workdps(50):
        cdf = lambda x: mp.erf(x / rms / mp.sqrt(2))
        density = lambda x: mp.sqrt(2 / mp.pi) / rms * mp.exp(-x * x / (2 * rms * rms))
        references = []
        for boundary, overflow in ((element.overflow, True), (element.normal, False), (element.flush, False)):
            total = mp.mpf(0)
            for exponent in range(-70, 10):
                low, high = mp.mpf(2) ** exponent, mp.mpf(2) ** (exponent + 1)
                threshold = mp.mpf(2) ** (exponent - element.emax) * mp.mpf(boundary.numerator) / boundary.denominator
                edges = [low, threshold, high] if low < threshold < high else [low, high]

                def integrand(m):
                    p = cdf(m)
                    selected = int(m >= threshold) if overflow else int(m < threshold)
                    other = max(p - cdf(threshold), 0) if overflow else cdf(min(m, threshold))
                    return density(m) * (p ** (block - 1) * selected
                                         + ((block - 1) * p ** (block - 2) * other if block > 1 else 0))

                total += mp.quad(integrand, edges)
            references.append(total)
        actual = block_fractions(fmt, rms)
        for value, reference in zip((actual.overflow, actual.subnormal, actual.flush), references):
            checked(value, reference, 3e-14)




# ----- declared forms (`gaussian_forms`) and the constants read from them ---------------------------------------------

FORMED = [name for name in ACTIVATIONS if ACTIVATIONS[name].gaussian_form is not None] + \
    [key("leaky_relu", {"negative_slope": 0.2})]
REFERENCES = json.loads(Path(__file__).with_name("constant_references.json").read_text())
ULP = 2.0 ** -52
MC_DRAWS, MC_SIGMAS = 2_000_000, 5      # 5 standard errors: ~6e-7 per check, ~1e-4 over the parametrisation


def _executed(name, x):
    import torch
    return resolve(ACTIVATIONS[name].torch)(torch.tensor(x, dtype=torch.float64)).numpy()


def _agrees(declared, executed, x):
    """Within 4e-15 relative, plus 4e-15 max(1, |x|) absolute: the executor rounds terms of size |x| (gelu_tanh's
    x (1 + tanh) is 0 in floats where it is -5e-15)."""
    declared, executed = np.asarray(declared, dtype=float), np.asarray(executed, dtype=float)
    bad = np.abs(declared - executed) > 4e-15 * (np.abs(executed) + np.maximum(1, np.abs(x)))
    assert not bad.any(), list(zip(x[bad][:5], declared[bad][:5], executed[bad][:5]))


@pytest.mark.parametrize("name", FORMED)
def test_declared_forms_are_the_executed_functions_and_derivatives(name):
    """Each `gaussian_form`, evaluated in arb, against the torch executor on [-40, 40] and beside its edges, and its
    declared derivative against autograd away from them (`constants.DECLARED_FORMS`: grid-checked, not proved); a
    perturbed declaration fails."""
    form = ACTIVATIONS[name].gaussian_form
    edges = [float(e) for e in getattr(form, "edges", ())]
    x = np.concatenate([np.linspace(-40, 40, 8001), *[[e - 1e-7, e + 1e-7] for e in edges]])
    _agrees([form(v) for v in x], _executed(name, x), x)
    smooth = x[np.all([np.abs(x - e) > 1e-6 for e in edges], axis=0)] if edges else x
    derivative, executed = np.array([form.derivative()(v) for v in smooth]), _autograd(name, smooth)
    # torch's hardsigmoid backward multiplies by float32 1/6: one positive factor, which no correlation sees
    factor = float(np.max(np.abs(executed))) / float(np.max(np.abs(derivative)))
    assert abs(factor - 1) < 1e-7
    _agrees(factor * derivative, executed, smooth)
    if isinstance(form, Piecewise):
        wrong = Piecewise(form.edges, form.polynomials[:-1] + ((*form.polynomials[-1], F(1, 1000)),))
        with pytest.raises(AssertionError):
            _agrees([wrong(v) for v in x], _executed(name, x), x)


def _grid():
    from tests.constant_references import grid
    return grid()


MOMENTS = _grid()[1]


def test_the_references_hold_the_generators_grid():
    """The JSON holds exactly the generator's grid (`constant_references.grid`): no entry missing or left over."""
    kernels, moments = _grid()
    assert sorted(REFERENCES["kernels"]) == sorted(f"{n} {w} {r!r} {rho!r}" for n, w, r, rho in kernels)
    assert sorted((n, k) for n, entries in REFERENCES["moments"].items() for k in entries) == \
        sorted((n, f"{w} {r!r}") for n, w, r in moments)


@pytest.mark.parametrize("name,which,r", MOMENTS)
def test_moment_enclosures_hold_the_independent_references(name, which, r):
    """E h(f(rZ)) of the declared form or derivative, h in (y, y^2, y^4, |y|): the enclosure overlaps the generator's
    40-digit value (`tests/constant_references.py`) and is read to within a float spacing (a mean: at the RMS)."""
    from tests.constant_references import enclosure_misses
    from tensor_engine.scalar_integrals import determined as reads
    form, bound = constants._form(name, which == "d")
    selectors = {"mean": gaussian_forms.MEAN, "square": gaussian_forms.SQUARE, "fourth": gaussian_forms.FOURTH,
                 "absolute": gaussian_forms.ABSOLUTE}
    references = REFERENCES["moments"][name][f"{which} {r!r}"]
    for kind, h in selectors.items():
        ball = moment(form, bound, r, h)
        scale = math.sqrt(float(references["square"])) if kind == "mean" else None
        assert enclosure_misses(ball, references[kind], 1e-38 * max(abs(float(references[kind])), scale or 0)) is None
        if math.isfinite(float(references[kind])):
            reads(ball, kind, scale)


@pytest.mark.parametrize("name,which,r", MOMENTS)
def test_moment_readers_against_the_independent_references(name, which, r):
    """Every moment reader (act_moment, act_rms, act_abs, act_kurtosis and the derivative's) is within one float
    spacing (`determined`) of the 40-digit references; a claim or a pair of slopes is its float formula's rounding
    (`rounded`); a value past the float range is refused."""
    with mp.workdps(40):
        m = {k: mp.mpf(v) for k, v in REFERENCES["moments"][name][f"{which} {r!r}"].items()}
    activation = ACTIVATIONS[name]
    if not m["fourth"] < mp.mpf(np.finfo(float).max):
        with pytest.raises(DerivationError, match="determines no finite float"):
            constants.act_moment(name, 4, r)
        return
    if which == "f":
        for p, kind in ((1, "mean"), (2, "square"), (4, "fourth")):
            determined(constants.act_moment(name, p, r), m[kind], float(mp.sqrt(m["square"])) if p == 1 else None)
        if activation.second_moment_claim is None:
            determined(constants.act_rms(name, r), mp.sqrt(m["square"]))
        else:       # r sqrt(second moment): a float(), a sqrt and a product
            rounded(constants.act_rms(name, r), mp.sqrt(m["square"]), 3)
        if activation.abs_mean_claim is None:
            determined(constants.act_abs(name, r), m["absolute"])
        else:
            rounded(constants.act_abs(name, r), m["absolute"], 4)
        determined(constants.act_kurtosis(name, r), m["fourth"] / m["square"] ** 2)
    elif activation.linear_halves is None:
        determined(constants.act_derivative_rms(name, r), mp.sqrt(m["square"]))
        determined(constants.act_derivative_abs(name, r), m["absolute"])
        determined(constants.act_derivative_kurtosis(name, r), m["fourth"] / m["square"] ** 2)


KERNELS = sorted(REFERENCES["kernels"])
# the grid's correlations the enclosure does not reach within `gaussian_forms.WORK`: refused by name (todo O17(c))
PAST_WORK = {"sqrt_softplus d 30.0 1e-08", "sqrt_softplus f 30.0 1e-08"}


@pytest.mark.parametrize("entry", KERNELS)
def test_correlations_against_the_independent_references(entry):
    """C(rho) of the activation or its derivative against the generator's reference (1-D mpmath at 40 digits, or a
    long-double product rule within its recorded error): within the float spacing at 1 (the map's range, absolute);
    a x + b |x|'s arc-cosine / arc-sine kernel, a float formula of 20 roundings (libm's counted twice) at most;
    C(1) = 1."""
    name, which, r, rho = entry.split()
    mapped = constants.act_corr_map(name, float(r), which == "d")
    if entry in PAST_WORK:
        with pytest.raises(DerivationError, match="work budget"):
            mapped(float(rho))
        return
    value, error = REFERENCES["kernels"][entry]
    with mp.workdps(40):
        rounding = math.ulp(1.0) if ACTIVATIONS[name].linear_halves is None else (1 + mp.mpf(2) ** -53) ** 20 - 1
        assert abs(mp.mpf(mapped(float(rho))) - mp.mpf(value)) <= rounding + float(error)
    assert mapped(1.0) == 1.0


# (name, a, b, k): the form a + b tanh(k x) (sigmoid = (1 + tanh(x / 2)) / 2)
SATURATED = [("tanh", 0, 1, 1), ("sigmoid", F(1, 2), F(1, 2), F(1, 2))]


@pytest.mark.parametrize("name,a,b,k", SATURATED)
@pytest.mark.parametrize("r", [1e12, 1e100, 1e300])
@pytest.mark.parametrize("rho", [-0.5, 0.1164181871718404, 0.9])
def test_saturated_correlations_against_the_arcsine_kernel(name, a, b, k, r, rho):
    """f = a + b T, T = tanh(k X) = sign + d, int |d| = 2 log 2 / k: E T(X) T(Y) is within 3 sup|E d| <= 6 log 2 phi(0)
    / (k r) of (2 / pi) asin rho and E T^2 within 2 phi(0) / (k r) of 1, so C(rho) = (a^2 + b^2 E T T') / (a^2 + b^2
    E T^2) lies in the interval these give; the engine's float within a spacing of it."""
    with mp.workdps(40):
        a, b, k = (mp.mpf(F(v).numerator) / F(v).denominator for v in (a, b, k))
        density = 1 / (k * mp.mpf(r) * mp.sqrt(2 * mp.pi))
        cross, near, square = 2 / mp.pi * mp.asin(rho), 6 * mp.log(2) * density, 2 * density
        ends = [(a * a + b * b * t) / (a * a + b * b * u) for t in (cross - near, cross + near) for u in (1 - square, 1)]
        value = mp.mpf(constants.act_corr(name, r, rho))
        assert min(ends) - mp.mpf(math.ulp(1.0)) <= value <= max(ends) + mp.mpf(math.ulp(1.0))


def _draws(r, rho):
    z = np.random.default_rng(0).standard_normal((2, MC_DRAWS))
    return r * z[0], r * (rho * z[0] + math.sqrt((1 - rho) * (1 + rho)) * z[1])


# exp at r = 3: e^{X + Y}'s own variance is e^{36 (1 + rho)}-heavy, so its sample standard error is itself unreliable
MONTE_CARLO = [(name, which, r, rho) for name in FORMED for which in "fd"
               for r, rho in ((0.3, -0.9), (1.0, -0.5), (1.0, 0.5), (1.0, 0.9), (3.0, 0.5))
               if not (name == "exp" and r == 3.0)]


@pytest.mark.parametrize("name,which,r,rho", MONTE_CARLO)
def test_correlations_against_monte_carlo(name, which, r, rho):
    """The ratio E f(X) f(Y) / E f(X)^2 of the executor (autograd for f') over 2e6 fixed-seed draws against C(rho),
    within MC_SIGMAS delta-method standard errors plus the pairwise sums' rounding (log2 N ulps)."""
    x, y = _draws(r, rho)
    f = _executed if which == "f" else _autograd
    fx = f(name, x)
    products, squares = fx * f(name, y), fx * fx
    ratio = float(np.mean(products)) / float(np.mean(squares))
    error = float(np.std(products - ratio * squares)) / float(np.mean(squares)) / math.sqrt(MC_DRAWS)
    predicted = constants.act_corr_map(name, r, which == "d")(rho)
    assert abs(ratio - predicted) <= MC_SIGMAS * error + math.log2(MC_DRAWS) * ULP, (predicted, ratio, error)

