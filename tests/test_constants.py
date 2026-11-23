"""Unit-scaling constants from the assumed input distribution, and the init RMS / correlation pass."""
from tensor_engine.primitives.attend import attend_out
from tensor_engine.primitives.keymask import Visibility

import math
import numpy as np
import pytest
import mpmath as mp
import torch

from tensor_engine.gaussian_quadrature import normal_nodes

from tensor_engine import constants, derive_for, parameterize
from tensor_engine.constants import act_corr, act_rms
from tensor_engine.errors import DerivationError
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.activations import ACTIVATIONS, resolve

from tensor_engine.model_zoo.models import deep_transformer
from tests.cached import cache


pytestmark = pytest.mark.usefixtures("one_thread")


def test_attention_math_is_owned_by_its_primitives():
    from tensor_engine import torch_ops

    for module in (constants, torch_ops):
        assert not any("attend" in name or "softmax" in name for name in vars(module))


def test_attention_prediction_does_not_cache_softmax_draws(monkeypatch):
    import weakref

    from tensor_engine.primitives import softmax
    from tensor_engine.primitives.attend import attend_moments

    draws = softmax.softmax_draws
    retained = []

    def track_draws(*args):
        weights = draws(*args)
        retained.append(weakref.ref(weights))
        return weights

    softmax.row_moments.cache_clear()
    attend_moments.cache_clear()
    monkeypatch.setattr(softmax, "softmax_draws", track_draws)
    try:
        energy, overlap, _ = attend_moments(16, 16, 1.0, Visibility("causal"))
        assert len(retained) == 16                          # one row composition per visible-key count
        assert all(weights() is None for weights in retained)
        assert softmax.row_moments.cache_info().currsize == 16
        repeated_energy, repeated_overlap, _ = attend_moments(16, 16, 1.0, Visibility("causal"))
        np.testing.assert_array_equal(repeated_energy, energy)
        np.testing.assert_array_equal(repeated_overlap, overlap)
        assert len(retained) == 16
    finally:
        softmax.row_moments.cache_clear()
        attend_moments.cache_clear()


def test_activation_constants_match_closed_forms():
    assert abs(act_rms("relu") - 1 / math.sqrt(2)) < 1e-6
    assert abs(act_rms("identity", 3.0) - 3.0) < 1e-9
    assert abs(act_corr("identity", 1.0, 0.3) - 0.3) < 1e-9
    # relu's arc-cosine kernel at rho = 0: E[relu(x) relu(y)] / E[relu^2] = (1/(2 pi)) / (1/2)
    assert abs(act_corr("relu", 1.0, 0.0) - 1 / math.pi) < 1e-4
    # a non-zero mean creates correlation between independent positions: silu's (E silu)^2 / E silu^2
    z = np.random.default_rng(0).standard_normal(2_000_000)
    silu = z / (1 + np.exp(-z))
    assert abs(act_corr("silu", 1.0, 0.0) - silu.mean() ** 2 / (silu ** 2).mean()) < 2e-3
    # sin: E sin(s z)^2 = (1 - exp(-2 s^2)) / 2; E sin(x) sin(y) = exp(-s^2) sinh(rho s^2) for correlated inputs
    for s in (0.5, 1.0, 2.0):
        assert abs(act_rms("sin", s) - math.sqrt((1 - math.exp(-2 * s * s)) / 2)) < 1e-6
        ms = (1 - math.exp(-2 * s * s)) / 2
        assert abs(act_corr("sin", s, 0.5) - math.exp(-s * s) * math.sinh(0.5 * s * s) / ms) < 1e-4


def test_hardsigmoid_zero_and_piecewise_activation_moments():
    assert act_rms("hardsigmoid", 0.0) == 0.5
    from scipy.integrate import quad
    for fn, r in (("hardswish", 1.3), ("relu6", 3.7)):
        f = ACTIVATIONS[fn].numpy
        moment = quad(lambda z: float(f(r * z)) ** 2 * math.exp(-z * z / 2) / math.sqrt(2 * math.pi),
                      -12, 12, points=[x / r for x in ACTIVATIONS[fn].breakpoints],
                      epsabs=1e-14, epsrel=1e-14)[0]
        assert act_rms(fn, r) == pytest.approx(math.sqrt(moment), abs=2e-14)


@pytest.mark.parametrize("fn", ACTIVATIONS)
def test_zero_input_derivative_constants_match_executed_autograd(fn):
    if ACTIVATIONS[fn].floored:         # sqrt: no Gaussian-input constant (its input is floored, not Gaussian)
        with pytest.raises(DerivationError, match="no Gaussian-input constant"):
            constants.act_derivative_rms(fn, 0.0)
        return
    x = torch.zeros((), dtype=torch.float64, requires_grad=True)
    (derivative,) = torch.autograd.grad(resolve(ACTIVATIONS[fn].torch)(x), x)
    expected = abs(derivative.item())
    assert constants.act_derivative_rms(fn, 0.0) == pytest.approx(expected)
    assert constants.act_derivative_abs(fn, 0.0) == pytest.approx(expected)


# ----- gaussian_mean / act_rms: composite Gauss-Legendre, accurate at every input scale -------------------------------

ACTIVATIONS_BY_QUADRATURE = ("tanh", "sigmoid", "silu", "gelu", "sin")


def _legacy_act_rms(fn, input_rms):
    """The 120-node Gauss-Hermite act_rms that composite Gauss-Legendre replaced (kept to compare)."""
    nodes, weights = normal_nodes(120)
    return math.sqrt(float(np.dot(weights, ACTIVATIONS[fn].numpy(input_rms * nodes) ** 2)))


@cache
def _mpmath_act_moment(fn, p, r, tail=12):
    """E fn(r Z)^p at 30 digits (mpmath tanh-sinh quadrature, breakpoints every min(1, 1/r) in z, 0 among them)."""
    f = {"relu": lambda x: max(x, 0), "tanh": mp.tanh, "sigmoid": lambda x: 1 / (1 + mp.exp(-x)),
         "silu": lambda x: x / (1 + mp.exp(-x)), "gelu": lambda x: x * (1 + mp.erf(x / mp.sqrt(2))) / 2,
         "sin": mp.sin}[fn]
    with mp.workdps(30):     # mpmath's precision is process-global: don't leave it changed for other modules
        r = mp.mpf(r)
        n = 2 * int(mp.ceil(tail * max(1, r)))
        points = [-tail + 2 * tail * mp.mpf(k) / n for k in range(n + 1)]
        return float(mp.quad(lambda z: f(r * z) ** p * mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi), points))


@pytest.mark.parametrize("fn", ACTIVATIONS_BY_QUADRATURE)
@pytest.mark.parametrize("r", [0.01, 0.3, 1.0, 4.0, 10.0])
def test_act_rms_matches_a_high_precision_reference_at_every_scale(fn, r):
    """Error bound of `gaussian_mean` (relative ~1e-16 here, asserted 1e-13): against mpmath at 30 digits, from a tiny input
    scale to one where the activation is a step (r = 10: tanh(10 z) is within 1e-8 of sign(z) beyond |z| = 1.3)."""
    assert constants.act_rms(fn, r) == pytest.approx(math.sqrt(_mpmath_act_moment(fn, 2, r)), rel=1e-13)


@pytest.mark.parametrize("fn", ["relu", "tanh", "sigmoid", "silu", "gelu"])    # the activations with a Lipschitz claim
@pytest.mark.parametrize("p", [2, 4])
@pytest.mark.parametrize("r", [0.01, 0.3, 1.0, 4.0])
def test_act_moment_matches_a_high_precision_reference(fn, p, r):
    """`act_moment` (the second and fourth moments `min_width` encloses) against mpmath at 30 digits."""
    assert constants.act_moment(fn, p, r) == pytest.approx(_mpmath_act_moment(fn, p, r), rel=1e-13)
    assert constants.act_moment(fn, p, 0.0) == float(ACTIVATIONS[fn].numpy(np.array(0.0))) ** p


@pytest.mark.parametrize("fn", ["tanh", "sigmoid", "silu", "gelu"])
@pytest.mark.parametrize("r", [100.0, 1000.0])
def test_act_rms_matches_adaptive_quadrature_at_large_scale(fn, r):
    """r = 100 and 1000: scipy's adaptive QUADPACK with a breakpoint every 1/r (the same integral, different algorithm)."""
    from scipy.integrate import quad
    f = ACTIVATIONS[fn].numpy
    n = int(24 * r)
    points = [-12 + 24 * k / n for k in range(1, n)]
    with np.errstate(over="ignore"):
        value, _ = quad(lambda z: float(f(r * z)) ** 2 * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), -12, 12,
                        points=points, limit=2 * n + 10, epsabs=0, epsrel=1e-13)
    assert constants.act_rms(fn, r) == pytest.approx(math.sqrt(value), rel=1e-11)


def test_act_rms_sin_has_a_closed_form_at_every_scale():
    for r in (0.5, 3.0, 50.0, 800.0):
        assert constants.act_rms("sin", r) == pytest.approx(math.sqrt((1 - math.exp(-2 * r * r)) / 2), rel=1e-13)


def test_act_corr_matches_independent_adaptive_quadrature_at_large_scale():
    """An adaptive, nested QUADPACK calculation checks the 2-D panel rule by a different quadrature algorithm."""
    from scipy.integrate import quad
    r, rho = 10.0, 0.37
    conditional = math.sqrt(1 - rho ** 2)
    density = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)  # noqa: E731

    def outer(z):
        inner = quad(lambda q: math.tanh(r * (rho * z + conditional * q)) * density(q), -10, 10,
                     epsabs=2e-12, epsrel=2e-12, limit=300)[0]
        return math.tanh(r * z) * inner * density(z)

    cross = quad(outer, -10, 10, points=[0], epsabs=2e-12, epsrel=2e-12, limit=300)[0]
    second = quad(lambda z: math.tanh(r * z) ** 2 * density(z), -10, 10, points=[0],
                  epsabs=2e-13, epsrel=2e-13, limit=300)[0]
    assert constants.act_corr("tanh", r, rho) == pytest.approx(cross / second, rel=2e-13)


@pytest.mark.parametrize("derivative", [False, True])
@pytest.mark.parametrize("rho", [-0.99, 0.99])
def test_act_corr_map_matches_independent_reference_at_large_scale_near_endpoints(derivative, rho):
    """The coefficient-path map uses the scalar rule for values and the same quadrature for derivatives."""
    from scipy.integrate import quad

    r = 10.0
    conditional = math.sqrt(1 - rho ** 2)
    density = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)  # noqa: E731
    g = (lambda x: 1 - math.tanh(x) ** 2) if derivative else math.tanh

    def outer(z):
        point = -rho * z / conditional
        inner = quad(
            lambda q: g(r * (rho * z + conditional * q)) * density(q),
            -10,
            10,
            points=[point] if -10 < point < 10 else None,
            epsabs=2e-11,
            epsrel=2e-11,
            limit=300,
        )[0]
        return g(r * z) * inner * density(z)

    cross = quad(outer, -10, 10, points=[0], epsabs=2e-11, epsrel=2e-11, limit=300)[0]
    second = quad(lambda z: g(r * z) ** 2 * density(z), -10, 10, points=[0],
                  epsabs=2e-12, epsrel=2e-12, limit=300)[0]
    actual = constants.act_corr_map("tanh", r, derivative=derivative)(rho)
    assert actual == pytest.approx(cross / second, rel=2e-9, abs=2e-12)


def test_act_corr_map_preserves_correlation_array_shape_and_exact_input_rms():
    rho = np.array([[-0.99, 0.0], [0.99, 1.0]])
    actual = constants.act_corr_map("tanh", 10.0004)(rho)
    expected = np.array([[constants.act_corr("tanh", 10.0004, value) for value in row] for row in rho])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("r", [100.0, 1000.0])
@pytest.mark.parametrize("rho", [-0.999999, -0.99, -0.5, 0.0, 0.5, 0.99, 0.999999])
def test_large_scale_relu_correlation_matches_arc_cosine_kernel(r, rho):
    angle = math.acos(-rho)
    expected = (math.sin(angle) - angle * math.cos(angle)) / math.pi
    actual = constants.act_corr("relu", r, rho)
    assert actual > 0
    assert actual == pytest.approx(expected, rel=1e-7, abs=1e-15)


@pytest.mark.parametrize(
    ("r", "negative_endpoint", "interior", "positive_endpoint"),
    [
        (1.0, 0.9936451660342445, 0.8284767954995664, 0.9936451660342445),
        (10.0, 0.6368825670614375, 0.13692548672518448, 0.6368825670614375),
        (100.0, 0.08449408963143777, 0.013818473502359927, 0.08449408963143777),
        (1000.0, 0.008483731280530244, 0.0013819753052014606, 0.008483731280530244),
    ],
)
def test_tanh_derivative_correlation_matches_independent_scaled_reference(
    r, negative_endpoint, interior, positive_endpoint
):
    """References use nested SciPy integration of the exact derivative sech(x)^2 in activation coordinates."""
    mapped = constants.act_corr_map("tanh", r, derivative=True)
    actual = [mapped(rho) for rho in (-0.99, 0.5, 0.99)]
    expected = [negative_endpoint, interior, positive_endpoint]
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-12)


@pytest.mark.parametrize(
    ("r", "negative_endpoint", "interior", "positive_endpoint"),
    [
        (1.0, -0.9882595644006307, 0.4725513993752428, 0.9882595644006307),
        (10.0, -0.9552877542898127, 0.3588634431669640, 0.9552877542898127),
        (100.0, -0.9168416794615132, 0.3359837593832942, 0.9168416794615132),
        (1000.0, -0.9106160644278767, 0.3335992045791827, 0.9106160644278767),
    ],
)
def test_tanh_value_correlation_matches_independent_scaled_reference(
    r, negative_endpoint, interior, positive_endpoint
):
    """References use nested SciPy integration in activation coordinates."""
    mapped = constants.act_corr_map("tanh", r)
    actual = [mapped(rho) for rho in (-0.99, 0.5, 0.99)]
    expected = [negative_endpoint, interior, positive_endpoint]
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-12)


@pytest.mark.parametrize("fn", ACTIVATIONS_BY_QUADRATURE)
@pytest.mark.parametrize("r", [0.3, 10.0, 100.0])
def test_act_corr_at_zero_correlation_is_the_one_dimensional_rule(fn, r):
    f = ACTIVATIONS[fn].numpy
    breaks = tuple(x / r for x in ACTIVATIONS[fn].breakpoints)
    mean = constants.gaussian_mean(lambda z: f(r * z), feature=1 / r, breaks=breaks)
    expected = mean ** 2 / constants.act_rms(fn, r) ** 2
    assert constants.act_corr(fn, r, 0.0) == pytest.approx(expected, abs=2e-15)


def test_the_legacy_rule_was_wrong_beyond_a_few_and_the_new_one_is_not():
    """tanh at r = 10: Gauss-Hermite with 120 nodes was off by 1.7e-2 (relative 1.8%); the composite rule is exact."""
    reference = math.sqrt(_mpmath_act_moment("tanh", 2, 10.0))
    assert abs(_legacy_act_rms("tanh", 10.0) - reference) > 1e-2
    assert abs(constants.act_rms("tanh", 10.0) - reference) < 1e-13
    # sin at r = 10: the legacy rule returned 0.757 for a quantity that is 1 / sqrt(2) = 0.7071 to 1e-9
    assert abs(_legacy_act_rms("sin", 10.0) - 0.5 ** 0.5) > 0.04
    assert abs(constants.act_rms("sin", 10.0) - 0.5 ** 0.5) < 1e-13


@pytest.mark.parametrize("fn", ACTIVATIONS_BY_QUADRATURE)
def test_unit_scaling_constants_at_unit_input_rms_do_not_change(fn):
    """Unit scaling evaluates act_rms at input_rms ~ 1. There the legacy rule was accurate to ~1e-10: the new constants
    agree with it to 1e-10 (and with the reference to 1e-13), so no derived constant changes."""
    for r in (1.0, 0.9, 1.1):
        assert abs(constants.act_rms(fn, r) - _legacy_act_rms(fn, r)) < 1e-10, (fn, r)


def test_kinks_are_resolved_by_declared_breaks():
    """f(z) = |z - c|: E f = c (2 Phi(c) - 1) + 2 phi(c). A kink away from 0 is a panel boundary when declared (``breaks``)
    and then exact; undeclared it costs accuracy, and the a-posteriori estimate (``error=True``) says so."""
    c = 0.7
    exact = c * math.erf(c / math.sqrt(2)) + 2 * math.exp(-c * c / 2) / math.sqrt(2 * math.pi)
    f = lambda z: np.abs(z - c)         # noqa: E731
    with_break, estimate = constants.gaussian_mean(f, breaks=(c,), error=True)
    assert abs(with_break - exact) < 1e-14 and estimate < 1e-14
    without, estimate = constants.gaussian_mean(f, error=True)
    assert 1e-12 < abs(without - exact) < 1e-3
    assert estimate > 0.1 * abs(without - exact)


def test_error_estimate_is_tiny_for_smooth_integrands():
    f = ACTIVATIONS["tanh"].numpy
    for r in (0.1, 1.0, 30.0):
        value, estimate = constants.gaussian_mean(lambda z: f(r * z) ** 2, feature=1.0 / r, error=True)
        assert estimate < 1e-13 * max(1.0, value)


def test_gaussian_mean_moments():
    """E z^2 = 1, E z^4 = 3, E cos(z) = exp(-1/2): polynomial and oscillatory checks of the weights and the tail."""
    assert constants.gaussian_mean(lambda z: z ** 2) == pytest.approx(1.0, rel=1e-14)
    assert constants.gaussian_mean(lambda z: z ** 4) == pytest.approx(3.0, rel=1e-14)
    assert constants.gaussian_mean(lambda z: np.cos(z)) == pytest.approx(math.exp(-0.5), rel=1e-14)
    with pytest.raises(ValueError):
        constants.gaussian_mean(lambda z: z, feature=0.0)


def test_attention_output_scale_and_correlation():
    causal = Visibility("causal")
    rms, rho = attend_out(1, 1, 1.0, 2.0, 0.0, causal)
    assert rms == 2.0 and rho == 1.0                       # a single key: the value itself
    rms, rho = attend_out(64, 64, 1.0, 1.0, 1.0, causal)
    assert abs(rms - 1.0) < 1e-9 and abs(rho - 1.0) < 1e-9  # identical values: averaging changes nothing
    rms, rho = attend_out(64, 64, 1.0, 1.0, 0.0, causal)
    assert rms < 0.5 and 0 < rho < 1                        # independent values: shrinks, and correlates


def test_unmasked_attention_averages_every_key():
    # uniform weights (zero scores) over all T keys: RMS 1/sqrt(T), and every query's output is the same
    rms, rho = attend_out(16, 16, 0.0, 1.0, 0.0, Visibility("none"))
    assert abs(rms - 0.25) < 1e-12 and abs(rho - 1.0) < 1e-12
    # with random scores, every query sees the same number of keys, unlike the causal mask
    causal, unmasked = (attend_out(16, 16, 1.0, 1.0, 0.0, Visibility(mask)) for mask in ("causal", "none"))
    assert unmasked[0] < causal[0]


def model(preset: str, unit_constants: bool, init_law: str = "gaussian"):
    geometry = PRESETS[preset]
    graph = deep_transformer(stream=geometry.stream, modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    base = {"vocab": 256, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 172}
    torch.manual_seed(0)
    return GraphModel(graph, d, rules, Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}),
                      unit=geometry.unit, seq_len=63 if unit_constants else None, init_law=init_law)


# Under orthogonal init the Gaussian pre-activation law of these constants is its large-width limit (`init_law`)
@pytest.mark.parametrize("init_law", ["gaussian", "orthogonal"])
def test_init_rms_pass_predicts_a_modern_transformer(init_law):
    m = model("mup", False, init_law)
    tokens = torch.randint(0, 256, (8, 64))
    with torch.no_grad():
        _, rec = m(tokens, record=True)
    predicted = m.predicted_rms(64)
    for name in ("W_q", "gate", "act", "attn", "res_attn", "res_mlp", "unembed"):
        for layer, t in enumerate(rec[name]):
            measured = t.pow(2).mean().sqrt().item()
            assert abs(measured / predicted[name][layer] - 1) < 0.12, (name, layer, measured, predicted[name][layer])


@pytest.mark.parametrize("init_law", ["gaussian", "orthogonal"])
def test_unit_scaling_constants_make_every_tensor_unit(init_law):
    m = model("unit", True, init_law)
    tokens = torch.randint(0, 256, (8, 64))
    with torch.no_grad():
        _, rec = m(tokens, record=True)
    for name in ("W_q", "gate", "act", "attn", "W_o", "W_down"):
        for t in rec[name]:
            assert abs(t.pow(2).mean().sqrt().item() - 1) < 0.12, name


def test_act_corr_large_nonzero_correlation_has_bounded_working_state(monkeypatch):
    """Large input scale uses adaptive scalar evaluations, not an RMS-sized Cartesian array."""
    from dataclasses import replace

    original = ACTIVATIONS["tanh"]
    calls = 0
    largest = 0

    def observed(x):
        nonlocal calls, largest
        values = np.asarray(x)
        calls += values.size
        largest = max(largest, values.size)
        return original.numpy(x)

    monkeypatch.setitem(ACTIVATIONS, "observed_tanh", replace(original, numpy=observed))
    rho = 0.37
    actual = constants.act_corr("observed_tanh", 1000.0, rho)
    limiting_value = 2 / math.pi * math.asin(rho)
    assert actual == pytest.approx(limiting_value, abs=3e-4)
    assert largest <= constants.GL_ORDER * 4096
    assert calls < 1_200_000


@pytest.mark.parametrize("covariance", [
    [[3.0]],
    [[2.0, 0.5], [0.5, 1.0]],
    [[1.0, 1.0], [1.0, 1.0]],  # singular
    [[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]],
])
def test_gaussian_mean_vector_matches_isserlis(covariance):
    """E U_a U_b = S_ab and E U_a² U_b² = S_aa S_bb + 2 S_ab² (Isserlis), including singular S."""
    s = np.asarray(covariance)
    k = len(s)
    for a in range(k):
        for b in range(k):
            assert constants.gaussian_mean_vector(lambda u: u[..., a] * u[..., b], s) == pytest.approx(
                s[a, b], abs=1e-12)
            assert constants.gaussian_mean_vector(lambda u: u[..., a] ** 2 * u[..., b] ** 2, s) == pytest.approx(
                s[a, a] * s[b, b] + 2 * s[a, b] ** 2, rel=1e-12)


def test_gaussian_mean_vector_rejects_a_non_psd_covariance():
    with pytest.raises(ValueError, match="positive semidefinite"):
        constants.gaussian_mean_vector(lambda u: u[..., 0], [[1.0, 2.0], [2.0, 1.0]])


def test_act_corr_memo_hits_equal_fresh_values_and_every_keyed_input_misses(monkeypatch):
    """`constants._CORRELATIONS`: a repeated reading returns the fresh value without integrating again; a change of any
    input it reads (activation, derivative, input RMS, correlation, the executed function, its breakpoints, a
    quadrature constant) integrates again."""
    from dataclasses import replace

    monkeypatch.setattr(constants, "_CORRELATIONS", {})
    computed = []
    correlation = constants._act_corr_value
    monkeypatch.setattr(constants, "_act_corr_value", lambda *a: computed.append(a) or correlation(*a))

    declared = ACTIVATIONS["gelu"]
    monkeypatch.setitem(ACTIVATIONS, "memo_gelu", declared)

    def reading(fn="memo_gelu", r=1.3, rho=0.4, derivative=False):
        return constants.act_corr_map(fn, r, derivative)(rho)

    fresh = {derivative: reading(derivative=derivative) for derivative in (False, True)}
    assert len(computed) == 2
    for derivative, value in fresh.items():
        assert reading(derivative=derivative) == value
    assert len(computed) == 2
    monkeypatch.setattr(constants, "_CORRELATIONS", {})
    assert {derivative: reading(derivative=derivative) for derivative in (False, True)} == fresh

    def misses(**changed):
        before = len(computed)
        reading(**changed)
        reading(derivative=True, **changed)
        return len(computed) == before + 2

    assert misses(fn="tanh") and misses(r=0.7) and misses(rho=-0.2)
    for changed in (replace(declared, numpy=lambda x: 2 * declared.numpy(x)), replace(declared, breakpoints=(0.5,))):
        with monkeypatch.context() as patched:
            del ACTIVATIONS["memo_gelu"]
            patched.setitem(ACTIVATIONS, "memo_gelu", changed)
            assert misses()
        ACTIVATIONS["memo_gelu"] = declared
        assert misses()
        assert not misses()
    for name, value in (("PANEL", constants.PANEL / 2), ("TAIL", constants.TAIL + 1),
                        ("GL_ORDER", constants.GL_ORDER + 1), ("_GL_NODES", constants._GL_NODES.copy()),
                        ("_GL_WEIGHTS", constants._GL_WEIGHTS.copy())):
        with monkeypatch.context() as patched:
            patched.setattr(constants, name, value)
            assert misses(), name
    assert not misses()

    declared = ACTIVATIONS["abs"]
    with monkeypatch.context() as patched:
        patched.setitem(ACTIVATIONS, "memo_abs", declared)
        exact = act_corr("memo_abs", 1.3, 0.4)
    before = len(computed)
    monkeypatch.setitem(ACTIVATIONS, "memo_abs", replace(declared, second_moment_claim=None))
    assert act_corr("memo_abs", 1.3, 0.4) == pytest.approx(exact)
    assert len(computed) == before + 1


@pytest.mark.parametrize("reader", [
    lambda name: lambda rho: act_corr(name, 1.0, rho),
    lambda name: constants.act_corr_map(name, 1.0),
    lambda name: constants.act_corr_map(name, 1.0, derivative=True),
])
def test_user_activation_correlation_logs_its_binding_on_cache_hits(monkeypatch, reader):
    from tensor_engine.activations import USER_ACTIVATION_BINDING
    from tensor_engine.claims.core import claims_computed, regimes_read

    monkeypatch.setitem(ACTIVATIONS, "abs_alias", ACTIVATIONS["abs"])
    monkeypatch.setattr(constants, "_CORRELATIONS", {})
    correlate = reader("abs_alias")
    with claims_computed() as credit, regimes_read(None) as cold:
        value = correlate(0.0)
    assert not credit
    assert cold and set(cold) == {(None, USER_ACTIVATION_BINDING)}

    def miss(*args):
        pytest.fail("warm correlation cache recomputed the value")

    monkeypatch.setattr(constants, "_act_corr_value", miss)
    with claims_computed() as credit, regimes_read(None) as warm:
        assert correlate(0.0) == value
    assert not credit
    assert warm == cold


def test_activation_correlation_refuses_a_stale_map_and_recomputes_after_registration():
    from dataclasses import replace

    from tensor_engine.activations import Activation, USER_ACTIVATION_BINDING
    from tensor_engine.claims.core import regimes_read
    from tensor_engine.errors import DerivationError

    b = 0.0

    def shifted(x):
        return x + b

    name = "memo_shifted"
    entry = Activation("bounded_input", shifted, shifted, lipschitz=1.0, magnitude=(0.0, 1.0, None))
    ACTIVATIONS[name] = entry
    try:
        old_map = constants.act_corr_map(name, 1.0)
        with regimes_read(None) as before:
            assert act_corr(name, 1.0, 0.0) == pytest.approx(0.0)
        del ACTIVATIONS[name]
        b = 1.0
        ACTIVATIONS[name] = replace(entry, zero_at_zero=False, magnitude=(1.0, 1.0, None))
        with pytest.raises(DerivationError, match="changed after graph construction"):
            old_map(0.0)
        with regimes_read(None) as after:
            assert act_corr(name, 1.0, 0.0) == pytest.approx(0.5)
        assert before == after == [(None, USER_ACTIVATION_BINDING)]
    finally:
        del ACTIVATIONS[name]
