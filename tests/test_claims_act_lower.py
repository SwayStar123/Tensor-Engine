"""Area ActLower: lower bounds and rational brackets for the Gaussian moments of the executed activations
(tensor_engine/claims/act_lower.py; Lean: formal/TensorEngine/Proofs/ActLower*).

No rule in rules.py computes from these claims: they are the attainment (lower-bound) side of the act rules'
upper-bound claims (`act_bounded_forward`, `act_backward`), whose `terms` they share, and the atoms of the coefficient
certificates. So there is no "claim drives the rule" monkeypatch test here; instead: (a) the claims carry the rules'
exponent readings (shared terms, and the act rules return exactly the claims' exponents); (b) the quadrature constants
of tensor_engine/constants.py lie inside every bracket; (c) the Python bracket checker mirrors Lean's
`ActLower.bracketOk` (on the same inputs, Lean's `decide` and Python agree); (d) numeric sanity of the moment-only
bounds and the derivative formulas (torch autograd of torch_ops.act).
"""
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

from tensor_engine.gaussian_quadrature import normal_nodes

from tensor_engine import Mono, constants, rules, torch_ops
from tensor_engine.claims import (ACT_BACKWARD, ACT_BACKWARD_LOWER, ACT_BOUNDED_FORWARD, ACT_GAUSSIAN_BRACKETS,
                                  ACT_GELU_BACKWARD_LOWER, ACT_GELU_LOWER, ACT_GELU_TANH_LOWER, ACT_HARDSWISH_LOWER,
                                  ACT_KERNEL_POS, ACT_RELU6_LOWER, ACT_SILU_LOWER, ACT_SIN_LOWER, ACT_TANH_LOWER)
from tensor_engine.claims.act_lower import LEAN_MOMENT, MOMENTS, bracket_ok, cdf_bracket, cdf_ok, gaussian_bracket
from tests.cached import cache
from tests.lean_runner import failure, lean_file, requires_lean
from tensor_engine.model_zoo.models import mlp

F = Fraction
X_SMALL = Mono.of(width=F(-1, 3))
G = Mono.of(width=F(-1, 2), depth=F(1, 5))
VARIANCES = ("0.01", "0.1", "0.25", "0.5", "1", "2", "4", "9", "16")


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _phi_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2.0)))


def _phi_pdf(x):
    return np.exp(-np.asarray(x) ** 2 / 2) / math.sqrt(2 * math.pi)


# E phi'(z)^2: the executed backward maps at dy = 1 (checked against torch autograd below)
DERIVATIVES = {
    "relu": lambda x: (x > 0).astype(float),
    "tanh": lambda x: 1.0 - np.tanh(x) ** 2,
    "sigmoid": lambda x: _sig(x) * (1.0 - _sig(x)),
    "silu": lambda x: _sig(x) * (1.0 + x * (1.0 - _sig(x))),
    "gelu": lambda x: _phi_cdf(x) + x * _phi_pdf(x),          # exact GELU: Phi + x phi
}


def _forward_moment(fn, v):
    return constants.act_rms(fn, math.sqrt(v)) ** 2


def _derivative_moment(fn, v):
    r = math.sqrt(v)
    d = DERIVATIVES[fn]
    return constants.gaussian_mean(lambda z: d(r * z) ** 2, feature=1.0 / r)


def _legacy_gauss_hermite_mean(f):
    """The 120-node Gauss-Hermite rule `constants.gaussian_mean` used before composite Gauss-Legendre replaced it: kept here
    to document the finding below (nodes ~0.29 apart in z at the centre, so a feature of width 1/r < 0.3 is lost)."""
    nodes, weights = normal_nodes(120)
    return float(np.dot(weights, f(nodes)))


# a dense trapezoid grid: accurate also at large variance, where 120-node Gauss-Hermite under-resolves the kinks of
# tanh / sigmoid at scale 1/sqrt(v) (see test_finding_gauss_hermite_is_inaccurate_at_large_input_scale)
_GRID = np.linspace(-12.0, 12.0, 400000)       # even: no node at the kink z = 0
_GRID_W = np.exp(-_GRID ** 2 / 2) / np.exp(-_GRID ** 2 / 2).sum()


def _grid_moment(f, v):
    with np.errstate(over="ignore"):
        return float((_GRID_W * f(math.sqrt(v) * _GRID) ** 2).sum())


def _grid_forward(fn, v):
    return _grid_moment(constants.ACTIVATIONS[fn], v)


def _grid_derivative(fn, v):
    return _grid_moment(DERIVATIVES[fn], v)


class _Ctx:
    """Minimal evaluation context for calling a forward rule directly (records the BOUNDED_INPUT requirement)."""
    channel = "shared"

    def __init__(self):
        self.required = []

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, expr, bound, why):
        self.required.append((expr, bound))

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _act(fn):
    return next(op for op in mlp(act=fn).ops if op.kind == "act" and op.attrs.get("fn") == fn)


# ----- (a) the readings are the rules' ------------------------------------------------------------------------------

def test_claims_share_the_rule_terms():
    assert ACT_TANH_LOWER.terms is ACT_BOUNDED_FORWARD.terms
    assert ACT_SILU_LOWER.terms is ACT_BOUNDED_FORWARD.terms
    assert ACT_BACKWARD_LOWER.terms is ACT_BACKWARD.terms
    assert ACT_GELU_LOWER.terms is ACT_BOUNDED_FORWARD.terms
    assert ACT_GELU_BACKWARD_LOWER.terms is ACT_BACKWARD.terms
    for claim in (ACT_RELU6_LOWER, ACT_GELU_TANH_LOWER, ACT_HARDSWISH_LOWER, ACT_SIN_LOWER):
        assert claim.terms is ACT_BOUNDED_FORWARD.terms
    assert ACT_GAUSSIAN_BRACKETS.terms == () and ACT_KERNEL_POS.terms == ()


@pytest.mark.parametrize("fn,claim", [("tanh", ACT_TANH_LOWER), ("silu", ACT_SILU_LOWER), ("gelu", ACT_GELU_LOWER),
                                      ("relu6", ACT_RELU6_LOWER), ("gelu_tanh", ACT_GELU_TANH_LOWER),
                                      ("hardswish", ACT_HARDSWISH_LOWER), ("sin", ACT_SIN_LOWER)])
def test_forward_rule_returns_the_attained_exponent(fn, claim):
    """rules.forward for a bounded activation returns exactly the exponent whose attainment the claim proves."""
    assert rules.forward(_act(fn), [X_SMALL], None, _Ctx()) == claim.exponent(x=X_SMALL)


@pytest.mark.parametrize("fn", ["relu", "tanh", "sigmoid", "silu"])
def test_backward_rule_returns_the_attained_exponent(fn):
    assert rules.backward(_act(fn), [X_SMALL], G, None, None, rules.Assumptions()) == ACT_BACKWARD_LOWER.exponent(g=G)


def test_gelu_backward_rule_returns_the_attained_exponent():
    assert (rules.backward(_act("gelu"), [X_SMALL], G, None, None, rules.Assumptions())
            == ACT_GELU_BACKWARD_LOWER.exponent(g=G))


def test_claim_constants():
    assert ACT_TANH_LOWER.value("min_coef") == F(1, 4)
    assert (ACT_SILU_LOWER.value("lower_coef"), ACT_SILU_LOWER.value("upper_coef")) == (F(1, 4), F(1, 2))
    assert ACT_BACKWARD_LOWER.value("relu_moment") == F(1, 2)
    # the scaling constants are below the Gaussian lower bounds at v = 1 (the weakest point for xi <= 0)
    assert ACT_BACKWARD_LOWER.value("tanh_coef") <= 1 / math.sqrt(5)
    assert ACT_BACKWARD_LOWER.value("sigmoid_coef") <= 1 / (16 * math.sqrt(2))
    assert ACT_BACKWARD_LOWER.value("silu_coef") == F(1, 8)
    assert (ACT_GELU_LOWER.value("lower_coef"), ACT_GELU_LOWER.value("upper_coef")) == (F(1, 4), F(1, 2))
    assert ACT_GELU_BACKWARD_LOWER.value("gelu_coef") == F(1, 4)


MOMENT_LOWER = [("relu6", ACT_RELU6_LOWER), ("sin", ACT_SIN_LOWER)]


@pytest.mark.parametrize("v", VARIANCES + ("100", "1e4"))
@pytest.mark.parametrize("fn,claim", MOMENT_LOWER)
def test_moment_lower_constants(fn, claim, v):
    """act_{relu6,sin}_lower: the minorant family l a v <= E phi^2 + l^2 b v^2 and E phi^2 <= hi v at every variance;
    the reading's constant is max over l in [0, 1] of l a - l^2 b, below the moment for v <= 1."""
    a, b, hi, lower = (claim.value(k) for k in ("linear_coef", "quartic_coef", "upper_coef", "lower_coef"))
    v = float(v)
    m = _grid_forward(fn, v)
    for l in np.linspace(0.0, 1.0, 11):
        assert l * float(a) * v <= m + l ** 2 * float(b) * v ** 2
    assert m <= float(hi) * v * (1 + 1e-12)      # relu6: equal up to P(z > 6) for small v, quadrature rounding only
    grid = [F(k, 1000) for k in range(1001)]
    assert lower == max(l * a - l * l * b for l in grid)
    if v <= 1:
        assert float(lower) * v <= m


PAIR_LOWER = [("silu", ACT_SILU_LOWER), ("gelu", ACT_GELU_LOWER), ("gelu_tanh", ACT_GELU_TANH_LOWER),
              ("hardswish", ACT_HARDSWISH_LOWER)]


def _symmetric_laws(scale):
    """(nodes, weights) of non-Gaussian symmetric laws: two points +-a, uniform on [-a, a], Laplace, and a Gaussian
    scale mixture (variance 0.1 a^2 or 10 a^2)."""
    u = np.linspace(-1.0, 1.0, 200001)
    laplace = np.linspace(-40.0, 40.0, 400001)
    yield np.array([-scale, scale]), np.full(2, 0.5)
    yield scale * u, np.full(u.size, 1.0 / u.size)
    yield scale * laplace, np.exp(-np.abs(laplace)) / np.exp(-np.abs(laplace)).sum()
    yield (np.concatenate([math.sqrt(0.1) * scale * _GRID, math.sqrt(10.0) * scale * _GRID]),
           np.concatenate([_GRID_W, _GRID_W]) / 2)


@pytest.mark.parametrize("scale", [0.01, 0.3, 1.0, 3.0, 30.0])
@pytest.mark.parametrize("fn,claim", PAIR_LOWER)
def test_pair_lower_on_symmetric_laws(fn, claim, scale):
    """The pairing claims hold on symmetric laws that are not Gaussian: lower m <= E phi(z)^2 <= upper m, m = E z^2."""
    lo, hi = float(claim.value("lower_coef")), float(claim.value("upper_coef"))
    for z, w in _symmetric_laws(scale):
        m = float(np.dot(w, z ** 2))
        moment = float(np.dot(w, constants.ACTIVATIONS[fn](z) ** 2))
        assert lo * m <= moment * (1 + 1e-9) and moment <= hi * m * (1 + 1e-9)


@pytest.mark.parametrize("fn", ["gelu_tanh", "hardswish"])
def test_pair_minorant(fn):
    """gelu_tanh / hardswish's derivation: z^2/2 <= phi(z)^2 + phi(-z)^2 <= z^2 on the executed numpy function."""
    z = np.linspace(-50.0, 50.0, 100001)
    pair = constants.ACTIVATIONS[fn](z) ** 2 + constants.ACTIVATIONS[fn](-z) ** 2
    assert np.all(z ** 2 / 2 <= pair * (1 + 1e-12)) and np.all(pair <= z ** 2 * (1 + 1e-12))


@pytest.mark.parametrize("v", VARIANCES)
def test_sin_closed_form(v):
    """sin's derivation (`ActLower.gauss_sin_sq`): E sin(z)^2 = (1 - e^(-2v))/2."""
    v = float(v)
    assert _grid_forward("sin", v) == pytest.approx((1 - math.exp(-2 * v)) / 2, rel=1e-9, abs=1e-12)


# ----- (b) quadrature constants lie inside the brackets -------------------------------------------------------------

@cache
def _bracket_and_moment(fn, v, kind, moment):
    lo, hi = gaussian_bracket(kind, v)
    return float(lo), float(hi), moment(fn, float(v))


@pytest.mark.parametrize("v", VARIANCES)
@pytest.mark.parametrize("fn", ["tanh", "silu", "sigmoid", "relu", "gelu"])
def test_quadrature_constants_lie_in_the_brackets(fn, v):
    vq = F(v)
    forward, derivative = MOMENTS[fn]
    if forward is not None:
        lo, hi, m = _bracket_and_moment(fn, vq, forward, _forward_moment)
        assert lo <= m <= hi, (fn, v, lo, m, hi)
    lo, hi, m = _bracket_and_moment(fn, vq, derivative, _derivative_moment)
    assert lo - 1e-12 <= m <= hi + 1e-12, (fn, v, lo, m, hi)


def test_unit_variance_brackets():
    """The unit-variance brackets quoted in the claim statement."""
    expected = {"tanh_sq": (0.25, 0.4227), "silu_sq": (0.25, 0.5), "sigmoid_sq": (0.2857, 0.2959),
                "relu_d": (0.5, 0.5), "tanh_d": (0.4472, 0.75), "sigmoid_d": (0.0441, 0.0536),
                "silu_d": (0.125, 2.25), "gelu_sq": (0.25, 0.5), "gelu_d": (0.25, 0.8125)}
    for kind, (lo, hi) in expected.items():
        blo, bhi = gaussian_bracket(kind, 1)
        assert float(blo) == pytest.approx(lo, abs=1e-4) and float(bhi) == pytest.approx(hi, abs=1e-4), kind


@pytest.mark.parametrize("box", [("0", "1"), ("0.25", "4"), ("1", "1.5"), ("0.5", "64")])
@pytest.mark.parametrize("kind", sorted(LEAN_MOMENT))
def test_box_brackets_hold_over_the_box(kind, box):
    a, b = F(box[0]), F(box[1])
    if kind == "relu_d" and a == 0:
        with pytest.raises(ValueError):
            gaussian_bracket(kind, a, b)
        assert not bracket_ok(kind, a, b, F(1, 2), F(1, 2))      # v = 0: relu'(0) = 0, the bracket is wrong
        return
    lo, hi = gaussian_bracket(kind, a, b)
    assert bracket_ok(kind, a, b, lo, hi)
    fn = next(f for f, ks in MOMENTS.items() if kind in ks)
    moment = _grid_forward if kind.endswith("_sq") else _grid_derivative
    for v in np.linspace(float(a), float(b), 9):
        if v == 0.0:
            continue
        assert float(lo) - 1e-12 <= moment(fn, v) <= float(hi) + 1e-12, (kind, v)


@pytest.mark.parametrize("kind", sorted(LEAN_MOMENT))
def test_bracket_check_rejects_a_tightened_enclosure(kind):
    """Negative control: raising the lower end or lowering the upper end by 0.1 fails the check."""
    a, b = F(1, 2), F(2)
    lo, hi = gaussian_bracket(kind, a, b)
    assert not bracket_ok(kind, a, b, lo + F(1, 10), hi)
    assert not bracket_ok(kind, a, b, lo, hi - F(1, 10))
    assert not bracket_ok(kind, b, a, lo, hi)                  # an empty box is not a box


# ----- (c) Python's bracket_ok is Lean's ActLower.bracketOk ---------------------------------------------------------

def _lean_rat(q: Fraction) -> str:
    q = Fraction(q)
    return f"({q.numerator} / {q.denominator} : ℚ)"


def _lean_bracket_examples():
    cases = []
    for kind in sorted(LEAN_MOMENT):
        for a, b in ((F(1, 4), F(4)), (F(1), F(1))):
            lo, hi = gaussian_bracket(kind, a, b)
            for dlo, dhi in ((0, 0), (F(1, 10), 0), (0, F(-1, 10)), (F(1, 10**6), 0), (0, F(-1, 10**6))):
                cases.append((kind, a, b, lo + dlo, hi + dhi))
    expected = [bracket_ok(*case) for case in cases]
    lines = []
    for (kind, a, b, lo, hi), accepted in zip(cases, expected):
        want = "true" if accepted else "false"
        lines.append(f"example : bracketOk .{LEAN_MOMENT[kind]} {_lean_rat(a)} {_lean_rat(b)} {_lean_rat(lo)} "
                     f"{_lean_rat(hi)} = {want} := by decide +kernel")
    return lines, expected


@pytest.fixture(scope="module")
def lean_bracket_checks():
    bracket_lines, bracket_expected = _lean_bracket_examples()
    cdf_lines, cdf_expected = _lean_cdf_examples()
    lines = ["import TensorEngine.Proofs.ActLower.Check", "import TensorEngine.Proofs.ActLower.CdfCheck",
             "open TensorEngine.ActLower", *bracket_lines, *cdf_lines]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "BracketAgree.lean"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        run = lean_file(path)
    return run, bracket_expected, cdf_expected


@requires_lean
def test_lean_bracket_check_agrees_with_python(lean_bracket_checks):
    """Lean's `ActLower.bracketOk` equals Python's `bracket_ok` on accepted and tightened enclosures."""
    run, expected, _ = lean_bracket_checks
    assert any(expected) and not all(expected)
    assert run.returncode == 0, failure(run)


# ----- (d) numeric sanity -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fn", ["relu", "tanh", "sigmoid", "silu", "gelu"])
def test_derivative_formulas_are_the_executed_backward(fn):
    """The phi' used for the quadrature above is torch autograd of torch_ops.act (the executed backward)."""
    x = torch.linspace(-6.0, 6.0, 241, dtype=torch.float64).requires_grad_(True)
    x = x[x.abs() > 1e-9].detach().requires_grad_(True)        # relu: away from the kink
    torch_ops.act(x, fn).sum().backward()
    assert np.allclose(x.grad.numpy(), DERIVATIVES[fn](x.detach().numpy()), atol=1e-12)


def test_moment_only_bounds_on_non_gaussian_laws():
    """act_tanh_lower (1), act_backward_lower (3) and act_silu_lower (2) on two-point and uniform laws (exact
    averages over the support / a fine grid)."""
    for c in (0.1, 0.5, 1.0, 2.0, 5.0):
        for xs in (np.array([-c, c]), np.linspace(-c, c, 4001)):
            m, M = np.mean(xs ** 2), np.mean(xs ** 4)
            assert m ** 2 <= (m + M) * np.mean(np.tanh(xs) ** 2) + 1e-15
            assert math.exp(-2 * m) <= np.mean((1 - np.tanh(xs) ** 2) ** 2) + 1e-15
            assert math.exp(-m / 2) / 16 <= np.mean((_sig(xs) * (1 - _sig(xs))) ** 2) + 1e-15
            for R in (0.5, 1.0, 3.0):
                silu = xs * _sig(xs)
                assert (m - M / R ** 2) / (1 + math.exp(R)) ** 2 <= np.mean(silu ** 2) + 1e-15
                gelu = xs * _phi_cdf(xs)                         # act_gelu_lower (2)
                assert (m - M / R ** 2) * _phi_cdf(-R) ** 2 <= np.mean(gelu ** 2) + 1e-15
    # the tanh bound is tight for a two-point law at small scale (the extremal law of the moment problem)
    c = 0.05
    m, M = c ** 2, c ** 4
    assert np.tanh(c) ** 2 == pytest.approx(m ** 2 / (m + M), rel=1e-3)


def test_kernel_lower_chain_stays_positive():
    """act_kernel_pos with explicit constants: iterating the certified lower bound of the tanh GP kernel
    (q_{l+1} >= sigma^2 q_l / (1 + 3 q_l), sigma = 1) keeps a positive rational lower bound at every depth, below the
    quadrature kernel."""
    q_lo, q = F(1), 1.0
    for _ in range(30):
        lo, _ = gaussian_bracket("tanh_sq", q_lo)
        q_lo, q = lo, _forward_moment("tanh", q)
        assert 0 < q_lo <= q


# ----- findings -------------------------------------------------------------------------------------------------------

def test_finding_gauss_hermite_was_inaccurate_at_large_input_scale_and_is_fixed():
    """FINDING (fixed by the composite Gauss-Legendre rule of constants.gaussian_mean): the 120-node Gauss-Hermite rule was
    inaccurate for E phi(r Z)^2 when r >~ 4: the integrand's kinks at scale 1/r fall between nodes. At r = 10 it gave
    E tanh(10 Z)^2 = 0.9536, ABOVE the proved upper bound 1 - 1/sqrt(201) = 0.9295 (true value 0.9205, dense grid), and
    E tanh'(10 Z)^2 = 0.0095 against the proved lower bound 1/sqrt(401) = 0.0499 (true 0.0531). The constants of unit scaling
    were not affected (they are evaluated at input_rms ~ 1, where the old rule was exact to ~1e-10)."""
    v = F(100)
    lo, hi = gaussian_bracket("tanh_sq", v)
    f = constants.ACTIVATIONS["tanh"]
    legacy = _legacy_gauss_hermite_mean(lambda z: f(10.0 * z) ** 2)
    assert legacy > float(hi)                                              # the old quadrature violated a theorem
    assert _forward_moment("tanh", 100.0) < float(hi)                      # the current one does not
    assert float(lo) <= _forward_moment("tanh", 100.0) <= float(hi)
    assert _forward_moment("tanh", 100.0) == pytest.approx(_grid_forward("tanh", 100.0), abs=2e-8)   # = the dense grid
    lo, hi = gaussian_bracket("tanh_d", v)
    d = DERIVATIVES["tanh"]
    assert _legacy_gauss_hermite_mean(lambda z: d(10.0 * z) ** 2) < float(lo)
    assert float(lo) <= _derivative_moment("tanh", 100.0) <= float(hi)
    assert _derivative_moment("tanh", 100.0) == pytest.approx(_grid_derivative("tanh", 100.0), abs=2e-8)


@pytest.mark.parametrize("fn", ["tanh", "sigmoid", "silu", "gelu"])
@pytest.mark.parametrize("variance", ["0.01", "1", "25", "100", "1e4", "1e6"])
def test_quadrature_constants_lie_in_the_brackets_at_every_scale(fn, variance):
    """The brackets of act_gaussian_brackets (and the v / 4 .. v / 2 ones of silu and gelu) hold for the quadrature constants
    at every variance, including the large ones where the old rule failed."""
    v = F(variance)
    for kind, moment in ((f"{fn}_sq", _forward_moment), (f"{fn}_d", _derivative_moment)):
        lo, hi, m = _bracket_and_moment(fn, v, kind, moment)
        assert lo * (1 - 1e-12) <= m <= hi * (1 + 1e-12), (kind, variance, m, lo, hi)


def test_finding_silu_forward_scale_needs_no_bounded_input():
    """FINDING: for a symmetric (e.g. Gaussian) input, E silu(z)^2 is in [v/4, v/2] at EVERY scale v (act_silu_lower),
    so the forward reading [x] of silu is attained (and exact up to 2) also for x > 0, unlike tanh (saturates). The
    rules still put silu (and gelu) in BOUNDED_INPUT, which is conservative for the forward scale (the requirement is
    still needed for the Lipschitz change reading, act_lipschitz, only through its constants)."""
    for v in (1e-4, 1.0, 1e2, 1e4):
        m = _grid_forward("silu", v)
        assert v / 4 <= m <= v / 2
    assert _grid_forward("tanh", 1e4) < 1.0                                  # tanh: Theta(1), not v


def test_gelu_lower_bounds_are_sharp_where_claimed():
    """act_gelu_backward_lower: E gelu'(z)^2 -> 1/4 as v -> 0 (gelu'(0) = 1/2), so the constant 1/4 cannot be raised;
    the derivative range [-1/4, 5/4] of act_gelu_exact contains the true range [-0.1289, 1.1289] (extrema at
    x = -+sqrt(2)), and gelu'(-x) = 1 - gelu'(x)."""
    assert _grid_derivative("gelu", 1e-6) == pytest.approx(0.25, abs=1e-5)
    x = np.linspace(-8.0, 8.0, 160001)
    d = DERIVATIVES["gelu"](x)
    assert -0.25 <= d.min() and d.max() <= 1.25
    assert d.max() == pytest.approx(1.1289, abs=1e-4) and d.min() == pytest.approx(-0.1289, abs=1e-4)
    assert np.allclose(DERIVATIVES["gelu"](-x), 1.0 - d, atol=1e-14)


# ----- normal_cdf_brackets: rational brackets of Phi -------------------------------------------------------------

def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@pytest.mark.parametrize("q", ["-4", "-2", "-0.5", "0", "0.3", "1", "2.5", "4"])
def test_cdf_brackets_contain_phi(q):
    lo, hi = cdf_bracket(q)
    assert float(lo) <= _phi(float(F(q))) <= float(hi) and hi - lo <= F(1, 10 ** 8)
    assert not cdf_ok(30, q, q, lo + F(1, 10 ** 7), hi) and not cdf_ok(30, q, q, lo, hi - F(1, 10 ** 7))
    # over a box: the ends' bounds (Phi increasing)
    lo, hi = cdf_bracket(F(q) - 1, F(q) + 1)
    assert float(lo) <= _phi(float(F(q)) - 1) and _phi(float(F(q)) + 1) <= float(hi)


def _lean_cdf_examples():
    cases = []
    for a, b in ((F(1), F(1)), (F(-2), F(-1, 2)), (F(0), F(3, 10))):
        lo, hi = cdf_bracket(a, b, m=12)
        for dlo, dhi in ((0, 0), (F(1, 10 ** 6), 0), (0, -F(1, 10 ** 6))):
            cases.append((a, b, lo + dlo, hi + dhi))
    expected = [cdf_ok(12, *case) for case in cases]
    lines = []
    for (a, b, lo, hi), accepted in zip(cases, expected):
        want = "true" if accepted else "false"
        lines.append(f"example : cdfOk 12 {_lean_rat(a)} {_lean_rat(b)} {_lean_rat(lo)} {_lean_rat(hi)} = {want} := "
                     "by decide +kernel")
    return lines, expected


@requires_lean
def test_lean_cdf_check_agrees_with_python(lean_bracket_checks):
    """Lean's `ActLower.cdfOk` equals Python's `cdf_ok` on accepted and tightened enclosures."""
    run, _, expected = lean_bracket_checks
    assert any(expected) and not all(expected)
    assert run.returncode == 0, failure(run)


@pytest.mark.parametrize("fn, claim, coef, tail", [("tanh", ACT_TANH_LOWER, "min_coef", 10.0),
                                                   ("sin", ACT_SIN_LOWER, "lower_coef", 2 * math.pi)])
def test_gaussian_forward_lower_bound_fails_for_a_heavy_tailed_input(fn, claim, coef, tail):
    """The claimed lower coefficient c (E phi(x)^2 >= c v, v = E x^2 = 1/2 <= 1) holds for a centred Gaussian, summed
    over the shipped torch op, and fails for x = +-tail with probability v / tail^2 (same v, mass off the origin where
    phi saturates or vanishes): the premise `Gaussian activation input` is not decoration."""
    v = 0.5
    bound = float(dict(claim.constants)[coef]) * v
    nodes, weights = normal_nodes(160)
    gaussian = (torch.from_numpy(weights) * torch_ops.act(math.sqrt(v) * torch.from_numpy(nodes), fn) ** 2).sum()
    assert gaussian >= bound, (fn, gaussian.item(), bound)
    p = v / tail ** 2
    heavy = p * torch_ops.act(torch.tensor(tail, dtype=torch.float64), fn) ** 2
    assert heavy < bound / 10, (fn, heavy.item(), bound)
