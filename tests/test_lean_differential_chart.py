"""One real scalar program, interpreted by torch and by the native chart query."""
from fractions import Fraction
from types import SimpleNamespace

import torch

from tensor_engine import core
from tensor_engine.defn.run import interpret
from tensor_engine.defn.term import B, Const, Defn, Input, co
from tests.lean_runner import TOL

X = Input((B,), 0)


def q(value):
    return Const((), value)


def test_chart_exponents():
    x = X
    sine = co("sin", x)
    cube = co("pow", x, q(3))
    gate = co("sigmoid", x)
    denominator = co("add", q(1), co("abs", x))
    inner = co("mul", q(0.79788), co("add", x, co("mul", q(0.044715), cube)))
    approx = co("mul", co("mul", q(0.5), x), co("add", q(1), co("tanh", inner)))
    s = Fraction(2, 3)
    for expr, scale, degree, signs in [
        (co("mul", x, gate), s, 1, (True, False)),  # gate tends to 1 on +, 0 on −
        (co("div", x, denominator), s, 0, (True, True)),  # tends to ±1
        (co("add", x, sine), s, 1, (True, True)),  # bounded perturbation of x
        (co("add", x, sine), -s, 1, (True, True)),  # 2x + O(x³)
        (co("sub", x, sine), -s, 3, (True, True)),  # x³/6 + O(x⁵)
        (co("sub", co("relu", x), co("relu", co("neg", x))), -s, 1, (True, True)),  # x
        (approx, s, 1, (True, False)),  # cubic drives tanh to ±1, only + has a linear term
        (co("tanh", co("silu", x)), s, 0, (True, False)),  # saturates on + only
        (co("sigmoid", sine), s, 0, (True, True)),  # range inside [σ(-1),σ(1)]
        (co("pow", co("sq", x), q(0.5)), s, 1, (True, True)),  # |x|
        (co("sqrt", co("mul", x, x)), -s, 1, (True, True)),  # same at zero
        (co("mul", co("reciprocal", denominator), x), s, 0, (True, True)),  # ±1 again
        (co("gelu", x), s, 1, (True, False)),  # ReLU + O(1)
        (co("softplus", x), s, 1, (True, False)),  # ReLU + O(1)
        (co("gelu", x), -s, 1, (True, True)),  # Φ(0)x = x/2 to first order
        (co("softplus", x), -s, 0, (True, True)),  # log 2 at zero
        (co("cos", x), -s, 0, (True, True)),  # tends to 1
        (co("exp", co("neg", co("sq", x))), -s, 0, (True, True)),  # globally bounded, 1 at zero
        (co("pow", co("abs", x), q(1.5)), -s, Fraction(3, 2), (True, True)),  # |x|^(3/2)
        (co("abs", co("sub", cube, co("sq", x))), -s, 2, (True, True)),  # x² dominates x³
    ]:
        answer = core.chart(expr, scale)
        assert answer is not None, expr
        assert answer.exponent == degree * scale
        assert (answer.positive, answer.negative) == signs
    assert core.chart(co("sub", x, sine), -s).growth == 3  # the transfer requires a sixth moment
    assert core.chart(co("exp", x), s) is None  # super-polynomial
    assert core.chart(co("sub", co("mul", q(6), co("sub", x, sine)), cube), -s) is None  # beyond cubic
    assert core.chart(co("div", x, co("abs", x)), s) is None  # pole at zero, even with two good tails
    assert core.chart(co("sqrt", x), s) is None  # negative half-line outside the domain
    assert core.chart(co("add", x, Input((B,), 1)), s) is None  # not univariate
    assert core.chart(x, 0) is None  # law required


def test_chart_encloses_executed_compositions():
    x = X
    u = co("mul", x, q(2))
    for expr in (co("sub", co("sin", u), u),
                 co("mul", co("sigmoid", u), co("add", q(3), x)),
                 co("relu", co("sub", co("sq", x), u))):
        for s, t in ((1, 128), (-1, 32)):
            answer = core.chart(expr, s)
            assert answer is not None
            xs = torch.tensor([t ** s, -(t ** s)], dtype=torch.float64)
            actual = interpret(Defn(expr), None, [xs], None, SimpleNamespace(dtype=xs.dtype))
            for patch, value in zip(answer.tail if s > 0 else answer.germ, actual.tolist(), strict=True):
                assert t ** patch.gap >= patch.threshold
                center = sum(c * t ** h for h, c, _ in patch.terms)
                error = sum(b * t ** h for h, _, b in patch.terms)
                assert abs(value - center) <= error + TOL * (1 + abs(value))


def test_chart_no_core(monkeypatch):
    monkeypatch.setattr(core, "_LIB", None)
    assert core.chart(co("mul", X, X), 1) is None


def test_profile_requires_a_derivative_at_every_real_input():
    # A branch selected at a kink is not a derivative. The value-only chart remains meaningful.
    for out in (co("relu", X), co("abs", X), co("sqrt0", co("sq", X)), co("softplus", X)):
        assert core.chart(out, 1) is not None
        assert core.chart_profile(out, False, False) is None


def test_quadrature_and_decoder_share_the_scalar_vocabulary():
    # Keep the leaf closed: this tests decoding even when the derivative is unknown.
    from tensor_engine import DerivationError, gauss_quad
    from tensor_engine.defn import regions

    for fn, arity in regions._ARITY.items():
        args = (q(2), q(1), q(3))[:arity]
        out = co(fn, *args)
        reply = core.chart_profile(co("add", X, out), False, False)
        b = gauss_quad.Program()
        try:
            regions._instruction(b, out, *(b.rat(a.value) for a in args))
        except (DerivationError, TypeError):
            assert reply is None, fn
        else:
            assert reply is not None, fn
