"""One real scalar program, interpreted by torch and by the native chart query."""
from fractions import Fraction
from types import SimpleNamespace

import torch

from tensor_engine import core, rounding_bound
from tensor_engine.defn.run import interpret
from tensor_engine.defn.term import B, Const, Defn, Input, co

X = Input((B,), 0)


def q(value):
    return Const((), value)


def test_value_chart_refusals():
    # Chart.compute_sound covers both degrees and signs; compare the exported patches with execution below.
    x = X
    sine = co("sin", x)
    cube = co("pow", x, q(3))
    s = Fraction(2, 3)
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
            with rounding_bound.Recording() as recording:
                actual = interpret(Defn(expr), None, [xs.requires_grad_()], None, SimpleNamespace(dtype=xs.dtype))
            rounding = [rounding_bound.Values(recording, actual).bound(entry)[0] for entry in range(2)]
            recording.close()
            patches = answer.tail if s > 0 else answer.germ
            for patch, value, rounded in zip(patches, actual.tolist(), rounding, strict=True):
                assert t ** patch.gap >= patch.threshold
                center = sum(c * t ** h for h, c, _ in patch.terms)
                error = sum(b * t ** h for h, _, b in patch.terms)
                assert abs(value - center) <= error + rounded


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
