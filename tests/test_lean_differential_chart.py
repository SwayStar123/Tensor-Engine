"""One real scalar program, interpreted by torch and by the native chart query."""
from fractions import Fraction
from types import SimpleNamespace

import torch

from tensor_engine import core
from tensor_engine.defn.diff import adjoint, tangent
from tensor_engine.defn.run import interpret
from tensor_engine.defn.term import B, Const, Defn, Input, co
from tests.lean_runner import TOL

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
    for expr, nonnegative in ((co("sub", co("sin", u), u), False),
                              (co("mul", co("sigmoid", u), co("add", q(3), x)), False),
                              (co("relu", co("sub", co("sq", x), u)), True)):
        for s, t in ((1, 128), (-1, 32)):
            answer = core.chart(expr, s)
            assert answer is not None
            assert answer.nonnegative == nonnegative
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


def test_extrema_pullback_matches_torch_at_crossings_and_ties():
    x = torch.tensor([-2., -1., 0., 1., 2.], dtype=torch.float64, requires_grad=True)
    ctx = SimpleNamespace(dtype=x.dtype)
    # Both comparisons tie at zero, with different slopes. Check the composed selection too.
    upper = co("max", X, co("sq", X))
    lower = co("min", upper, co("mul", q(2), X))
    for expr in (upper, lower):
        _, slope, _ = core.chart_profile(expr, False, False)
        actual = interpret(Defn(slope), None, [x], None, ctx)
        expected, = torch.autograd.grad(interpret(Defn(expr), None, [x], None, ctx).sum(), x)
        torch.testing.assert_close(actual, expected)


def test_extrema_do_not_silently_drop_unordered_cotangents():
    x = torch.tensor([256.], dtype=torch.float16, requires_grad=True)
    ctx = SimpleNamespace(dtype=x.dtype)
    u = co("sq", X)
    arg = co("add", X, co("sub", u, u))  # finite input, inf - inf in the intermediate
    for fn in ("max", "min"):
        expr = co(fn, arg, q(0))
        _, slope, _ = core.chart_profile(expr, False, False)
        value = interpret(Defn(expr), None, [x], None, ctx)
        assert torch.isnan(value).all()
        expected, = torch.autograd.grad(value.sum(), x)
        torch.testing.assert_close(interpret(Defn(slope), None, [x], None, ctx), expected)


def _check_pullbacks(expr, x):
    ctx = SimpleNamespace(dtype=x.dtype)
    defn = Defn(expr)
    value = interpret(defn, None, [x], None, ctx)
    expected, = torch.autograd.grad(value.sum(), x)
    _, slope, _ = core.chart_profile(expr, False, False)
    torch.testing.assert_close(interpret(Defn(slope), None, [x], None, ctx), expected, equal_nan=True)
    actual = interpret(Defn(adjoint(defn)[0]), None, [x], None, ctx, seed=torch.ones_like(value))
    torch.testing.assert_close(actual, expected, equal_nan=True)
    return expected


def test_losing_extremum_masks_overflow_in_the_incoming_cotangent():
    x = torch.tensor([8.], dtype=torch.float16, requires_grad=True)
    for fn, a in (("min", X), ("max", co("neg", X))):
        y = co(fn, a, q(0))
        expr = co("mul", q(16), co("mul", co("pow", X, q(4)), y))
        assert _check_pullbacks(expr, x).item() == 0


def test_zero_power_masks_an_overflowing_extremum_cotangent():
    x = torch.tensor([64., 0., -1.], dtype=torch.float16, requires_grad=True)
    y = co("min", co("sub", co("pow", X, q(0)), q(1)), X)
    expr = co("mul", q(16), co("mul", co("sq", X), y))
    torch.testing.assert_close(_check_pullbacks(expr, x), x.new_tensor([0., 0., 48.]))


def test_power_at_zero_distinguishes_reverse_and_reverse_over_reverse():
    x = torch.tensor([0.], dtype=torch.float64, requires_grad=True)
    seed = torch.ones_like(x)
    ctx = SimpleNamespace(dtype=x.dtype)
    for exponent in (q(0), co("sub", q(1), q(1))):
        arg = co("pow", X, exponent)
        d = Defn(co("min", co("sub", arg, q(1)), X))

        def run(z):
            return interpret(d, None, [z], None, ctx)

        actual = interpret(Defn(adjoint(d)[0]), None, [x], None, ctx, seed=seed)
        expected, = torch.autograd.grad(run(x).sum(), x)
        torch.testing.assert_close(actual, expected)
        forward = interpret(Defn(tangent(d, 0)), None, [x], None, ctx, seed=seed)
        _, reference = torch.autograd.functional.jvp(run, x, seed)
        assert torch.isnan(reference).all()
        torch.testing.assert_close(forward, reference, equal_nan=True)


def test_extremum_pullback_divides_before_cancellation():
    x = torch.tensor([11.], dtype=torch.float16, requires_grad=True)
    quotient = co("div", co("max", X, q(0)), q(11))
    expr = co("mul", q(256), co("sub", co("mul", q(11), quotient), X))
    assert _check_pullbacks(expr, x).item() == 0


def test_extremum_masks_a_losing_infinite_tangent():
    """Forward action of the reverse partials (autograd.functional, not native forward AD)."""
    x = torch.tensor([-1., 1.], dtype=torch.float16)
    seed = torch.full_like(x, 40000.)
    ctx = SimpleNamespace(dtype=x.dtype)
    for fn, action in (("max", torch.maximum), ("min", torch.minimum)):
        expr = co(fn, co("mul", q(2), X), q(0))
        _, expected = torch.autograd.functional.jvp(lambda z: action(2*z, z.new_zeros(())), x, seed)
        actual = interpret(Defn(tangent(Defn(expr), 0)), None, [x], None, ctx, seed=seed)
        torch.testing.assert_close(actual, expected)


def test_extrema_keep_product_and_square_pullback_order():
    # Torch accumulates two zero products for x*x, but forms 2*x first for square.
    x = torch.tensor([40000.], dtype=torch.float16, requires_grad=True)
    assert _check_pullbacks(co("min", co("mul", X, X), X), x).item() == 1
    assert torch.isnan(_check_pullbacks(co("min", co("sq", X), X), x)).all()


def test_max_with_zero_splits_the_tie_unlike_relu():
    x = torch.tensor([0.], dtype=torch.float64, requires_grad=True)
    assert _check_pullbacks(co("max", X, q(0)), x).item() == .5
    assert torch.autograd.grad(x.relu().sum(), x)[0].item() == 0


def test_quadrature_selects_the_correct_envelope_at_an_atom():
    from tensor_engine.defn import regions
    for fn, moments in (("max", (4, 4)), ("min", (1, 0))):
        expr = co(fn, q(1), co("mul", q(2), X))
        _, slope, _ = core.chart_profile(expr, False, False)
        for (lo, hi), moment in zip(regions._moments((expr, slope), 1, False), moments, strict=True):
            assert lo <= moment <= hi and hi - lo < 1e-3


def test_profile_requires_a_derivative_at_every_real_input():
    # A branch selected at a kink is not a derivative. The value-only chart remains meaningful.
    for out in (co("relu", X), co("abs", X), co("sqrt0", co("sq", X)), co("softplus", X),
                co("div", co("add", X, q(1)), co("add", q(1), co("abs", X)))):
        assert core.chart(out, 1) is not None
        assert core.chart_profile(out, False, False) is None


def test_factored_slope_matches_autograd_including_the_removable_kink():
    arg = co("mul", q(2), X)
    gate = co("reciprocal", co("add", q(1), co("abs", arg)))
    _, slope, reverse = core.chart_profile(co("mul", gate, X), False, False)
    x = torch.tensor([-1., 0., 2.], dtype=torch.float64, requires_grad=True)
    expected, = torch.autograd.grad((x / (1 + (2*x).abs())).sum(), x)
    for tape in (slope, reverse):
        actual = interpret(Defn(tape), None, [x], None, SimpleNamespace(dtype=x.dtype))
        torch.testing.assert_close(actual, expected)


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


def test_half_line_reading_crosses_the_query_boundary():
    # Chart.onSide in Lean: a domain edge or pole off the input's half-line does not refuse it (compute_sound,
    # profile_sound).
    root = co("sqrt", X)
    assert core.chart(root, 1) is None and core.chart(root, 1, -1) is None and core.chart(root, 1, 1) is not None
    inv = co("div", q(1), co("add", X, q(1)))
    assert core.chart_profile(inv, False, False) is None and core.chart_profile(inv, True, False) is not None
