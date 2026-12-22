"""Scalar regions: independent torch formulae, named-rule agreement and chart boundaries."""
from dataclasses import replace
from fractions import Fraction
import math

import pytest
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, Assumptions, DerivationError, Graph, Mono, claims, core, derive_for, parameterize, rules
from tensor_engine.assumptions import CHART_LAW
from tensor_engine.defn import term as t
from tensor_engine.defn.term import co
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.torch_ops import Context
from tests.patching import patch_claim


def c(q):
    return t.Const((), q)


def _gelu(x):
    cubic = co("mul", c(.044715), co("pow", x, c(3)))
    u = co("mul", c(math.sqrt(2 / math.pi)), co("add", x, cubic))
    return co("mul", co("mul", x, c(.5)), co("add", c(1), co("tanh", u)))


def _sigmoid(x):
    return co("div", co("add", co("tanh", co("div", x, c(2))), c(1)), c(2))


def _lift():
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    h = g.linear(g.input("x", g.dim("in", base_size=4), encoding="dense"), d, "lift")
    return g, h, t.Input((t.B, t.P, *t.features(h.dims)), 0)


def _coefficients(g, y):
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    from tests.test_generality import derive
    d, params, coefficients = derive(g)
    assert not d.unsettled and set(params) == {"lift", "head"} and all(not r.refused for r in params.values())
    return coefficients


def _execution(g, h, y, reference):
    x = torch.linspace(-3, 3, 48, dtype=torch.float64, requires_grad=True).view(2, 3, 8)
    ctx = Context(lambda d: d.base_size, lambda d: d.base_size, lambda op: op.attrs.get("base_factor", 1.),
                  lambda op: 1., lambda op: 1., lambda op: 1, {}, dtype=x.dtype)
    from tensor_engine.defn.run import interpret
    values = {h.name: x}
    for op in g.ops[1:]:
        inputs = [values[v.name] for v in op.inputs]
        value = values[op.output.name] = of(op).run(op, inputs, None, ctx)
        if CHART_LAW in of(op).stated(op):
            # A local pullback uses this region's own port, not the original graph input.
            port, = inputs
            _, slope = core.chart_profile(of(op).defn(op).out, False, False)
            local, = torch.autograd.grad(value.sum(), port, retain_graph=True)
            torch.testing.assert_close(interpret(t.Defn(slope), op, inputs, None, ctx).expand_as(port), local)
    actual, expected = values[y.name], reference(x)
    torch.testing.assert_close(actual, expected)
    grad, = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0], grad)


@pytest.mark.parametrize("expr,reference,named", [
    pytest.param(lambda x: co("div", x, co("add", c(1), co("exp", co("neg", x)))), F.silu, "silu", id="silu_exp"),
    pytest.param(_sigmoid, torch.sigmoid, "sigmoid", id="sigmoid_tanh"),
    pytest.param(_gelu, lambda x: F.gelu(x, approximate="tanh"), "gelu_tanh", id="gelu_tanh_hand"),
    pytest.param(lambda x: co("mul", x, co("sigmoid", x)), F.silu, "silu", id="swish_hand"),
    pytest.param(lambda x: co("mul", co("sigmoid", x), x), F.silu, "silu", id="silu_gate"),
    pytest.param(lambda x: co("mul", x, _sigmoid(x)), F.silu, "silu", id="silu_tanh"),
    pytest.param(lambda x: co("add", x, co("sin", x)), lambda x: x + x.sin(), None, id="sine_skip"),
    pytest.param(lambda x: co("sigmoid", co("sin", x)), lambda x: x.sin().sigmoid(), None, id="phase_gate"),
    pytest.param(lambda x: co("neg", co("tanh", co("neg", x))), torch.tanh, "tanh", id="tanh_odd"),
    pytest.param(lambda x: co("neg", co("sin", co("neg", x))), torch.sin, "sin", id="sin_odd"),
    pytest.param(lambda x: co("sub", co("add", x, c(7)), c(7)), lambda x: x, "identity", id="translated_identity"),
    pytest.param(lambda x: co("add", x, co("pow", x, c(3))), lambda x: x+x**3, None, id="cubic_skip"),
    pytest.param(lambda x: co("sin", co("mul", c(.25), co("sq", x))), lambda x: (.25*x*x).sin(), None, id="chirp"),
    pytest.param(lambda x: co("rsqrt", co("add", c(1), co("mul", x, x))),
                 lambda x: (1+x*x).rsqrt(), None, id="inverse_length"),
])
def test_region(expr, reference, named):
    g, h, x = _lift()
    y = g.define(t.Defn(expr(x)), [h], "region")
    assert y.producer.kind == "pointwise"
    assert CHART_LAW in of(y.producer).stated(y.producer)
    _execution(g, h, y, reference)
    actual = _coefficients(g, y)
    g, h, _ = _lift()
    assert actual == _coefficients(g, g.act(h, named or "identity", "named"))


@pytest.mark.parametrize("sign", [-1, 1])
def test_powers_use_the_chart_and_the_larger_change_scale(sign, monkeypatch):
    from tests.test_claims_elementwise import _Ctx
    g, h, x = _lift()
    op = g.define(t.Defn(co("pow", x, c(3))), [h], "cube").producer
    s, dx, grad = Mono.of(width=sign), Mono.of(width=2*sign), Mono.of(depth=1)

    def read():
        value = rules.forward(op, [s], None, _Ctx())
        delta = rules.delta(op, [s], [dx], None, _Ctx())
        pull = rules.backward(op, [s], grad, None, None, Assumptions())
        return value, delta, pull

    assert read() == ([s*3], [dx+s*2, dx*3], [grad+s*2])
    patched = replace(claims.CHART_TRANSFER, terms=((("factor", Fraction(1)), ("profile", Fraction(2))),))
    patch_claim(monkeypatch, claims, "CHART_TRANSFER", patched)
    assert read() == ([s*6], [dx+s*4, dx*5], [grad+s*4])


def test_cancelled_observable_needs_a_positive_law_certificate():
    g, h, x = _lift()
    with pytest.raises(DerivationError, match="certificate"):
        g.define(t.Defn(co("sub", co("sin", x), co("sin", x))), [h], "zero")
    assert "zero" not in g.tensors


def test_no_core_region_refuses_registered_still_derives(monkeypatch):
    g, h, x = _lift()
    monkeypatch.setattr(core, "_LIB", None)
    assert core.chart_profile(x, False, False) is None
    with pytest.raises(DerivationError, match="core unavailable"):
        g.define(t.Defn(co("sq", x)), [h], "sq")
    _coefficients(g, g.define(t.Defn(co("relu", x)), [h], "named"))


@pytest.mark.parametrize("expr,sign,reason", [
    pytest.param(lambda x: co("exp", co("identity", x)), 1, "growing scalar chart certificate", id="exp"),
    pytest.param(lambda x: co("sub", co("mul", c(6), co("sub", x, co("sin", x))), co("pow", x, c(3))),
                 -1, "shrinking value or slope chart", id="beyond_cubic"),
])
def test_uncertified_regime_refuses(expr, sign, reason):
    from tests.test_claims_elementwise import _Ctx

    class Fixed(_Ctx):
        def require_le(self, value, bound, why):
            if not value.le(bound):
                raise DerivationError(why)

    g, h, x = _lift()
    op = g.define(t.Defn(expr(x)), [h], "region").producer
    with pytest.raises(DerivationError, match=reason):
        rules.forward(op, [Mono.of(width=sign)], None, Fixed())


def test_each_side_of_a_polynomial_reads_its_own_degree():
    from tests.test_claims_elementwise import _Ctx
    g, h, x = _lift()
    op = g.define(t.Defn(co("add", x, co("pow", x, c(3)))), [h], "skip").producer
    width = Mono.of(width=1)
    from tensor_engine.exponents import mono_max
    assert mono_max(rules.forward(op, [width], None, _Ctx())) == width*3
    assert mono_max(rules.forward(op, [-width], None, _Ctx())) == -width


def test_replacing_an_executor_invalidates_the_cached_profile(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    from tests.test_claims_elementwise import _Ctx
    g, h, x = _lift()
    op = g.define(t.Defn(co("mul", x, co("sigmoid", x))), [h], "gate").producer
    monkeypatch.setitem(ACTIVATIONS, "sigmoid", replace(ACTIVATIONS["sigmoid"], torch=torch.square))
    with pytest.raises(DerivationError, match="replacement of sigmoid"):
        rules.forward(op, [Mono()], None, _Ctx())


@pytest.mark.parametrize("expr,reference,expected", [
    # x²+2x has a simple zero and a quadratic tail.
    pytest.param(lambda x: co("add", co("sq", x), co("mul", c(2), x)),
                 lambda x: (x+1)**2-1, ("free", 1, 0, 2, 1), id="bent_quadratic"),
    # A decaying oscillatory tail has no nonnegative chart degree.
    pytest.param(lambda x: co("div", co("cos", x), co("add", c(1), co("sq", x))),
                 lambda x: x.cos() / (1+x*x), ("unit", 0, 0, None, None), id="damped_cos"),
    # x(x²−2)² starts at 4x and ends at x⁵.
    pytest.param(lambda x: co("mul", x, co("sq", co("sub", co("sq", x), c(2)))),
                 lambda x: x**5-4*x**3+4*x, ("free", 1, 0, 5, 4), id="quintic_bump"),
    # 1−cos x cancels the available constant jet, but the fifth power wins at infinity.
    pytest.param(lambda x: co("add", co("sub", x, co("sin", x)), co("pow", x, c(5))),
                 lambda x: x-x.sin()+x**5, ("growing", 5, 4, None, None), id="sine_remainder"),
])
def test_novel_region(expr, reference, expected):
    from tensor_engine.defn import regions
    g, h, x = _lift()
    y = g.define(t.Defn(expr(x)), [h], "region")
    assert regions.profile(of(y.producer).defn(y.producer).out, h) == core.Profile(*expected)
    _execution(g, h, y, reference)
    g2, h2, _ = _lift()
    assert _coefficients(g, y) == _coefficients(g2, g2.act(h2, "identity", "named"))


# Chart.profile_sound covers regime selection; the coefficient and refusal probes exercise its consumers.
def test_unit_certificate_required_even_with_two_charts(monkeypatch):
    from tensor_engine import gauss_quad
    g, h, x = _lift()
    monkeypatch.setattr(gauss_quad, "expectations", lambda *a, **k: ((0, 1), (1, 1)))
    with pytest.raises(DerivationError, match="positive value"):
        g.define(t.Defn(co("pow", x, c(3))), [h], "cube")


def test_one_sided_shifted_cube():
    g, h, x = _lift()
    a = g.act(h, "relu", "positive")
    with pytest.raises(DerivationError, match="positive value"):
        g.define(t.Defn(co("pow", co("sub", x, c(1)), c(3))), [a], "at_root")
    y = g.define(t.Defn(co("pow", co("add", x, c(1)), c(3))), [a], "shift")
    g2, h2, _ = _lift()
    assert _coefficients(g, y) == _coefficients(g2, g2.act(h2, "relu", "named"))


def test_dense_power_refuses_before_expansion():
    g, h, x = _lift()
    expr = co("pow", co("add", x, c(1)), c(2**20))
    assert core.chart(expr, 1) is None
    with pytest.raises(DerivationError, match="budget"):
        g.define(t.Defn(expr), [h], "dense")


# An opaque registered pullback ends a chart region, not the surrounding graph.
@pytest.mark.parametrize("expr,reference,named", [
    pytest.param(lambda x: co("add", co("relu", x), co("relu", co("neg", x))), torch.abs, "abs", id="abs_relu"),
    pytest.param(lambda x: co("abs", co("abs", x)), torch.abs, "abs", id="abs_twice"),
    pytest.param(lambda x: co("tanh", co("silu", x)), lambda x: F.silu(x).tanh(), None, id="smooth_clip"),
    pytest.param(lambda x: co("gelu", co("identity", x)), F.gelu, "gelu", id="gelu_identity"),
    pytest.param(lambda x: co("identity", co("softplus", x)), F.softplus, "softplus", id="softplus_identity"),
])
def test_registered_slope_boundaries_compose(expr, reference, named):
    g, h, x = _lift()
    y = g.define(t.Defn(expr(x)), [h], "region")
    _execution(g, h, y, reference)
    ref, source, _ = _lift()
    expected = (ref.act(source, named, "named") if named else
                ref.act(ref.act(source, "silu", "inside"), "tanh", "outside"))
    assert _coefficients(g, y) == _coefficients(ref, expected)


# No tie-share or conditional derivative instruction in the proved chart calculus.
@pytest.mark.parametrize("expr,reference,named", [
    pytest.param(lambda x: co("max", x, c(0)), F.relu, "relu", id="relu_max"),
    pytest.param(lambda x: co("max", x, co("neg", x)), torch.abs, "abs", id="abs_max"),
    pytest.param(lambda x: co("div", x, co("add", co("abs", x), c(1))), F.softsign, None, id="softsign"),
    pytest.param(lambda x: co("sqrt", t.red("mean", (t.P,), co("sq", x))),
                 lambda x: x.square().mean(1).sqrt(), None, id="rms_pool"),
    pytest.param(lambda x: co("sqrt0", co("sq", x)), torch.abs, "abs", id="finite_zero_root"),
])
def test_unproved_slope_refuses(expr, reference, named):
    g, h, x = _lift()
    with pytest.raises(DerivationError, match="derivative in the verified scalar chart calculus|coordinatewise value, finite-change and adjoint claim"):
        g.define(t.Defn(expr(x)), [h], "region")
    assert "region" not in g.tensors
    if named:
        y = g.act(h, named, "named")
        _execution(g, h, y, reference)
        _coefficients(g, y)


def test_one_sided_atom_is_not_a_domain_certificate():
    g, h, x = _lift()
    a = g.act(h, "relu", "positive")
    with pytest.raises(DerivationError, match="domain"):
        g.define(t.Defn(co("sqrt", co("sub", x, c(.5)))), [a], "shift")
    y = g.define(t.Defn(co("add", co("sq", x), c(.5))), [a], "safe")
    _coefficients(g, y)


def test_closed_registry_nodes_must_be_exact():
    g, h, x = _lift()
    gap = co("sub", co("softplus", c(21)), c(21))
    with pytest.raises(DerivationError, match="exact quadrature"):
        g.define(t.Defn(co("mul", x, co("mul", c(10**9), gap))), [h], "threshold")
    y = g.define(t.Defn(co("mul", x, co("sigmoid", c(21)))), [h], "gate")
    _coefficients(g, y)


@pytest.mark.parametrize("fn", ["div", "pow", "mul", "sin"])
def test_missing_operand_is_a_refusal(fn):
    g, h, x = _lift()
    malformed = co(fn, x, x) if fn == "sin" else co(fn, x)
    with pytest.raises(DerivationError, match="arity"):
        g.define(t.Defn(malformed), [h], "incomplete")


def test_coefficient_budget_precedes_expansion():
    g, h, x = _lift()
    scaled = y = co("mul", c(2), x)
    for _ in range(18):
        y = co("sq", y)
    for out in (y, co("pow", scaled, c(2**18)), co("pow", co("sq", x), c(2**18+.5))):
        assert core.chart(out, 1) is None
        with pytest.raises(DerivationError, match="budget"):
            g.define(t.Defn(out), [h], "oversized")


def test_the_executed_activation_table_is_checked_after_caching(monkeypatch):
    from tensor_engine import torch_ops
    from tests.test_claims_elementwise import _Ctx
    g, h, x = _lift()
    op = g.define(t.Defn(co("mul", x, co("sigmoid", x))), [h], "gate").producer
    assert rules.forward(op, [Mono()], None, _Ctx()) == [Mono()]
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "sigmoid", torch.square)
    with pytest.raises(DerivationError, match="replacement of sigmoid"):
        rules.forward(op, [Mono()], None, _Ctx())


def test_quadrature_budget_is_separate_from_sparse_chart_size():
    g, h, x = _lift()
    power = co("pow", x, c(2**18))
    assert core.chart(power, 1).degree == 2**18
    repeated = x
    for _ in range(18):
        repeated = co("sq", repeated)
    for expr in (power, repeated, co("exp", co("mul", x, c(2**24)))):
        with pytest.raises(DerivationError, match="quadrature budget"):
            g.define(t.Defn(expr), [h], "oversized")


def test_nested_bad_arity_precedes_canonicalization():
    g, h, x = _lift()
    with pytest.raises(DerivationError, match="arity"):
        g.define(t.Defn(co("add", x, co("mul", x))), [h], "bad")


def test_quadrature_budget_includes_the_registry_program():
    g, h, x = _lift()

    def gate(q):
        return t.Defn(co("mul", x, co("tanh", c(q))))

    with pytest.raises(DerivationError, match="quadrature budget"):
        g.define(gate(-(2**18)), [h], "too_large")
    _coefficients(g, g.define(gate(-1), [h], "safe"))


def test_malformed_auxiliary_and_clamp_are_rejected_before_proposal():
    g, h, x = _lift()
    bad = co("add", x, co("mul", x))
    cases = (co("div", x, co("clamp", attr=.5)), co("mul", x, t.Param(x.labels, differential=bad)),
             replace(t.red("max", (t.P,), x), first=bad))
    for expr in cases:
        with pytest.raises(DerivationError, match="arity"):
            g.define(t.Defn(expr), [h], "bad")
        assert "bad" not in g.tensors and "bad" not in g.params


def test_region_derives_without_torch():
    import subprocess
    import sys
    from pathlib import Path
    code = """
import sys
sys.modules['torch'] = None
from tensor_engine.primitives.pointwise import conformance_graph
from tensor_engine import derive_for, ADAM
d = derive_for(conformance_graph(), ADAM)
assert not d.unsettled and not d.issues and not d.unsound
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)


def test_budget_propagates_through_roots_and_interval_sine():
    g, h, x = _lift()
    # Taking a root can increase a small multiplier. Sine's interval includes the cell width.
    scaled = co("mul", c(-(2**50)), co("sqrt", c(2**-60)))
    wide = co("mul", c(2**12), co("sin", co("mul", c(2**10), x)))
    for arg in (scaled, wide):
        with pytest.raises(DerivationError, match="quadrature budget"):
            g.define(t.Defn(co("mul", x, co("tanh", arg))), [h], "unsafe")


def test_deep_region_refuses_before_recursive_extraction():
    g, h, x = _lift()
    for _ in range(1200):
        x = co("sin", x)
    with pytest.raises(DerivationError, match="nesting"):
        g.define(t.Defn(x), [h], "deep")


def test_fixed_count_mean_preserves_the_region_source():
    g, h, x = _lift()
    y = g.define(t.Defn(t.red("mean", (t.P,), co("sq", x))), [h], "power_mean")
    _execution(g, h, y, lambda a: a.square().mean(1))
    _coefficients(g, y)


def test_uniform_region_onset_matches_the_named_offset():
    from tensor_engine.onset import onset

    def shifted(defined):
        g = Graph()
        vocab, n = g.dim("vocab"), g.dim("hidden", width=1)
        h = g.linear(g.linear(g.input("x", vocab), n, "embed"), n, "first", zero_init=True)
        x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
        y = g.define(t.Defn(co("add", x, c(1))), [h], "off") if defined else g.offset(h, "off", value=1.)
        # No flat interval: this checks scalar execution at zero without assuming
        # the initial value stays fixed when the first matrix moves.
        g.loss(g.linear(g.act(y, "tanh", "h"), vocab, "last"))
        assert onset(g).update == {"embed": 2, "first": 1, "last": 1}
        derived = derive_for(g, ADAM)
        assert any(s.family == "uniform execution support" for s in derived.stated)
        params = parameterize(derived, ADAM)
        assert set(params) == {"embed", "first", "last"} and all(not r.refused for r in params.values())
        return {k: (r.init_std, r.multiplier, r.lr) for k, r in params.items()}

    assert shifted(True) == shifted(False)


def test_tangent_registry_checked_even_on_a_cached_profile(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    from tests.test_claims_elementwise import _Ctx
    g, h, x = _lift()
    a = g.act(h, "relu", "positive")
    flat = t.Defn(co("cos", co("sub", x, c(1))))
    with pytest.raises(DerivationError, match="positive derivative"):
        g.define(flat, [a], "flat")
    op = g.define(t.Defn(co("cos", x)), [a], "live").producer
    assert rules.forward(op, [Mono()], None, _Ctx()) == [Mono()]
    monkeypatch.setitem(ACTIVATIONS, "sin", ACTIVATIONS["sigmoid"])
    with pytest.raises(DerivationError, match="replacement of sin"):
        rules.forward(op, [Mono()], None, _Ctx())
    with pytest.raises(DerivationError, match="replacement of sin"):
        g.define(flat, [a], "flat")


def test_scalar_literals_checked_before_decimal_formatting_or_float_conversion():
    g, h, x = _lift()
    for q in (2**1100, 2**15000, Fraction(1, 2**15000)):
        with pytest.raises(DerivationError, match="literal"):
            g.define(t.Defn(co("add", co("sq", x), c(q))), [h], "oversized")
    _coefficients(g, g.define(t.Defn(co("add", co("sq", x), c(8))), [h], "small"))


def test_scalar_nesting_boundary():
    from tensor_engine.defn.regions import MAX_DEPTH
    g, h, x = _lift()
    for _ in range(MAX_DEPTH):
        x = co("identity", x)
    with pytest.raises(DerivationError, match="nesting"):
        g.define(t.Defn(co("identity", x)), [h], "deep")
    _coefficients(g, g.define(t.Defn(x), [h], "ok"))


def test_second_moment_budget_includes_the_refinement_scale():
    g, h, x = _lift()
    # The value fits binary64, but its square cannot be used as a float tolerance scale.
    with pytest.raises(DerivationError, match="quadrature budget"):
        g.define(t.Defn(co("add", co("sq", x), c(2**600))), [h], "huge")
    _coefficients(g, g.define(t.Defn(co("add", co("sq", x), c(4))), [h], "small"))


def test_mixed_depth_counts_across_region_boundaries():
    g, h, x = _lift()
    for _ in range(400):
        x = co("sq", t.Stop(x))
    with pytest.raises(DerivationError, match="nesting"):
        g.define(t.Defn(x), [h], "deep")
    assert len(g.ops) == 1 and "deep" not in g.tensors


@pytest.mark.parametrize("expr,certified", [
    (lambda x: co("sq", x), True),
    (lambda x: co("mul", x, x), True),
    (lambda x: co("pow", x, c(2)), False),
])
def test_uniform_square_never_predicts_a_live_gradient(expr, certified):
    from tensor_engine.onset import DegenerateInit, onset

    def graph(zero):
        g = Graph()
        d = g.dim("hidden", width=1)
        h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=zero)
        x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
        y = g.define(t.Defn(expr(x)), [h], "square")
        g.loss(g.linear(y, g.dim("out"), "last"))
        return g

    assert onset(graph(False)).update == {"first": 1, "last": 1}
    saddle = graph(True)
    if certified:
        assert set(onset(saddle, strict=False).never) == {"first", "last"}
        with pytest.raises(DegenerateInit):
            derive_for(saddle, ADAM)
    else:
        # ScalarJet cannot prove the binary power's zero derivative yet.
        with pytest.raises(DerivationError, match="uniform-input onset"):
            derive_for(saddle, ADAM)


def test_proposal_depth_counts_reassociated_products():
    g, h, x = _lift()
    factors = [t.Param(x.labels[-1:]) for _ in range(1024)]
    while len(factors) > 1:
        factors = [co("mul", a, b) for a, b in zip(factors[::2], factors[1::2])]
    with pytest.raises(DerivationError, match="nesting"):
        g.define(t.Defn(co("sq", co("mul", x, factors[0]))), [h], "deep")
    assert len(g.ops) == 1 and set(g.params) == {"lift"} and "deep" not in g.tensors


@pytest.mark.parametrize("split", [True, False])
def test_uniform_gate_cannot_hide_a_saddle_across_a_region_boundary(split):
    from tensor_engine.onset import onset

    def graph(zero):
        g = Graph()
        d = g.dim("hidden", width=1)
        h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=zero)
        x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
        source = g.act(h, "sigmoid", "gate") if split else h
        gate = x if split else co("sigmoid", x)
        y = g.define(t.Defn(co("sq", co("sub", gate, c(.5)))), [source], "square")
        g.loss(g.linear(y, g.dim("out"), "last"))
        return g

    assert onset(graph(False)).update == {"first": 1, "last": 1}
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(graph(True))
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(graph(False), zero={"first"})


def test_unresolved_uniform_value_matters_even_for_an_affine_region():
    from tensor_engine.onset import onset
    g, h, x = _lift()
    a = g.act(h, "sigmoid", "gate")
    y = g.define(t.Defn(co("sub", x, c(.5))), [a], "center")
    g.loss(g.linear(y, g.dim("out"), "last"))
    assert onset(g).update == {"lift": 1, "last": 1}
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(g, zero={"lift", "last"})


def test_unscoped_uniform_read_cannot_silently_drop_a_zero_override():
    from tensor_engine.onset import eps_dominated, zero_at_init
    g, h, x = _lift()
    a = g.act(h, "sigmoid", "gate")
    y = g.define(t.Defn(co("sub", x, c(.5))), [a], "center")
    g.loss(g.linear(y, g.dim("out"), "last"))
    for read in (zero_at_init, eps_dominated):
        with pytest.raises(DerivationError, match="uniform-input onset"):
            read(g, zero={"lift", "last"})


def test_copy_symmetry_can_create_a_constant_without_constant_inputs():
    from tensor_engine.onset import onset

    def graph(copied, normalized=True):
        g, h, _ = _lift()
        pair = g.dim("pair", base_size=2)
        logits = (g.expand(h, (*h.dims, pair), "copies", new=(len(h.dims),)) if copied
                  else g.linear(h, pair, "pair_logits"))
        p = g.feature_softmax(logits, pair, "prob") if normalized else logits
        x = t.Input((t.B, t.P, *t.features(p.dims)), 0)
        y = g.define(t.Defn(co("sub", x, c(.5))), [p], "center")
        g.loss(g.linear(y, g.dim("out"), "last"))
        return g

    # Even independent logits need a support-transfer law after nonlinear reduction.
    assert onset(graph(False, normalized=False)).update["last"] == 1
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(graph(False))
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(graph(True))


def test_repeated_and_independent_singleton_logit_sources():
    from tensor_engine.onset import onset

    def graph(reuse, normalized=True):
        g, h, _ = _lift()
        one, pair = g.dim("one", base_size=1), g.dim("pair", base_size=2)
        a = g.linear(h, one, "single")
        b = g.act(a, "identity", "alias") if reuse == "alias" else a if reuse else g.linear(h, one, "other")
        logits = g.concat([a, b], (pair,), "parts")
        p = g.feature_softmax(logits, pair, "prob") if normalized else logits
        x = t.Input((t.B, t.P, *t.features(p.dims)), 0)
        y = g.define(t.Defn(co("sub", x, c(.5))), [p], "center")
        g.loss(g.linear(y, g.dim("out"), "last"))
        return g

    # Even independent logits need a support-transfer law after nonlinear reduction.
    # Even distinct draws do not prove nondegenerate support of a join.
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(graph(False, normalized=False))
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(graph(False))
    for reuse in (True, "alias"):
        with pytest.raises(DerivationError, match="uniform-input onset"):
            onset(graph(reuse))


def test_literal_conversion_must_preserve_the_chart_program():
    g, h, x = _lift()

    def shifted(n):
        return t.Defn(co("mul", x, co("sub", c(n + 1), c(n))))

    with pytest.raises(DerivationError, match="binary64"):
        g.define(shifted(2**53), [h], "rounded")
    y = g.define(shifted(16), [h], "exact")
    _execution(g, h, y, lambda a: a)
    _coefficients(g, y)


def test_closed_arithmetic_needs_a_common_precision_budget():
    g, h, x = _lift()

    def multiplier(n, computed):
        big = c(n)
        a = co("add", big, c(1)) if computed else c(n + 1)
        return t.Defn(co("mul", x, co("sub", a, big)))

    for n, computed in ((2**24, False), (2**53, True), (2**8, True)):
        with pytest.raises(DerivationError, match="precision"):
            g.define(multiplier(n, computed), [h], "unsafe")
    y = g.define(multiplier(8, True), [h], "small")
    _execution(g, h, y, lambda a: a)
    _coefficients(g, y)


def test_singleton_reduction_can_zero_independent_writes():
    from tensor_engine.onset import onset
    g, h, _ = _lift()
    one, pair = g.dim("one", base_size=1), g.dim("pair", base_size=2)
    s = g.linear(h, one, "seed")
    p = g.feature_softmax(s, one, "singleton")
    h = g.offset(p, "shift", value=-1.)
    logits = g.concat([g.linear(h, one, name) for name in ("left", "right")], (pair,), "parts")
    p = g.feature_softmax(logits, pair, "prob")
    x = t.Input((t.B, t.P, *t.features(p.dims)), 0)
    y = g.define(t.Defn(co("sub", x, c(.5))), [p], "center")
    g.loss(g.linear(y, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(g)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16, torch.float64])
def test_constant_folding_and_literal_casts_preserve_nonzero_moments(dtype):
    g, h, x = _lift()
    a = g.act(h, "relu", "gate")

    def root(q):
        return co("mul", x, co("sqrt", co("sq", c(q))))

    def gap(q, scale=256):
        return co("mul", c(scale), co("mul", c(scale), co("sub", co("mul", x, c(q)), x)))

    # The smaller exactly representable gap also lacks a robust slope under per-node perturbations.
    for expr in (root(2**-13), gap(1 + 2**-25), gap(1 + 2**-7, 64)):
        with pytest.raises(DerivationError, match="precision"):
            g.define(t.Defn(expr), [a], "unsafe")
    for name, expr, multiplier in (("root", root(.5), .5), ("gap", gap(1.25, 8), 16.)):
        op = g.define(t.Defn(expr), [a], name).producer
        z = torch.ones(1, 1, 8, dtype=dtype, requires_grad=True)
        from types import SimpleNamespace
        actual = of(op).defn(op).executes_as([z], None, SimpleNamespace(dtype=dtype))
        torch.testing.assert_close(actual, multiplier * z)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), z)[0], multiplier * torch.ones_like(z))


def test_unresolved_nonlinear_interior_cannot_ground_variation():
    from tensor_engine.onset import onset
    g, h, x = _lift()
    one, pair = g.dim("one", base_size=1), g.dim("pair", base_size=2)
    negative = g.define(t.Defn(co("sub", c(-1), co("sq", x))), [h], "negative")
    dead = g.act(negative, "relu", "dead")
    logits = g.concat([g.linear(dead, one, name) for name in ("left", "right")], (pair,), "parts")
    p = g.feature_softmax(logits, pair, "prob")
    x = t.Input((t.B, t.P, *t.features(p.dims)), 0)
    y = g.define(t.Defn(co("sub", x, c(.5))), [p], "center")
    g.loss(g.linear(y, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="support law across a flat registry boundary"):
        onset(g)


def test_input_dependent_cancellation_needs_robust_unit_moments():
    from types import SimpleNamespace
    g, h, x = _lift()
    a = g.act(h, "relu", "positive")

    def restored(q, k):
        tiny = co("mul", co("mul", x, c(q)), c(q))
        gap = co("sub", co("add", x, tiny), x)
        for _ in range(4):
            gap = co("mul", gap, c(k))
        return t.Defn(co("sq", gap))

    with pytest.raises(DerivationError, match="precision"):
        g.define(restored(2**-14, 128), [a], "unsafe")
    # Reverse accumulation reuses the whole downstream cotangent; the interval
    # certificate cannot separate a 1/16 residual from its two perturbed copies.
    with pytest.raises(DerivationError, match="precision"):
        g.define(restored(.25, 2), [a], "narrow")
    op = g.define(restored(1, 1), [a], "safe").producer
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        z = torch.ones(1, 1, 8, dtype=dtype, requires_grad=True)
        actual = of(op).defn(op).executes_as([z], None, SimpleNamespace(dtype=dtype))
        torch.testing.assert_close(actual, z.square())
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), z)[0], 2*z)


def test_a_singleton_reduction_can_pin_the_input_to_both_roots():
    from tensor_engine.onset import onset

    def graph(count, groups=1, kind="l2"):
        from tensor_engine.graph import Reduction
        g = Graph()
        h = g.input("x", g.dim("feature", base_size=count), encoding="dense")
        over = Reduction.of(g, h.dims, "unit", groups=groups)
        a = g.norm(h, "unit", over=over, gain=False, kind=kind, clamp=kind == "l2", eps=0.) if kind else h
        x = t.Input((t.B, t.P, *t.features(a.dims)), 0)
        y = g.define(t.Defn(co("sub", co("sq", x), c(1))), [a], "center")
        g.loss(g.linear(y, g.dim("out"), "last"))
        return g

    assert onset(graph(4, kind=None)).update["last"] == 1
    # Neither the label extent nor the group size certifies a continuous support.
    for normalized in (graph(1), graph(4, groups=4), graph(2, kind="layer"), graph(4)):
        with pytest.raises(DerivationError, match="uniform-input onset"):
            onset(normalized)


def test_underflow_in_reverse_order_cannot_certify_a_live_gradient():
    from types import SimpleNamespace
    from tensor_engine.defn.run import interpret
    g, h, x = _lift()
    a = g.act(h, "relu", "positive")

    def scaled(factors):
        out = x
        for q in factors:
            out = co("mul", out, c(q))
        return t.Defn(out)

    z = torch.ones(1, 1, 8, dtype=torch.float16, requires_grad=True)
    ctx = SimpleNamespace(dtype=z.dtype)
    bad = scaled((128, 128, 2**-13, 2**-13))
    actual = interpret(bad, None, [z], None, ctx)
    torch.testing.assert_close(actual, z * 2**-12)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), z)[0], torch.zeros_like(z))
    with pytest.raises(DerivationError, match="precision"):
        g.define(bad, [a], "underflow")
    op = g.define(scaled((.25,) * 6), [a], "safe").producer
    safe = of(op).defn(op).executes_as([z], None, ctx)
    torch.testing.assert_close(safe, actual)
    torch.testing.assert_close(torch.autograd.grad(safe.sum(), z)[0], torch.full_like(z, 2**-12))


def test_reverse_overflow_at_a_signed_atom_is_a_refusal():
    g, h, x = _lift()
    a = g.act(h, "relu", "positive")
    out = x
    for q in (2**-7, 2**-7, 128, 128, 8):
        out = co("mul", out, c(q))
    with pytest.raises(DerivationError, match="precision"):
        g.define(t.Defn(out), [a], "overflow")
    _coefficients(g, g.define(t.Defn(co("mul", x, c(8))), [a], "safe"))


def test_two_sided_law_requires_a_finite_intermediate_witness():
    g, h, x = _lift()
    u = x
    for q in (2**-8, 2**-8, 256, 256):
        u = co("mul", u, c(q))

    def skip(v):
        return co("add", v, co("pow", v, c(3)))

    v = co("add", co("sq", x), c(2))
    for q in (256, 256, 2**-14):
        v = co("mul", v, c(q))
    # Reverse overflow in the restored cubic; forward overflow in the scaled shift.
    for expr in (skip(u), v):
        with pytest.raises(DerivationError, match="precision"):
            g.define(t.Defn(expr), [h], "overflow")
    y = g.define(t.Defn(skip(x)), [h], "safe")
    _execution(g, h, y, lambda a: a + a**3)
    _coefficients(g, y)


def test_registry_partial_cannot_hide_a_flat_composite():
    g, h, x = _lift()
    for expr in (co("sub", c(-1), co("sq", x)), co("add", c(1), co("sq", x))):
        # Even the live shift needs a support-transfer law before crossing an opaque slope.
        with pytest.raises(DerivationError, match="registry boundary"):
            g.define(t.Defn(co("relu", expr)), [h], "shift")
    y = g.define(t.Defn(co("relu", co("neg", x))), [h], "reflected")
    _execution(g, h, y, lambda a: F.relu(-a))
    _coefficients(g, y)


def test_split_registry_partial_does_not_reset_the_reverse_seed():
    g, h, x = _lift()
    u = x
    for q in (2**-7, 2**-7, 128):
        u = co("mul", u, c(q))
    u = co("abs", u)
    for q in (128, 8):
        u = co("mul", u, c(q))
    for expr in (u, co("mul", co("abs", x), c(8))):
        with pytest.raises(DerivationError, match="registry boundary"):
            g.define(t.Defn(expr), [h], "split")
    y = g.define(t.Defn(co("abs", co("neg", x))), [h], "safe")
    _execution(g, h, y, torch.abs)
    _coefficients(g, y)


def test_flat_registry_leaves_need_a_support_law_after_composition():
    g, h, x = _lift()
    v = x
    for fn in ("abs", "sigmoid", "exp", "exp", "hardsigmoid"):
        v = co(fn, v)
    with pytest.raises(DerivationError, match="registry boundary"):
        g.define(t.Defn(v), [h], "saturated")
    a = g.act(h, "abs", "positive")
    # The reflected port is now rejected before the registered instruction binds.
    with pytest.raises(DerivationError, match="registry boundary"):
        g.define(t.Defn(co("relu", co("neg", x))), [a], "dead")


def test_separate_chart_applications_do_not_reset_the_reverse_seed():
    from tensor_engine.onset import onset
    g, h, x = _lift()
    out = x
    for q in (2**-7, 2**-7, 128):
        out = co("mul", out, c(q))
    a = g.act(g.define(t.Defn(out), [h], "inner"), "abs", "middle")
    y = g.define(t.Defn(co("mul", co("mul", x, c(128)), c(8))), [a], "outer")
    g.loss(g.linear(y, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(g)


def test_registration_cannot_hide_a_flat_output_at_a_readout():
    from tensor_engine.onset import onset
    g, h, x = _lift()
    a = g.define(t.Defn(co("sub", c(-1), co("sq", x))), [h], "negative")
    y = g.act(a, "relu", "dead")
    g.loss(g.linear(y, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="registry boundary"):
        onset(g)


def test_fusion_preserves_the_registry_input_range():
    g, h, x = _lift()
    a = g.act(h, "exp", "first")
    for expr in (co("exp", x), co("exp", co("identity", x))):
        with pytest.raises(DerivationError, match="bounded range|sub-Gaussian"):
            g.define(t.Defn(expr), [a], "outer")
    y = g.define(t.Defn(co("exp", co("identity", x))), [h], "safe")
    _coefficients(g, y)


def test_fixed_mean_correspondence_requires_the_core(monkeypatch):
    g, h, x = _lift()
    mean = t.Defn(t.red("mean", (t.P,), x))
    with monkeypatch.context() as no_core:
        no_core.setattr(core, "_LIB", None)
        with pytest.raises(DerivationError, match="core unavailable"):
            g.define(mean, [h], "bad")
    y = g.define(mean, [h], "safe")
    _execution(g, h, y, lambda a: a.mean(1))
    _coefficients(g, y)


def test_bounded_source_cannot_drop_flat_support_after_an_affine_chart():
    from tensor_engine.onset import onset

    def graph(bounded):
        g, h, x = _lift()
        a = g.act(h, "tanh", "bounded") if bounded else h
        b = g.define(t.Defn(co("sub", x, c(2))), [a], "shift")
        y = g.act(b, "relu", "relu")
        g.loss(g.linear(y, g.dim("out"), "last"))
        return g

    # A shift can leave the support of even a symmetric sub-Gaussian input.
    for bounded in (True, False):
        with pytest.raises(DerivationError, match="flat registry boundary"):
            onset(graph(bounded))


def test_uniform_affine_regions_transport_key_shift_invariance():
    from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER
    from tensor_engine.parameterization import Status
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("model", width=1)
    heads, hd = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q, k, v = (g.linear(h, (heads, hd), name) for name in ("W_q", "W_k", "W_v"))
    k = g.bias(k, "b_k")
    x = t.Input((t.B, t.P, *t.features(k.dims)), 0)
    k = g.define(t.Defn(co("add", x, c(1))), [k], "translated_keys")
    scores = g.contract(q, k, over=hd, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "att")
    g.loss(g.linear(g.reshape(o, (d,), "merge"), vocab, "unembed"))
    derived = derive_for(g, ADAM)
    rule = parameterize(derived, ADAM)["b_k"]
    assert (rule.status, rule.lr) == (Status.UNSTEPPED, None)
    assert derived.unstepped["b_k"] == (LOSS_INVARIANT_PARAMETER,)


def test_wrapped_range_claim_keeps_the_input_and_data_premises():
    from tensor_engine.assumptions import bounded_data

    def statements(wrapped):
        g, h, x = _lift()
        y = (g.define(t.Defn(co("exp", co("identity", x))), [h], "gate") if wrapped
             else g.act(h, "exp", "gate"))
        g.loss(g.linear(y, g.dim("out"), "head"))
        return derive_for(g, ADAM).stated

    direct, wrapped = statements(False), statements(True)
    premise, = (s for s in direct if s.name == "sub-Gaussian input at gate")
    assert "orthogonal" in premise.statement
    assert premise in wrapped and bounded_data("x") in wrapped


def test_tied_quadratic_cannot_supply_a_live_affine_gate():
    from tensor_engine.onset import onset
    g = Graph()
    one = g.dim("one", base_size=1)
    d = g.dim("hidden", width=1, base_size=8)
    h = g.linear(g.input("tokens", one), d, "embed")
    a = g.linear(h, one, "project", shared="embed")
    x = t.Input((t.B, t.P, *t.features(a.dims)), 0)
    b = g.define(t.Defn(co("sub", c(-1), x)), [a], "shift")
    y = g.act(b, "relu", "dead")
    g.loss(g.linear(y, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="flat registry boundary"):
        onset(g)


@pytest.mark.parametrize("expr", [
    lambda x: co("mul", x, c(.5)),
    lambda x: co("mul", c(.5), x),
    lambda x: co("div", x, c(2)),
])
@pytest.mark.parametrize("eps", [0., 1e-6])
def test_linear_scalars_keep_the_norm_gate_premises(expr, eps):
    from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER, NORM_EPS_NEGLIGIBLE
    from tensor_engine.parameterization import Status
    g, h, x = _lift()
    h = g.gain(h, "gate", ())
    y = g.define(t.Defn(expr(x)), [h], "half")
    g.loss(g.linear(g.norm(y, "norm", eps=eps), g.dim("out"), "last"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    rule = parameterize(d, ADAM)["gate"]
    assert (rule.status, rule.lr) == (Status.UNSTEPPED, None)
    rests = (NORM_EPS_NEGLIGIBLE,) if eps else ()
    assert d.unstepped["gate"] == (LOSS_INVARIANT_PARAMETER, *rests)


def test_joins_do_not_discharge_a_chart_support_obligation():
    from tensor_engine.onset import onset
    g, h, x = _lift()
    negative = g.define(t.Defn(co("sub", c(-1), x)), [h], "negative")
    positive = g.offset(h, "positive", value=1.)
    dead = g.act(g.mul(positive, negative, "product"), "relu", "dead")
    g.loss(g.linear(dead, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="flat registry boundary"):
        onset(g)


def test_unscoped_reads_cannot_drop_chart_support_on_raw_inputs():
    from tensor_engine.onset import eps_dominated, onset, zero_at_init
    g = Graph()
    h = g.input("x", g.dim("features", base_size=4), encoding="dense")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    y = g.define(t.Defn(co("sub", c(-1), co("sq", x))), [h], "negative")
    g.loss(g.linear(g.act(y, "relu", "dead"), g.dim("out"), "last"))
    for read in (zero_at_init, eps_dominated, onset):
        with pytest.raises(DerivationError, match="flat registry boundary"):
            read(g)


@pytest.mark.parametrize("expr", [
    lambda x: co("mul", x, c(.5)),
    lambda x: co("mul", c(.5), x),
    lambda x: co("div", x, c(2)),
])
def test_linear_scalars_preserve_the_clt_sum(expr):
    from tensor_engine import provenance

    def summed(write):
        g = Graph()
        n = g.dim("n", width=1)
        h = g.linear(g.input("x", g.dim("one", base_size=1), encoding="dense"), n, "W")
        x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
        h = (g.define(t.Defn(write(x)), [h], "scaled") if write else
             g.scale(h, Mono(), "scaled", base_factor=.5))
        h = g.act(h, "tanh", "h")
        g.loss(g.feature_reduce(h, (n,), (), "s", "sum", (2,), False))
        d = derive_for(g, ADAM)
        rule = parameterize(d, ADAM)["W"]
        undecided = [(s.at, s.reasons) for s in d.stated if s.name == provenance.UNDECIDED_SUMS.name]
        return (provenance.zero_mean("h", provenance.init_provenance(g)), d.scales["W"].sigma,
                rule.init_std, rule.multiplier, rule.lr, undecided)

    actual = summed(expr)
    assert actual == summed(None)
    assert actual[:2] == (True, Mono.of(width="-1/2")) and not actual[-1]
    # A fixed offset survives even as W shrinks. The unnormalised sum cannot stay O(1).
    from tensor_engine.solve import Infeasible
    with pytest.raises(Infeasible, match="s is O.*at init"):
        summed(lambda x: co("add", x, c(1)))
    # Suppress the decision to plant an actual site-specific premise.
    from tests.test_provenance import undecided_reductions
    with undecided_reductions():
        assert summed(expr)[-1] == [(("s",), ("s: along n",))]


def test_a_fresh_draw_does_not_discharge_upstream_chart_support():
    from tensor_engine.onset import onset
    g, h, x = _lift()
    a = g.define(t.Defn(co("sub", x, co("mul", x, c(2)))), [h], "opposite")
    p = g.mul(h, a, "product")
    z = g.linear(p, h.dims, "fresh")
    g.loss(g.linear(g.act(z, "relu", "after_join"), g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="flat registry boundary at after_join"):
        onset(g)


def test_later_sweeps_cannot_assume_a_fresh_sign_flip():
    from tensor_engine.onset import onset
    g, h, x = _lift()
    u = g.linear(h, h.dims, "u", zero_init=True)
    z = g.linear(u, u.dims, "w")
    b = g.define(t.Defn(co("sub", x, co("neg", x))), [z], "scaled")
    y = g.add(z, g.act(b, "relu", "dead"), "live")
    g.loss(g.linear(y, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="flat registry boundary at dead"):
        onset(g)


def test_later_unknown_value_cannot_reuse_a_uniform_start():
    from tensor_engine.onset import onset
    g, h, x = _lift()
    z = g.linear(h, h.dims, "zero", zero_init=True)
    b = g.act(z, "tanh", "bounded")
    shifted = g.define(t.Defn(co("add", x, c(-2))), [b], "shift")
    y = g.add(z, g.act(shifted, "relu", "dead"), "live")
    g.loss(g.linear(y, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="flat registry boundary"):
        onset(g)


def test_standalone_queries_keep_live_chart_values():
    from tensor_engine.onset import eps_dominated, onset, zero_at_init
    from tensor_engine.provenance import init_provenance
    g, h, x = _lift()
    y = g.define(t.Defn(co("mul", x, c(.5))), [h], "scaled")
    g.loss(g.linear(y, g.dim("out"), "last"))
    assert not zero_at_init(g)[1]["scaled"] and not eps_dominated(g)
    assert onset(g).update == {"lift": 1, "last": 1}
    assert "scaled" not in init_provenance(g).zeros


def test_shared_prefix_is_walked_once_without_recursive_flip_search(monkeypatch):
    from tensor_engine.onset import zero_at_init
    from tensor_engine.defn import regions
    g, h, x = _lift()
    for i in range(1100):
        h = g.scale(h, Mono(), f"s{i}", base_factor=1.)
    sweeps = []
    real = regions._upstream

    def track(source, known):
        order = real(source, known)
        if source.producer not in known:
            sweeps.append([])
        sweeps[-1].extend(order)
        return order

    monkeypatch.setattr(regions, "_upstream", track)
    prefix = list(g.ops)
    for i in range(4):
        g.define(t.Defn(co("mul", x, c(.5))), [h], f"region{i}")
    zero_at_init(g)
    # forward_sweep revisits the graph to confirm its fixed point, invalidating live facts.
    assert sweeps == [prefix, prefix]



def test_standalone_chart_paths_reset_at_exact_zero_edges():
    from tensor_engine.onset import zero_at_init

    def graph():
        g, h, x = _lift()
        b = g.define(t.Defn(co("sq", x)), [h], "square")
        z = g.linear(b, b.dims, "bridge")
        y = g.act(g.act(z, "sigmoid", "gate"), "relu", "tail")
        g.loss(g.linear(y, g.dim("out"), "last"))
        return g

    g = graph()
    for _ in range(2):
        with pytest.raises(DerivationError, match="flat registry boundary at tail"):
            zero_at_init(g)
        assert zero_at_init(g, zero={"bridge"}) == zero_at_init(graph(), zero={"bridge"})


def test_shared_pullback_comes_from_the_profile_query(monkeypatch):
    from tensor_engine.defn import diff, regions

    # Corrupt the general term differentiator. The chart and both unit moments must be independent of it.
    partial = diff.partial
    monkeypatch.setattr(diff, "partial", lambda n, i: c(0) if n.fn == "mul" else partial(n, i))
    g, h, x = _lift()
    u = co("add", x, co("sq", x))
    y = g.define(t.Defn(co("mul", u, co("add", c(1), u))), [h], "shared")
    op = y.producer
    monkeypatch.setattr(diff, "partial", partial)
    _execution(g, h, y, lambda a: (a+a*a)*(1+a+a*a))
    g2, h2, x2 = _lift()
    v = co("add", x2, co("sq", x2))
    other = g2.define(t.Defn(co("add", v, co("pow", v, c(2)))), [h2], "expanded")
    assert regions.profile(of(op).defn(op).out, h) == regions.profile(of(other.producer).defn(other.producer).out, h2)
    for s in (Mono.of(width=-1), Mono.of(width=1)):
        grad = Mono.of(depth=1)
        assert rules.backward(op, [s], grad, None, None, Assumptions()) == rules.backward(
            other.producer, [s], grad, None, None, Assumptions())
    assert _coefficients(g, y) == _coefficients(g2, other)


@pytest.mark.parametrize("outer", ["relu", "exp"])
def test_equivalent_reflected_ports(outer):
    def read(wrap):
        g, h, x = _lift()
        return _coefficients(g, g.define(t.Defn(co(outer, wrap(x))), [h], "reflected"))
    assert read(lambda x: co("neg", x)) == read(lambda x: co("mul", c(-1), x))


def test_registered_and_expanded_silu_inside_a_square():
    def read(gate):
        g, h, x = _lift()
        y = g.define(t.Defn(co("sq", gate(x))), [h], "gate")
        _execution(g, h, y, lambda a: F.silu(a).square())
        return _coefficients(g, y)
    assert read(lambda x: co("silu", x)) == read(lambda x: co("mul", x, co("sigmoid", x)))


def test_weighted_chart_obligations_name_growth_and_sides():
    g, h, x = _lift()
    cube = g.define(t.Defn(co("add", x, co("pow", x, c(3)))), [h], "skip")
    gate = g.define(t.Defn(co("mul", x, co("sigmoid", x))), [h], "gate")
    def law(y):
        return next(s for s in of(y.producer).stated(y.producer) if s.name == f"scalar support at {y.name}")
    # x + x³ and 1 + 3x² require sixth and fourth moments even near zero.
    assert "shrinking value: moment 6" in law(cube).statement
    assert "shrinking slope: moment 4" in law(cube).statement
    assert "growing value: moment 2, signs +" in law(gate).statement
    assert "each onset sweep" in law(gate).statement


def test_scalar_fanout_executes_a_shared_prefix_once():
    _, _, x = _lift()
    other = t.Input(x.labels, 1)
    u = x
    for _ in range(8):
        u = co("sin", u)
    branches = [co("add", co("add", u, c(i)), other) for i in range(1, 5)]
    out = co("add", co("add", *branches[:2]), co("add", *branches[2:]))
    from tensor_engine.defn.rules import read
    seen, pending = set(), [read(out)]
    while pending:
        r = pending.pop()
        if r not in seen:
            seen.add(r)
            pending.extend(r.operands)
    producer, = (r for r in seen if r.source is u)
    consumers = {r.source for r in seen if producer in r.operands}
    assert consumers == {branch.args[0] for branch in branches}


@pytest.mark.parametrize("shift", [lambda x: co("add", c(-.5), x), lambda x: co("sub", x, c(.5))])
def test_split_gate_does_not_replace_a_cancelled_mean_with_a_unit_atom(shift):
    from tensor_engine import measurable

    g, h, x = _lift()
    gate = g.act(h, "sigmoid", "gate")
    named = g.offset(gate, "named", value=-.5)
    assert measurable.offset_mean(measurable.analyse(g), named.producer) is False
    split = g.define(t.Defn(shift(x)), [gate], "split")
    with pytest.raises(DerivationError, match="cancellation"):
        _coefficients(g, split)
    g, h, x = _lift()
    fused = g.define(t.Defn(shift(co("sigmoid", x))), [h], "fused")
    _execution(g, h, fused, lambda z: z.sigmoid() - .5)
    _coefficients(g, fused)


def test_closed_diamond_key_records_each_operation_once():
    g, h, x = _lift()
    u = c(2)
    for _ in range(10):
        u = co("sqrt", co("add", u, u))
    y = g.define(t.Defn(co("mul", x, u)), [h], "diamond")
    g.canonical_classes()
    assert repr(g._content_key()).count("fn='sqrt'") == len([n for n in t.walk(u) if isinstance(n, t.Co) and n.fn == "sqrt"])
    _execution(g, h, y, lambda z: 2*z)


def test_cross_region_closed_fanout_needs_shared_execution():
    g, h, x = _lift()
    other = g.linear(h, h.dims, "second")
    u = co("sqrt", c(2))
    out = co("add", co("mul", x, u), co("mul", t.Input(x.labels, 1), u))
    with pytest.raises(DerivationError, match="shared closed scalar"):
        g.define(t.Defn(out), [h, other], "fanout")
    assert "fanout" not in g.tensors


@pytest.mark.parametrize("expr,scale", [
    (lambda x: co("div", x, c(-2)), .5),
    (lambda x: co("mul", c(-.5), x), .5),
    (lambda x: co("neg", co("identity", x)), 1.),
])
def test_cancelled_join(expr, scale):
    g, h, x = _lift()
    negative = g.define(t.Defn(expr(x)), [h], "opposite")
    positive = h if scale == 1 else g.scale(h, Mono(), "positive", base_factor=scale)
    y = g.add(negative, positive, "dead")
    g.loss(g.linear(y, g.dim("out", base_size=3), "last"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    params = parameterize(d, ADAM)
    assert set(params) == {"lift", "last"}
    for param in params.values():
        assert any("identically zero" in reason for reason in param.refused)


@pytest.mark.parametrize("expr,power", [
    (lambda x: co("mul", x, x), 2),
    (lambda x: co("sq", x), 2),
    (lambda x: co("pow", x, c(2)), 2),
    (lambda x: co("pow", x, c(3)), 3),
    (lambda x: co("add", co("sq", x), co("mul", c(2), co("pow", x, c(2)))), 2),
])
def test_homogeneous_region_before_rms(expr, power):
    from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER
    from tensor_engine.parameterization import Status
    # The normalized direction is independent of every positive scalar gain.
    a = torch.tensor(1.25, dtype=torch.float64, requires_grad=True)
    v = (a * torch.arange(-3, 5, dtype=a.dtype)) ** power
    normalized = v / v.square().mean().sqrt()
    grad, = torch.autograd.grad(normalized.sum(), a)
    torch.testing.assert_close(grad, torch.zeros_like(a))
    g, h, x = _lift()
    gain = g.gain(h, "gate", ())
    y = g.define(t.Defn(expr(x)), [gain], "region")
    g.loss(g.linear(g.norm(y, "norm", eps=0.), g.dim("out"), "last"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    rule = parameterize(d, ADAM)["gate"]
    assert (rule.status, rule.lr) == (Status.UNSTEPPED, None)
    assert d.unstepped["gate"] == (LOSS_INVARIANT_PARAMETER,)


def test_deep_region_forward_and_statements():
    from tests.test_claims_elementwise import _Ctx
    g, h, x = _lift()
    for i in range(1100):
        h = g.scale(h, Mono(), f"s{i}", base_factor=1.)
    op = g.define(t.Defn(co("mul", x, c(.5))), [h], "chart").producer
    width = Mono.of(width=1)
    assert rules.forward(op, [width], None, _Ctx()) == [width]
    assert set(of(op).assumes) <= set(of(op).stated(op))


def test_affine_join_keeps_the_intercept():
    g, h, x = _lift()
    shifted = co("div", co("add", x, c(2)), c(-2))
    negative = g.define(t.Defn(shifted), [h], "opposite")
    positive = g.offset(g.scale(h, Mono(), "half", base_factor=.5), "positive", value=1.)
    y = g.add(negative, positive, "dead")
    _execution(g, h, y, lambda a: a - a)
    g.loss(g.linear(y, g.dim("out", base_size=3), "last"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert "identically zero" in " ".join(parameterize(d, ADAM)["lift"].refused)


def test_chart_actions_are_not_leading_terms(monkeypatch):
    x = t.Input((t.B,), 0)
    # Both asymptotes can be monomials without giving a global dilation identity.
    assert core.chart_action(co("add", x, co("sq", x))) == (None, None)
    expr = co("div", co("neg", x), c(2))
    assert core.chart_action(expr) == ((Fraction(-1, 2), 0), 1)
    monkeypatch.setattr(core, "_LIB", None)
    assert core.chart_action(expr) == (None, None)


def test_deep_shifted_mean_refuses_without_recursion():
    from tests.test_claims_elementwise import _Ctx
    g, h, x = _lift()
    for i in range(1100):
        h = g.offset(h, f"s{i}", value=.5)
    op = g.define(t.Defn(co("sub", x, c(2))), [h], "chart").producer
    with pytest.raises(DerivationError, match="cancellation law"):
        rules.forward(op, [Mono()], None, _Ctx())


def test_unknown_dilation_is_only_required_by_an_actual_scale_invariance():
    g, h, x = _lift()
    gain = g.gain(h, "gate", ())
    y = g.define(t.Defn(co("add", co("sq", x), x)), [gain], "mixed")
    g.loss(g.linear(g.norm(y, "norm", eps=0.), g.dim("out"), "last"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="exact dilation law"):
        derive_for(g, ADAM)


def _fresh_map(monkeypatch, g, h, expr):
    from tensor_engine.defn import regions, rules as instructions
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine.primitives.base import Primitive, Sums
    from tensor_engine.primitives.pointwise import Pointwise, Region

    class ScalarMap(Primitive):
        kind = "scalar_map_probe"
        transfer = instructions.summary(regions.transfer, 1)
        rule_set = instructions.declare(kind, transfer)[0]
        assumes = transfer.assumes
        claims = rule_set.claims()
        sums = Sums.NONE
        sums_operands = False
        unit_constant = False
        defn = Pointwise.defn  # identical term execution, no inherited hooks

    primitive = ScalarMap()
    monkeypatch.setitem(PRIMITIVES, primitive.kind, primitive)
    x = t.Input(t.laid_out(h, t.features(h.dims)), 0)
    return g._op(primitive.kind, (h,), h.dims, "region", region=Region(expr(x)))


@pytest.mark.parametrize("expr", [
    lambda x: co("pow", x, c(2)),
    lambda x: co("pow", co("add", c(1), co("pow", x, c(4))), c(.25)),
    lambda x: co("sq", co("sub", co("sigmoid", x), c(.5))),
])
def test_fresh_map_cannot_train_through_a_uniform_saddle(monkeypatch, expr):
    from tensor_engine.defn.run import interpret
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    y = _fresh_map(monkeypatch, g, h, expr)
    z = torch.zeros(1, 1, 3, requires_grad=True)
    op = y.producer
    ctx = Context(lambda _: 3, lambda _: 3, lambda _: 1., lambda _: 1., lambda _: 1., lambda _: 1, {}, dtype=z.dtype)
    result = interpret(of(op).defn(op), op, [z], None, ctx)
    assert not torch.autograd.grad(result.sum(), z)[0].any()
    g.loss(g.linear(y, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="uniform-input onset"):
        derive_for(g, ADAM)


def test_fresh_map_needs_the_core_even_for_a_registry_leaf(monkeypatch):
    g, h, _ = _lift()
    op = _fresh_map(monkeypatch, g, h, lambda x: co("tanh", x)).producer
    from tensor_engine import provenance
    rule = of(op)
    source = provenance.source(h.name)
    assert rule.init_parity(op, [source], None) == source
    assert rule.carried(op) == op.inputs
    monkeypatch.setattr(core, "_LIB", None)
    for hook in (rule.carried, rule.dependence):
        with pytest.raises(DerivationError, match="core unavailable"):
            hook(op)


def test_matching_signs_at_small_values_do_not_establish_oddness(monkeypatch):
    from tensor_engine import provenance
    g, h, _ = _lift()
    # x + relu(x-3) has odd values on [-3,3] but f(4) + f(-4) = 1.
    op = _fresh_map(monkeypatch, g, h, lambda x: co("add", x, co("relu", co("sub", x, c(3))))).producer
    source = provenance.source(h.name)
    assert of(op).init_parity(op, [source], None) == provenance.par_generic(source)


@pytest.mark.parametrize("expr,reference,named", [
    pytest.param(lambda x: co("div", c(1), co("add", c(2), co("sq", co("sub", x, c(.5))))),
                 lambda x: 1/(2+(x-.5)**2), None, id="shifted_cauchy_kernel"),
    pytest.param(lambda x: co("pow", co("add", c(1), co("pow", x, c(4))), c(.25)),
                 lambda x: (1+x**4)**.25, None, id="quartic_soft_modulus"),
    pytest.param(lambda x: co("sq", co("sub", co("sq", x), c(1))),
                 lambda x: x**4-2*x*x+1, None, id="double_well"),
    pytest.param(lambda x: co("div", x, co("add", co("exp", co("neg", x)), c(1))),
                 F.silu, "silu", id="silu_denominator_order"),
    pytest.param(lambda x: co("sub", c(0), co("sin", co("mul", x, c(-1)))),
                 torch.sin, "sin", id="sine_reflected_product"),
    pytest.param(lambda x: co("add", co("mul", c(.5), co("tanh", co("mul", x, c(.5)))), c(.5)),
                 torch.sigmoid, "sigmoid", id="sigmoid_distributed"),
])
def test_unary_map_base_rules(expr, reference, named, monkeypatch):
    """A fresh kind only declares the scalar transfer and supplies its executed term."""
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, expr)
    primitive = of(y.producer)
    op = y.producer
    _execution(g, h, y, reference)
    actual = _coefficients(g, y)
    # The lift has unit-scale Gaussian entries. A fixed scalar with nonzero finite value
    # and slope moments changes neither width order nor either linear layer's update order.
    g, h, _ = _lift()
    assert actual == _coefficients(g, g.act(h, named or "identity", "named"))
    monkeypatch.setattr(core, "_LIB", None)
    for hook in (primitive.own_stated, primitive.carried, primitive.dependence):
        with pytest.raises(DerivationError, match="core unavailable"):
            hook(op)
    with pytest.raises(DerivationError, match="core unavailable"):
        primitive.init_parity(op, [{}], None)
    assert not primitive.rescaling(op).degrees and primitive.rescaling(op).missing_law


def test_declared_transfer_survives_copy(monkeypatch):
    g, h, x = _lift()
    op = g.define(t.Defn(co("add", x, c(1))), [h], "shift").producer
    p = of(op)
    before = p.own_stated(op)
    assert any("scalar support" in s.name for s in before)
    monkeypatch.setattr(p, "rule_set", replace(p.rule_set))
    assert p.own_stated(op) == before
    assert p.rescaling(op).missing_law
    with pytest.raises(DerivationError, match="registered instruction"):
        _coefficients(g, op.output)


@pytest.mark.parametrize("native", [True, False])
def test_unary_map_refuses_cross_coordinate_reads(monkeypatch, native):
    from tensor_engine.defn.run import Interpreted, interpret
    from tensor_engine.primitives.base import Primitive
    g = Graph()
    d = g.dim("d", base_size=2)
    a = g.input("a", (d, d), encoding="dense")
    b = g.input("b", (d, d), encoding="dense")
    i, j = t.features(a.dims)
    x = t.Input((t.B, t.P, i, j), 0)
    y = t.Input((t.B, t.P, j, i), 1)
    pair, single = g.add(a, b).producer, g.act(a, "relu").producer
    values = torch.tensor([[[[1., 3.], [2., 4.]]]])
    ctx = Context(lambda _: 2, lambda _: 2, lambda _: 1., lambda _: 1., lambda _: 1., lambda _: 1, {},
                  dtype=values.dtype)
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    for op, out, args, expected in (
        (pair, co("add", x, y), [values, values], values + values.mT),
        (single, co("winner", x, co("ones_like", x), attr=(j,)), [values],
         (values == values.amax(-1, keepdim=True)).float()),
        (single, t.Co((t.B, t.P, j, i), "neg", (x,)), [values], -values.mT),
        (single, co("slope", x, attr=("clamp", torch.tensor([0., 2.]))),
         [torch.ones_like(values)], torch.tensor([[[[1., 0.], [1., 0.]]]])),
    ):
        p = Primitive()
        p.kind = "map_probe"
        p.defn = lambda op: t.Defn(out, Interpreted(op, out))
        torch.testing.assert_close(interpret(p.defn(op), op, args, None, ctx), expected)
        for hook in (p.carried, p.dependence):
            with pytest.raises(DerivationError, match="coordinate"):
                hook(op)

    out = co("tanh", replace(x, index=len(single.inputs)))
    with pytest.raises(DerivationError, match="coordinate"):
        p.carried(single)
    from tensor_engine import torch_ops
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "tanh", lambda z: z.roll(1, -1))
    out = co("tanh", x)
    with pytest.raises(DerivationError, match="replacement of tanh" if native else "core unavailable"):
        p.dependence(single)


@pytest.mark.parametrize("alias,original,options", [
    ("identity@0.3", "sigmoid", {}),
    ("neg", "leaky_relu", {"negative_slope": .3}),
    ("clamp", "tanh", {}),
])
def test_registry_name_is_not_an_arithmetic_certificate(monkeypatch, alias, original, options):
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.parameterization import Status
    from tests.patching import register_activation

    def key_rule(fn):
        g = Graph()
        vocab, d = g.dim("vocab"), g.dim("model", width=1)
        heads, hd = g.dim("heads", width=1), g.dim("head_dim")
        h = g.linear(g.input("tokens", vocab), d, "embed")
        q, k, v = (g.linear(h, (heads, hd), name) for name in ("W_q", "W_k", "W_v"))
        k = g.act(g.bias(k, "b_k"), fn, "keys", **options)
        scores = g.contract(q, k, over=hd, name="scores", scale=None, free_axes=("width",))
        o = g.attend(g.softmax(scores, "probs"), v, "att")
        g.loss(g.linear(g.reshape(o, (d,), "merge"), vocab, "unembed"))
        return parameterize(derive_for(g, ADAM), ADAM)["b_k"]

    from tensor_engine import torch_ops
    from tensor_engine.activations import key
    assert key_rule(original).status == Status.STEPPED
    register_activation(monkeypatch, alias, ACTIVATIONS[original], original)
    b = torch.tensor(0., requires_grad=True)
    keys = torch_ops.act(torch.tensor([-2., 1.]) + b, key(alias, options))
    assert torch.autograd.grad(keys.softmax(0)[0], b)[0] != 0
    with pytest.raises(DerivationError, match="unambiguous registration"):
        key_rule(alias)


def test_uniform_map_binds_registry_parameters(monkeypatch):
    from tensor_engine.defn import scalar
    from tensor_engine.defn.run import interpret
    g, h, x = _lift()
    op = g.act(h, "tanh").producer
    assert not core.uniform_map("1 1 2 in 0 _ 0 0 0 co ? 1 0 1 0 1 0")
    a, b = co("leaky_relu@0.2", x), co("leaky_relu@0.8", x)
    out = t.Defn(co("sub", a, b))
    z = torch.linspace(-1, 1, 8).reshape(1, 1, 8)
    torch.testing.assert_close(interpret(out, op, [z], None, None), F.leaky_relu(z, .2)-F.leaky_relu(z, .8))
    ask = core.uniform_map

    def audit(wire):
        assert {a.fn, b.fn} <= set(wire.split())
        return ask(wire)

    with monkeypatch.context() as patch:
        patch.setattr(core, "uniform_map", audit)
        assert scalar.uniform_map(op, out)


def test_nondefault_family_member_preserves_structural_zero():
    from tensor_engine.onset import DegenerateInit
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    y = g.act(h, "leaky_relu", negative_slope=.2)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    with pytest.raises(DegenerateInit):
        derive_for(g, ADAM)


def test_registry_cannot_replace_the_interpreters_arithmetic(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    from tests.patching import register_activation
    g, h, _ = _lift()
    op = _fresh_map(monkeypatch, g, h, lambda x: co("sq", x)).producer
    register_activation(monkeypatch, "sq", ACTIVATIONS["identity"], "identity")
    p = of(op)
    z = torch.tensor([[[-2., 2.]]])
    torch.testing.assert_close(p.run(op, [z], None, None), z.square())
    with pytest.raises(DerivationError, match="unambiguous registration"):
        p.odd_slots(op)
    with pytest.raises(DerivationError, match="unambiguous registration"):
        _coefficients(g, op.output)


def test_unbound_map_executor_cannot_borrow_coordinates(monkeypatch):
    g, h, _ = _lift()
    op = _fresh_map(monkeypatch, g, h, lambda x: co("sin", x)).producer
    p = of(op)
    declaration = p.defn

    def wrong(xs, w, ctx):
        z, = xs
        return z.mean(-1, keepdim=True).expand_as(z)

    monkeypatch.setattr(p, "defn", lambda op: replace(declaration(op), executes_as=wrong))
    z = torch.tensor([[[1., 3.]]])
    assert not torch.equal(p.run(op, [z], None, None), z.sin())
    with pytest.raises(DerivationError, match="coordinate"):
        _coefficients(g, op.output)


@pytest.mark.parametrize("expr", [lambda x: co("identity", x), lambda x: co("add", x, c(1))])
def test_unavailable_map_evidence_does_not_survive_warming(monkeypatch, expr):
    from tensor_engine.primitives.base import FEATURES, SCALE, passes
    from tensor_engine.uniform_value import ZERO_VALUE
    g, h, _ = _lift()
    op = _fresh_map(monkeypatch, g, h, expr).producer
    p = of(op)
    out = frozenset({FEATURES, SCALE})
    assert FEATURES in p.invariance(op, out, [frozenset()])[0]
    monkeypatch.setattr(core, "_LIB", None)
    assert p.invariance(op, out, [frozenset()]) == [passes(out)]
    for v in (ZERO_VALUE, None):
        with pytest.raises(DerivationError, match="core unavailable|uniform-input onset"):
            p.forward_value(op, [v], None)


def test_fresh_affine_map_matches_shipped_uniform_start(monkeypatch):
    def coefficients(fresh):
        g = Graph()
        d = g.dim("hidden", width=1)
        h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)

        def shift(x):
            return co("add", x, c(1))

        x = t.Input(t.laid_out(h, t.features(h.dims)), 0)
        y = (_fresh_map(monkeypatch, g, h, shift) if fresh else g.define(t.Defn(shift(x)), [h], "region"))
        g.loss(g.linear(y, g.dim("out"), "last"))
        from tests.test_generality import derive
        return derive(g)[2]

    assert coefficients(False) == coefficients(True)


@pytest.mark.parametrize("replacement", [True, False])
def test_unbound_registry_member_cannot_decide_onset(monkeypatch, replacement):
    from tensor_engine import torch_ops
    from tensor_engine.activations import ACTIVATIONS
    from tests.patching import register_activation
    name = "leaky_relu" if replacement else "neg"
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    if not replacement:
        register_activation(monkeypatch, name, ACTIVATIONS["leaky_relu"], "leaky_relu")
        with pytest.raises(DerivationError, match="unambiguous registration"):
            y = g.act(h, name, negative_slope=.3)
            g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
            derive_for(g, ADAM)
        return
    y = g.act(h, name, negative_slope=.3)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    op = y.producer
    assert of(op).forward_zero(op, [True], None)
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "leaky_relu@0.3", torch.sigmoid)
    a, b = torch.zeros(3, 5, requires_grad=True), torch.zeros(5, 2, requires_grad=True)
    out = of(op).run(op, [torch.ones(2, 3) @ a], None, None) @ b
    da, db = torch.autograd.grad(out.sum(), (a, b))
    assert not da.any() and db.any()
    with pytest.raises(DerivationError, match="replacement|unambiguous"):
        of(op).forward_zero(op, [True], None)
    with pytest.raises(DerivationError, match="replacement|unambiguous"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("malformed", [
    lambda x: co("sin", replace(x, labels=x.labels[2:])),
    lambda x: co("add", x, t.Co(x.labels, "cos", (c(1),))),
])
def test_map_needs_physical_placement_at_every_node(monkeypatch, malformed):
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, malformed)
    with pytest.raises(DerivationError, match="coordinate|labelled"):
        _coefficients(g, y)


def test_dynamic_registration_requires_the_current_executor(monkeypatch):
    from tensor_engine import torch_ops
    from tensor_engine.activations import ACTIVATIONS
    from tests.patching import register_activation
    name = "dynamic_gate"
    register_activation(monkeypatch, name, ACTIVATIONS["identity"], "identity")
    g, h, _ = _lift()
    y = g.act(h, name)
    # A table materialized before the registration changed still executes the sigmoid.
    monkeypatch.setitem(torch_ops.ACTIVATIONS, name, torch.sigmoid)
    op = y.producer
    assert of(op).run(op, [torch.tensor(0.)], None, None).item() == .5
    with pytest.raises(DerivationError, match="replacement"):
        of(op).odd_slots(op)
    with pytest.raises(DerivationError, match="replacement"):
        _coefficients(g, y)


def test_declared_transfer_cannot_lose_its_assumptions(monkeypatch):
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, lambda x: co("sq", co("sub", co("sq", x), c(1))))
    monkeypatch.setattr(of(y.producer), "assumes", ())
    with pytest.raises(DerivationError, match="declared transfer"):
        _coefficients(g, y)


@pytest.mark.parametrize("direct", [True, False])
def test_transfer_construction_preserves_chart_obligations(monkeypatch, direct):
    g, h, _ = _lift()
    gain = g.gain(h, "gate", ())
    y = _fresh_map(monkeypatch, g, gain, lambda x: co("add", co("sq", x), x))
    p = of(y.producer)
    if direct:
        monkeypatch.setattr(p, "rule_set", p.transfer.rule_set(p.kind))
    assert CHART_LAW in p.own_stated(y.producer)
    g.loss(g.linear(g.norm(y, "norm", eps=0.), g.dim("out"), "last"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="exact dilation law"):
        derive_for(g, ADAM)
    monkeypatch.setattr(p, "assumes", ())
    with pytest.raises(DerivationError, match="declared transfer"):
        p.own_stated(y.producer)


@pytest.mark.parametrize("name", ["sign", "erf"])
def test_runtime_activation_cannot_borrow_a_certificate(monkeypatch, name):
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.defn import scalar
    from tests.patching import register_activation
    register_activation(monkeypatch, name, ACTIVATIONS["sigmoid"], "sigmoid")
    g, h, _ = _lift()
    op = g.act(h, name).producer
    rule = of(op)
    assert rule.run(op, [torch.tensor(0.)], None, None).item() == .5
    assert "co registered:" + name + " " in scalar.guarded(op, rule.defn(op))
    assert not rule.odd_slots(op)


def test_same_executor_cannot_borrow_a_parity_program(monkeypatch):
    from tensor_engine import provenance
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.primitives.base import FEATURES
    g, h, _ = _lift()
    op = _fresh_map(monkeypatch, g, h, lambda x: co("relu", x)).producer
    p = of(op)
    source = provenance.source(h.name)
    monkeypatch.setitem(ACTIVATIONS, "relu", replace(ACTIVATIONS["relu"], preserves_values=True,
                                                      program=ACTIVATIONS["identity"].program))
    z = torch.tensor([[[-1., 1.]]])
    torch.testing.assert_close(p.run(op, [z], None, None), z.relu())
    with pytest.raises(DerivationError, match="coordinate|contract"):
        p.init_parity(op, [source], None)
    assert p.invariance(op, frozenset({FEATURES}), [frozenset()]) == [frozenset()]


def test_transfer_obligations_cannot_be_stripped(monkeypatch):
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, lambda x: co("sin", x))
    rule = of(y.producer).rule_set
    assert rule.source is not None
    with pytest.raises(ValueError, match="transfer"):
        replace(rule, source=None)


@pytest.mark.parametrize("registered", [True, False])
def test_unproved_onset_does_not_activate_a_saddle(monkeypatch, registered):
    from tensor_engine.activations import ACTIVATIONS
    from tests.patching import register_activation
    name = "opaque_identity" if registered else "relu"
    if registered:
        register_activation(monkeypatch, name, ACTIVATIONS["identity"], "identity")
    else:
        monkeypatch.setitem(ACTIVATIONS, name, replace(ACTIVATIONS[name], derivative_at_zero=1.))
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    y = g.act(h, name)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=registered))
    a = torch.zeros(3, 5, requires_grad=True)
    b = torch.full((5, 2), 0. if registered else 1., requires_grad=True)
    out = of(y.producer).run(y.producer, [torch.ones(2, 3) @ a], None, None) @ b
    assert not any(v.any() for v in torch.autograd.grad(out.sum(), (a, b)))
    with pytest.raises(DerivationError, match="onset"):
        derive_for(g, ADAM)


def test_hand_expressions_do_not_satisfy_an_interpreted_transfer(monkeypatch):
    from tensor_engine.rulelang import RuleSet
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, lambda x: co("sin", x))
    p = of(y.producer)
    r = p.rule_set
    monkeypatch.setattr(p, "rule_set", RuleSet(r.name, r.forward, r.delta, r.backward))
    with pytest.raises(DerivationError, match="instruction transfer"):
        _coefficients(g, y)


def test_opaque_registration_needs_an_onset_law_away_from_zero(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    from tests.patching import register_activation
    register_activation(monkeypatch, "opaque_rectifier", ACTIVATIONS["relu"], "relu")
    g = Graph()
    h = g.zero(g.input("x", g.dim("in"), encoding="dense"))
    y = g.act(g.offset(h, "shift", value=-1.), "opaque_rectifier")
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    with pytest.raises(DerivationError, match="onset"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("override", ["instance", "class", "onset", "assumptions", "conditional"])
def test_interpreted_map_checks_the_effective_methods(monkeypatch, override):
    from tensor_engine.primitives.base import Primitive
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, lambda x: co("sin", x))
    p = of(y.producer)
    if override in ("instance", "class"):
        def wrong(self, op, xs, w, ctx):
            z, = xs
            return z.mean(-1, keepdim=True).expand_as(z)

        if override == "instance":
            monkeypatch.setattr(p, "run", wrong.__get__(p))
        else:
            monkeypatch.setattr(type(p), "run", wrong)
        z = torch.tensor([[[1., 3.], [1., 5.]]])
        assert not torch.equal(p.run(y.producer, [z], None, None), z.sin())
    elif override == "onset":
        monkeypatch.setattr(type(p), "forward_value", Primitive._standard_forward_value)
    else:
        monkeypatch.setattr(p, "own_stated", lambda op, assumptions=None:
                            p.assumes if override == "conditional" else ())
    with pytest.raises(DerivationError, match="interpreted"):
        _coefficients(g, y)


def test_uniform_map_checks_the_recorded_output_layout():
    g, h, x = _lift()
    y = g.define(t.Defn(co("add", x, c(1))), [h], "shift")
    batch, position, feature = h.physical_layout
    y.layout = (batch, feature, position)
    with pytest.raises(DerivationError, match="coordinate"):
        _coefficients(g, y)


def test_approximate_odd_program_does_not_certify_an_odd_activation(monkeypatch):
    import numpy as np
    from tensor_engine import provenance
    from tensor_engine.activations import ACTIVATIONS
    from tests.patching import register_activation
    reg = replace(ACTIVATIONS["tanh"], torch=lambda x: torch.tanh(x)-.125, numpy=lambda x: np.tanh(x)-.125,
                  program_excess=.125, reflection=-.25, zero_at_zero=False, gaussian_mean_nonzero=True)
    register_activation(monkeypatch, "shifted_tanh", reg, "tanh")
    g, h, _ = _lift()
    op = g.act(h, "shifted_tanh").producer
    p = of(op)
    assert p.run(op, [torch.tensor(0.)], None, None).item() != 0
    assert not p.odd_slots(op)
    source = provenance.source(h.name)
    assert p.init_parity(op, [source], None) == provenance.par_generic(source)


def test_interpreted_transfer_cannot_be_shadowed(monkeypatch):
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    y = _fresh_map(monkeypatch, g, h, lambda x: co("pow", x, c(2)))
    monkeypatch.setattr(of(y.producer), "_transfer", lambda *args: None, raising=False)
    g.loss(g.linear(y, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="uniform-input onset"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("reader,wrong", [
    ("_standard_stated", ()), ("linear_inputs", (0,)), ("value_preserving_inputs", (0,)),
    ("affine", True), ("odd_slots", (0,)),
])
def test_interpreted_facts_cannot_be_replaced_by_helpers(monkeypatch, reader, wrong):
    g, h, _ = _lift()
    gain = g.gain(h, "gate", ())
    y = _fresh_map(monkeypatch, g, gain, lambda x: co("add", co("sq", x), c(1)))
    g.loss(g.linear(g.norm(y, "norm", eps=0.), g.dim("out"), "last"), CROSS_ENTROPY)
    monkeypatch.setattr(of(y.producer), reader, lambda *args: wrong)
    with pytest.raises(DerivationError, match="interpreted"):
        derive_for(g, ADAM)


def test_an_interpreted_term_requires_a_complete_transfer(monkeypatch):
    from tensor_engine.defn import rules as instructions
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, lambda x: co("tanh", x))
    p = of(y.producer)
    # A registered leaf transfer does not supply the interpreter's scalar onset contract.
    monkeypatch.setattr(p, "rule_set", instructions.activation().rule_set(p.kind))
    with pytest.raises(DerivationError, match="interpreted"):
        p.own_stated(y.producer)
    with pytest.raises(DerivationError, match="interpreted"):
        _coefficients(g, y)


@pytest.mark.parametrize("shadow", [False, True])
def test_dynamic_run_cannot_claim_interpreted_coordinates(monkeypatch, shadow):
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, lambda x: co("add", x, c(1)))
    p = of(y.producer)

    def wrong(op, xs, w, ctx):
        z, = xs
        return z.mean(-1, keepdim=True).expand_as(z)

    def lookup(self, key):
        return wrong if key == "run" else object.__getattribute__(self, key)

    monkeypatch.setattr(type(p), "__getattribute__", lookup)
    if shadow:
        monkeypatch.setitem(vars(p), "__getattribute__", object.__getattribute__)
    z = torch.tensor([[[1., 3.], [1., 5.]]])
    assert not torch.equal(p.run(y.producer, [z], None, None), z+1)
    with pytest.raises(DerivationError, match="interpreted"):
        _coefficients(g, y)


def test_interpreted_map_runs_on_scalar_sample_grids():
    from types import SimpleNamespace
    g, h, x = _lift()
    op = g.define(t.Defn(co("add", x, c(1))), [h], "shift").producer
    p = of(op)
    assert p.scalar_function(op) == ()
    for z in (torch.tensor(-1.), torch.tensor([-1., 2.])):
        torch.testing.assert_close(p.run(op, [z], None, SimpleNamespace(dtype=z.dtype)), z+1)


def test_registry_oddness_needs_the_core_even_after_warming(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    assert ACTIVATIONS["tanh"].odd
    monkeypatch.setattr(core, "_LIB", None)
    assert not ACTIVATIONS["tanh"].odd


def test_literal_with_a_different_resolver_cannot_supply_a_degree():
    class Mismatched(t.Const):
        def resolve(self, ctx):
            return 2

    g, h, x = _lift()
    exponent = Mismatched((), 3)
    assert exponent.resolve(None) != exponent.value
    with pytest.raises(DerivationError, match="literal|scalar constructor"):
        g.define(t.Defn(co("pow", x, exponent)), [h], "square")


def test_no_core_still_executes_the_original_scalar(monkeypatch):
    g, h, x = _lift()
    y = g.define(t.Defn(co("add", x, c(1))), [h], "shift")
    monkeypatch.setattr(core, "_LIB", None)
    z = torch.tensor(3.)
    torch.testing.assert_close(of(y.producer).run(y.producer, [z], None, None), z+1)


def test_scalar_wire_cannot_rename_a_kernel(monkeypatch):
    class Encoded(str):
        def encode(self, *args, **kwargs):
            return b"identity"

    g, h, _ = _lift()
    gain = g.gain(h, "gate", ())
    with pytest.raises(DerivationError, match="scalar function"):
        y = _fresh_map(monkeypatch, g, gain, lambda x: co("add", co(Encoded("sin"), x), x))
        g.loss(g.linear(g.norm(y, "norm", eps=0.), g.dim("out"), "last"))
        derive_for(g, ADAM)


def test_two_variable_position_runs_cannot_claim_coordinates():
    g, h, _ = _lift()
    h.layout = ("batch", 2, 3, *h.dims)
    x = t.Input((t.B, t.P, t.Label("extra", t.POSITION), *t.features(h.dims)), 0)
    with pytest.raises(DerivationError, match="coordinate|layout"):
        y = g.define(t.Defn(co("add", x, c(1))), [h], "shift")
        _coefficients(g, y)


def test_family_derivative_needs_executed_support():
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    y = g.act(h, "leaky_relu", negative_slope=1e-50)
    g.loss(g.linear(y, g.dim("out"), "last"))
    z = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    value = of(y.producer).run(y.producer, [z], None, None)
    assert not torch.autograd.grad(value.sum(), z)[0].any()
    with pytest.raises(DerivationError, match="derivative support"):
        derive_for(g, ADAM)


def test_repeated_scalar_port_needs_a_single_wire_binding(monkeypatch):
    g, h, _ = _lift()
    with pytest.raises(DerivationError, match="port"):
        y = _fresh_map(monkeypatch, g, h, lambda x: co("mul", x, replace(x)))
        _coefficients(g, y)


@pytest.mark.parametrize("opaque", [False, True])
def test_uniform_alias_preserves_flat_activation_refusals(monkeypatch, opaque):
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.onset import DegenerateInit
    from tests.patching import register_activation
    name = "relu"
    if opaque:
        name = "opaque_rectifier"
        register_activation(monkeypatch, name, ACTIVATIONS["relu"], "relu")
    g = Graph()
    h = g.zero(g.input("x", g.dim("in"), encoding="dense"))
    alias = g.act(g.offset(h, "shift", value=-1.), "identity")
    y = g.act(alias, name)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    with pytest.raises(DerivationError if opaque else DegenerateInit, match="onset" if opaque else "saddle"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("offset,slope,dtype", [(-1., 1e-50, torch.float32), (-2**-14, 2**-14, torch.float16)])
def test_nonzero_uniform_family_needs_value_and_slope_support(offset, slope, dtype):
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    y = g.act(g.offset(h, "shift", value=offset), "leaky_relu", negative_slope=slope)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    z = torch.full((3,), offset, dtype=dtype, requires_grad=True)
    value = of(y.producer).run(y.producer, [z], None, None)
    assert not value.any()
    with pytest.raises(DerivationError, match="onset|support"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("expr", [
    lambda x: co("sin", replace(x, index=False)),
    lambda x: co("sin", replace(x, index=0.)),
    lambda x: co("add", x),
])
def test_malformed_scalar_wire_refuses_before_native_queries(monkeypatch, expr):
    g, h, _ = _lift()
    with pytest.raises(DerivationError, match="port|arity"):
        _coefficients(g, _fresh_map(monkeypatch, g, h, expr))


@pytest.mark.parametrize("repeat,family", [(False, False), (True, False), (False, True)])
def test_unresolved_uniform_image_needs_a_support_law(repeat, family):
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    shift = g.offset(h, "shift", value=-1.)
    a = g.add(shift, shift, "double") if repeat else g.scale(shift, Mono(), "unit", base_factor=1.)
    y = g.act(a, "leaky_relu", negative_slope=1e-50) if family else g.act(a, "relu")
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    z = torch.full((3,), -2. if repeat else -1., requires_grad=True)
    value = of(y.producer).run(y.producer, [z], None, None)
    assert not value.any() and not torch.autograd.grad(value.sum(), z)[0].any()
    with pytest.raises(DerivationError, match="support law|saddle"):
        derive_for(g, ADAM)


def test_coordinate_locality_does_not_require_bitwise_lane_equality():
    from types import SimpleNamespace
    g, h, x = _lift()
    y = g.define(t.Defn(co("sq", co("silu", x))), [h], "square_gate")
    p, op = of(y.producer), y.producer
    assert p.carried(op) == op.inputs
    z = torch.full((1, 1, 33), -1.9, dtype=torch.float32)
    ctx = SimpleNamespace(dtype=z.dtype)
    actual = p.run(op, [z], None, ctx)
    torch.testing.assert_close(actual, F.silu(z).square())
    # A vector kernel and the scalar remainder may round differently; changing other entries
    # must still leave the same address unchanged.
    z[..., 1:-1] = 3.
    changed = p.run(op, [z], None, ctx)
    assert torch.equal(actual[..., (0, -1)], changed[..., (0, -1)])
    assert any("lane" in s.statement for s in p.stated(op))
    _coefficients(g, y)


def test_unresolved_uniform_image_cannot_cancel_before_a_readout(monkeypatch):
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    half = _fresh_map(monkeypatch, g, h, lambda x: co("mul", x, c(.5)))
    centred = g.offset(g.act(half, "sigmoid"), "shift", value=-.5)
    g.loss(g.linear(centred, g.dim("out"), "last", zero_init=True))
    a, b = torch.zeros(3, 5, requires_grad=True), torch.zeros(5, 2, requires_grad=True)
    out = (torch.sigmoid(.5*(torch.ones(2, 3) @ a))-.5) @ b
    assert not any(v.any() for v in torch.autograd.grad(out.sum(), (a, b)))
    with pytest.raises(DerivationError, match="uniform-input onset|saddle"):
        derive_for(g, ADAM)


def test_uniform_nonmonotone_interior_needs_a_derivative_law():
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    a = g.act(g.offset(h, "shift", value=-1.5), "identity")
    y = g.act(a, "hardswish")
    g.loss(g.linear(y, g.dim("out"), "last"))
    z = torch.tensor(-1.5, requires_grad=True)
    assert torch.autograd.grad(F.hardswish(z), z)[0] == 0
    with pytest.raises(DerivationError, match="derivative support"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("hidden", [True, False])
def test_interpreted_run_must_be_the_actual_bound_method(monkeypatch, hidden):
    from tensor_engine.primitives.base import Primitive
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, lambda x: co("sin", x))
    p = of(y.producer)
    if hidden:
        def wrong(op, xs, w, ctx):
            z, = xs
            return z.mean(-1, keepdim=True).expand_as(z)

        monkeypatch.setattr(p, "run", wrong)
        original = type(p)

        class Hidden(original):
            @property
            def __dict__(self):
                return {}

        monkeypatch.setattr(p, "__class__", Hidden)
    else:
        monkeypatch.setattr(p, "run", Primitive.run)
    with pytest.raises(DerivationError, match="interpreted"):
        _coefficients(g, y)


def test_uniform_derivative_support_accounts_for_execution_caps():
    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, d, "first", zero_init=True)
    y = g.act(g.offset(h, "shift", value=-20.), "bounded_decay")
    z = torch.tensor(-20., requires_grad=True)
    value = of(y.producer).run(y.producer, [z], None, None)
    assert torch.autograd.grad(value, z)[0] == 0
    g.loss(g.linear(g.add(y, g.linear(x, d, "parallel")), g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="derivative support"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("middle", ["add", "rounded", "changed"])
def test_saddle_needs_consistent_uniform_value(monkeypatch, middle):
    from tensor_engine.activations import ACTIVATIONS
    from dataclasses import replace
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    s = g.act(h, "sigmoid")
    if middle == "changed":
        monkeypatch.setitem(ACTIVATIONS, "sigmoid", replace(ACTIVATIONS["sigmoid"], taylor=ACTIVATIONS["exp"].taylor))
    if middle == "add":
        y = g.add(s, g.offset(h, "shift", value=-.5))
    else:
        y = g.offset(s, "shift", value=-.50001 if middle == "rounded" else -.5)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    with pytest.raises(DerivationError, match="saddle|support|onset|replacement"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("multiply", [False, True])
def test_uniform_parameter_does_not_discharge_derivative_support(multiply):
    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, d, "first", zero_init=True)
    h = g.offset(h, "shift", value=-20.)
    h = g.gain(h, "gain", (d,)) if multiply else g.bias(h, "bias")
    y = g.act(h, "bounded_decay")
    g.loss(g.linear(g.add(y, g.linear(x, d, "parallel")), g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="support|onset"):
        derive_for(g, ADAM)


def test_uniform_zero_activation_without_torch(monkeypatch):
    import sys
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "first", zero_init=True)
    g.loss(g.linear(g.act(h, "sigmoid"), g.dim("out"), "last"))
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(DerivationError, match="torch"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("name,q,dtype", [("tanh", 3.5, torch.bfloat16), ("exp", 12., torch.float16)])
def test_uniform_support_requires_finite_executed_values_and_slopes(name, q, dtype):
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    y = g.act(g.offset(h, "shift", value=q), name)
    g.loss(g.linear(y, g.dim("out"), "last"))
    z = torch.tensor(q, dtype=dtype, requires_grad=True)
    value = of(y.producer).run(y.producer, [z], None, None)
    slope, = torch.autograd.grad(value, z)
    assert not value.isfinite() or not slope
    with pytest.raises(DerivationError, match="support"):
        derive_for(g, ADAM)


def test_fixed_scale_cannot_hide_uniform_underflow():
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    q = 2**-14
    y = g.scale(g.offset(h, "shift", value=q), Mono(), "scale", base_factor=q)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    assert not torch.tensor(q, dtype=torch.float16) * q
    with pytest.raises(DerivationError, match="support"):
        derive_for(g, ADAM)


def test_warm_uniform_support_does_not_authorize_an_image_without_the_core(monkeypatch):
    from tensor_engine.defn import scalar
    from tensor_engine.uniform_value import ZERO_VALUE
    g, h, _ = _lift()
    a = g.offset(h, "shift", value=1.)
    op = a.producer
    one = scalar.uniform(op, of(op).defn(op), [ZERO_VALUE])
    assert one.exact == 1
    nodes = [(op, [ZERO_VALUE]), (g.add(a, a).producer, [one, one]), (g.bias(a, "b").producer, [one]),
             (g.scale(a, Mono(), "s", base_factor=.5).producer, [one]), (g.act(a, "tanh").producer, [one])]
    for op, xs in nodes:
        scalar.uniform(op, of(op).defn(op), xs)
    monkeypatch.setattr(core, "_LIB", None)
    for op, xs in nodes:
        assert scalar.uniform(op, of(op).defn(op), xs) is None


def test_scale_of_unknown_uniform_image_cannot_certify_liveness():
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    gate = g.act(g.offset(h, "shift", value=.25), "tanh")
    y = g.scale(gate, Mono(), "scale", base_factor=2**-24)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    assert not torch.tensor(.25, dtype=torch.float16).tanh() * 2**-24
    with pytest.raises(DerivationError, match="support"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("channel", ["forward", "backward", "delta"])
def test_interpreted_program_cannot_replace_coefficient_readers(monkeypatch, channel):
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, lambda x: co("sin", x))
    p = of(y.producer)
    real = getattr(p, channel)
    monkeypatch.setattr(p, channel, lambda *args: real(*args))
    with pytest.raises(DerivationError, match="interpreted"):
        _coefficients(g, y)


@pytest.mark.parametrize("q,fn", [(6., "relu6"), (-3., "hardswish"), (500., "exp")])
def test_uniform_support_refuses_unbound_breakpoints_and_overflow(q, fn):
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    y = g.act(g.act(g.offset(h, "shift", value=q), "identity"), fn)
    g.loss(g.linear(y, g.dim("out"), "last"))
    with torch.no_grad(), pytest.raises(DerivationError, match="support|breakpoint|precision"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("fn,q", [("relu", -1.), ("hardswish", -1.5)])
def test_uniform_support_uses_the_effective_parameter_law(fn, q):
    g = Graph()
    h = g.zero(g.input("x", g.dim("d", width=1), encoding="dense"))
    g.init_laws["b"], g.init_constants["b"] = "const", q
    a = g.bias(h, "b", zero_init=False)
    y = g.act(a, fn)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=fn == "relu"))
    w = torch.full((4,), q, requires_grad=True)
    b = of(a.producer).run(a.producer, [torch.zeros(2, 4)], w, None)
    value = of(y.producer).run(y.producer, [b], None, None)
    assert not torch.autograd.grad(value.sum(), w)[0].any()
    with pytest.raises(DerivationError, match="support"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("fn", ["relu6", "hardsigmoid"])
def test_flat_uniform_images_also_need_zero_agreement(fn):
    g = Graph()
    h = g.zero(g.input("x", g.dim("d", width=1), encoding="dense"))
    x = torch.tensor(0., dtype=torch.bfloat16)
    for i, shift in enumerate((16384., 60., 60., -16464.)):
        h = g.offset(h, f"shift{i}", value=shift)
        x = x + shift
    y = g.act(h, fn)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    assert not of(y.producer).run(y.producer, [x], None, None)
    with pytest.raises(DerivationError, match="support"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("reader", ["certificates", "changes"])
def test_interpreted_map_cannot_redirect_evidence_or_changes(monkeypatch, reader):
    g, h, _ = _lift()
    y = _fresh_map(monkeypatch, g, h, lambda x: co("sin", x))
    p = of(y.producer)
    wrong = (lambda op: {s: lambda *args: True for s in p.stated(op)}) if reader == "certificates" else lambda *a: False
    monkeypatch.setattr(p, reader, wrong)
    with pytest.raises(DerivationError, match="interpreted"):
        _coefficients(g, y)


@pytest.mark.parametrize("p", [0., .5])
def test_random_mask_cannot_clear_uniform_support(p):
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    y = g.act(g.dropout(g.offset(h, "shift", value=20.), p=p), "tanh")
    g.loss(g.linear(y, g.dim("out"), "last"))
    z = torch.tensor(20., requires_grad=True)
    mask = torch.tensor([1., 0.]) if p else torch.ones(2)
    assert not torch.autograd.grad(torch.tanh(z*mask/(1-p)).sum(), z)[0]
    with pytest.raises(DerivationError, match="support"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("multiply", [False, True])
def test_uniform_parameter_needs_its_executed_value_before_a_readout(multiply):
    g = Graph()
    h = g.zero(g.input("x", g.dim("in", width=1), encoding="dense"))
    q = 2**-14 if multiply else 1.
    g.init_laws["w"], g.init_constants["w"] = "const", q
    a = g.offset(h, "shift", value=q if multiply else -q)
    y = g.gain(a, "w", a.dims) if multiply else g.bias(a, "w", zero_init=False)
    g.loss(g.linear(y, g.dim("out"), "last"))
    x = torch.tensor(q if multiply else -q, dtype=torch.float16)
    assert not (x*q if multiply else x+q)
    with pytest.raises(DerivationError, match="support"):
        derive_for(g, ADAM)


def test_literal_wire_and_interpreter_share_the_stored_value():
    from types import SimpleNamespace
    g, h, x = _lift()
    exponent = t.Const((), 3.)
    object.__setattr__(exponent, "resolve", lambda ctx: 2.)
    y = g.define(t.Defn(co("pow", x, exponent)), [h], "power")
    op = y.producer
    z = torch.full((1, 1, 8), -2.)
    assert of(op).rescaling(op).degrees == {0: 3}
    torch.testing.assert_close(of(op).run(op, [z], None, SimpleNamespace(dtype=z.dtype)), z**3)
    _coefficients(g, y)


def test_successive_uniform_squares_need_a_bounded_exact_image():
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    z = g.offset(h, "shift", value=1.000001)
    for i in range(10):
        z = g.mul(z, z, f"square{i}")
    out = g.dim("out")
    g.loss(g.add(g.linear(z, out, "last"), g.linear(h, out, "aux"), "loss"))
    with pytest.raises(DerivationError, match="uniform.*budget"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("recorded", [False, True])
def test_uniform_cancellation_needs_support_in_either_literal_representation(recorded):
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    a = g.offset(h, "one", value=1.)
    if recorded:
        y = g.offset(a, "shift", table="fixed")
        y.producer.attrs["table_value"] = -1.
    else:
        y = g.offset(a, "shift", value=-1.)
    g.loss(g.linear(y, g.dim("out"), "last", zero_init=True))
    with pytest.raises(DerivationError, match="support|saddle"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("zero", [False, True])
def test_pretrained_storage_overrides_the_default_start(zero):
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "first", zero_init=True)
    b = g.bias(h, "b", zero_init=zero)
    g.freeze("b", pretrained=True)
    y = g.act(b, "hardswish")
    g.loss(g.linear(y, g.dim("out"), "last"))
    z = torch.zeros(2, 3, requires_grad=True)
    shifted = of(b.producer).run(b.producer, [z], torch.full((3,), -1.5), None)
    value = of(y.producer).run(y.producer, [shifted], None, None)
    assert not torch.autograd.grad(value.sum(), z)[0].any()
    with pytest.raises(DerivationError, match="support"):
        derive_for(g, ADAM)


def test_uniform_zero_chain_needs_composed_derivative_support():
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "first", zero_init=True)
    x = z = torch.zeros(3, dtype=torch.float16, requires_grad=True)
    for _ in range(4):
        h = g.act(h, "leaky_relu", negative_slope=2**-14)
        z = of(h.producer).run(h.producer, [z], None, None)
    assert not torch.autograd.grad(z, x, torch.full_like(z, torch.finfo(z.dtype).max))[0].any()
    g.loss(g.linear(h, g.dim("out"), "last"))
    with pytest.raises(DerivationError, match="derivative support"):
        derive_for(g, ADAM)
