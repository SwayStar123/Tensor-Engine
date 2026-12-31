"""Normalisers as user definitions, compared with independently built coefficient problems."""
import math
from functools import cache
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, CoreUnavailableWarning, DerivationError, Graph, core, derive_for, parameterize, rule_memo
from tensor_engine.assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, NONZERO_NORM_ROWS,
                                       NORM_EPS_NEGLIGIBLE)
from tensor_engine.defn import term as t
from tensor_engine.defn.term import co, red
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import PRODUCT_COEFFICIENTS
from tensor_engine.primitives import of
from tensor_engine.primitives.base import PARAM
from tensor_engine.sde import Undetermined


def c(q):
    return t.Const((), q)


def _problem(split=False):
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    dims = (g.dim("groups", base_size=3), d) if split else (d,)
    h = g.linear(g.input("x", g.dim("features", base_size=4), encoding="dense"), dims, "lift")
    return g, h, t.Input((t.B, t.P, *t.features(h.dims)), 0)


def _coefficients(g, y):
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert not d.unsettled and not d.unsound and not d.issues
    rules = parameterize(d, ADAM)
    assert set(rules) == set(g.params) and all(not r.refused for r in rules.values())
    coefficients = {k: tuple(getattr(r, field) for field in PRODUCT_COEFFICIENTS) for k, r in rules.items()}
    for name, fields in coefficients.items():
        for field, value in zip(PRODUCT_COEFFICIENTS, fields):
            assert not isinstance(value, Undetermined)
            assert value is not None or field == "init_std" and g.params[name].zero_init
    return coefficients, (d.forward[y.name], d.numeric_scales), sorted(a.name for a in d.stated)


@cache
def _reference(split, eps, kind="rms", clamp=False):
    ref, z, _ = _problem(split)
    return _coefficients(ref, ref.norm(z, "probe", gain=False, eps=eps, clamp=clamp, kind=kind))


@pytest.mark.parametrize("case", ["layer_hand", "layer_div", "rms_two_axes", "eps_first", "product",
                                  "inverse_first", "l2_floor", "layer_exact", "rms_exact", "l2_exact",
                                  "l2_clamp", "l2_clamp_exact"])
def test_quadratic_coefficients(case):
    split = case == "rms_two_axes"
    g, h, x = _problem(split)
    axes = x.labels[2:]
    centre = case.startswith("layer")
    summed = case.startswith("l2")
    eps = 0. if case.endswith("exact") else 1e-6
    if centre:
        x = co("sub", x, red("mean", axes, x))
    s = red("sum" if summed else "mean", axes, co("mul", x, x) if case == "product" else co("sq", x))
    v = co("add", c(eps), s) if case == "eps_first" else co("add", s, c(eps))
    inv = co("rsqrt", v)
    out = co("mul", inv, x) if case == "inverse_first" else co("mul", x, inv)
    if case == "layer_div":
        out = co("div", x, co("sqrt", v))
    if "clamp" in case:
        # vector_norm has a finite zero-row pullback, unlike ordinary sqrt.
        out = co("div", x, co("clamp", co("sqrt0", s), attr=eps))
    kind = "layer" if centre else "l2" if summed else "rms"
    assert _coefficients(g, g.define(t.Defn(out), [h], "probe")) == _reference(split, eps, kind, "clamp" in case)


def _centred(x, mean):
    return co("sub", x, mean)


def _quotients(fn, x, divisor, again):
    return co("add", co(fn, x, divisor()), co(fn, co("tanh", x), again))


# Each broadcast spelling against the same graph with its broadcasts written out.
@pytest.mark.parametrize("case", ["root", "squashed_parent", "shifted_parent", "negated_addend", "shared_quotient",
                                  "shared_reciprocal", "respelt_quotient", "stopped_operand"])
def test_broadcast_coefficients_below_any_parent(case):
    def written(explicit):
        g, h, x = _problem()
        axes = x.labels[2:]

        def copied(a):
            return t.move(x.labels, t.Bc(axes[0], axes[0].dim), a) if explicit else a

        mean = red("mean", axes, x)
        if case == "stopped_operand":
            mean = t.Stop(mean)
        if case.endswith(("quotient", "reciprocal")):
            v = co("add", red("mean", axes, co("sq", x)), c(1e-6))
            fn = "mul" if case == "shared_reciprocal" else "div"
            if explicit:
                inverse = copied(co("rsqrt", v))
                out = co("add", co("mul", x, inverse), co("mul", co("tanh", x), inverse))
            else:
                def divisor():
                    return co("sqrt" if fn == "div" else "rsqrt", v)
                once = divisor()
                out = _quotients(fn, x, lambda: once, divisor() if case == "respelt_quotient" else once)
        elif case == "negated_addend" and not explicit:
            out = co("add", x, co("neg", mean))
        else:
            out = _centred(x, copied(mean))
            if case == "squashed_parent":
                out = co("tanh", out)
            if case == "shifted_parent":
                out = co("sin", co("add", out, co("tanh", x)))
        try:
            return _coefficients(g, g.define(t.Defn(out), [h], "probe"))[:2]
        except DerivationError as e:     # a reciprocal of a reduction has no onset certificate: the same requirement
            return str(e).split(": ", 1)[1]

    # Coefficients and numeric scales (the statements name probes, which the spellings number differently), or the
    # requirement both refuse on.
    assert written(False) == written(True)


@pytest.mark.parametrize("p,split,eps", [(1, False, 0.), (4, False, 1.e-6),
                                        (8, True, 0.), (16, False, .125), (32, True, .25)])
def test_absolute_moment_coefficients(p, split, eps):
    """Same exponents as RMS on these rows, not its constant, projection or premise."""
    import torch
    from tensor_engine.assumptions import HOMOGENEOUS_ROW_MOMENTS

    def solve(nested):
        g, h, x = _problem(split)
        axes = x.labels[2:]
        z = co("abs", x)
        if nested:
            for _ in range(p.bit_length() - 1):
                z = co("sq", z)
        elif p > 1:
            z = co("pow", x, c(p))
        m = red("mean", axes, z)
        if eps:
            m = co("add", m, c(eps)) if nested else co("add", c(eps), m)
        if nested:
            for _ in range(p.bit_length() - 1):
                m = co("sqrt", m)
            expr = co("div", x, m)
        else:
            expr = co("mul", co("reciprocal", m) if p == 1 else co("pow", m, c(-1/p)), x)
        definition = t.Defn(expr)
        if eps:
            assert isinstance(core.degrees(SimpleNamespace(inputs=(h,)), definition).inputs[0], core.FloorDegree)
        else:
            assert core.ray(SimpleNamespace(inputs=(h,)), definition, x.index, x.labels[:2])
        y = g.define(definition, [h], "probe")
        op = y.producer
        values = torch.linspace(-1.5, 1.5, math.prod(shape), dtype=torch.float64).view(shape).requires_grad_()
        expected = values / (values.abs().pow(p).mean(tuple(range(2, len(shape))), True) + eps).pow(1/p)
        actual = of(op).run(op, [values], None, SimpleNamespace(dtype=values.dtype))
        torch.testing.assert_close(actual, expected)
        seed = values.detach().cos()
        torch.testing.assert_close(torch.autograd.grad(actual, values, seed), torch.autograd.grad(expected, values, seed))
        expected_moment = math.sqrt(2 / math.pi) if p == 1 else math.prod(range(1, p, 2))
        value, _ = of(op).predict(op, [(1., 0.)], SimpleNamespace())
        assert value == pytest.approx((expected_moment + eps) ** (-1 / p))
        return _coefficients(g, y)

    shape = (1, 2, 3, 8) if split else (1, 2, 8)
    actual, scales, stated = solve(True)
    assert (actual, scales, stated) == solve(False)
    assert (actual, scales) == _reference(split, eps, "rms", False)[:2]
    assert HOMOGENEOUS_ROW_MOMENTS.name in stated and BOUNDED_RADIAL_SHARE.name not in stated
    assert NONZERO_NORM_ROWS.name in stated


@pytest.mark.parametrize("case", ["max_norm", "max_neg", "two_axis_max"])
def test_a_ray_without_a_moment_law_still_refuses(case):
    g, h, x = _problem(case == "two_axis_max")
    magnitude = co("max", x, co("neg", x)) if case == "max_neg" else co("abs", x)
    definition = t.Defn(co("div", x, red("max", x.labels[2:], magnitude)))
    assert core.ray(SimpleNamespace(inputs=(h,)), definition, x.index, x.labels[:2])
    with pytest.raises(DerivationError, match="coordinatewise value, finite-change and adjoint claim"):
        _coefficients(g, g.define(definition, [h], "probe"))


def test_identity_maps_transport_the_same_cotangent_law():
    from tensor_engine import Mono

    def solve(move):
        g, h, x = _problem()
        m = red("mean", x.labels[2:], co("abs", x))
        y = g.define(t.Defn(co("div", x, m)), (h,), "probe")
        return _coefficients(g, move(g, y))[:2]

    direct = solve(lambda g, y: y)
    assert solve(lambda g, y: g.scale(y, Mono(), "unit")) == direct
    assert solve(lambda g, y: g.reshape(y, y.dims, "view")) == direct


def test_a_unit_length_uses_the_exact_reciprocal_count():
    from fractions import Fraction
    from tensor_engine.primitives.base import declared_base, floor_bound

    g = Graph()
    d = g.dim("d", width=1, base_size=11)
    h = g.linear(g.input("x", g.dim("in", base_size=4), encoding="dense"), d, "lift")
    gain = g.gain(g.norm(h, "unit", gain=False, kind="l2", eps=0.), "gain", ())
    assert declared_base(gain).square == Fraction(1, 11)
    y = g.norm(gain, "probe", gain=False, eps=1/11)
    assert floor_bound(y.producer)
    g.loss(g.linear(y, g.dim("out", base_size=4), "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert "gain" in d.stepped and parameterize(d, ADAM)["gain"].lr is not None


def test_a_base_build_with_no_angular_direction_refuses():
    g = Graph()
    x = g.input("x", g.dim("d", width=1, base_size=1), encoding="dense")
    port = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    m = red("mean", port.labels[2:], co("abs", port))
    with pytest.raises(DerivationError, match="nonsingleton|dependence law"):
        g.define(t.Defn(co("div", port, m)), (x,), "ratio")


def test_a_proven_dominant_floor_keeps_the_upstream_gain_live():
    from tensor_engine.primitives.base import SCALE, floor_bound

    def solve(power):
        g, h, x = _problem()
        scaled = g.gain(h, "gain", ())
        if power is None:
            y = g.norm(scaled, "probe", gain=False, eps=2.)
        else:
            body = co("abs", x)
            if power == 2:
                body = co("sq", body)
            m = co("add", c(2.), red("mean", x.labels[2:], body))
            y = g.define(t.Defn(co("div", x, co("sqrt", m) if power == 2 else m)), [scaled], "probe")
        op = y.producer
        assert floor_bound(op)
        assert not of(op).rescaling(op).degrees
        assert SCALE not in of(op).invariance(op, frozenset(), [frozenset()])[x.index]
        return _coefficients(g, y)[:2]

    assert solve(1) == solve(2) == solve(None)


def test_ratio_needs_degree_one_and_its_own_feature_row():
    g, source, x = _problem()
    other = g.input("y", source.dims, encoding="dense")
    y = t.Input(x.labels, 1)
    for expr, over in ((t.co("sq", x), x.labels[2:]), (t.co("abs", x), (t.P,)),
                       (t.co("abs", y), x.labels[2:]), (x, x.labels[2:])):
        denominator = t.co("add", t.red("mean", over, expr), t.Const((), 1.e-6))
        with pytest.raises(DerivationError, match="certified nonzero denominator and inverse moments"):
            g.define(t.Defn(t.co("div", x, denominator)), (source, other), "ratio")


def test_floor_scales_with_the_raw_moment_not_its_root(monkeypatch):
    import torch
    from tensor_engine import Mono
    from tensor_engine.primitives.base import SCALE, UNIT

    g, source, x = _problem()
    square = t.co("mul", x, x)
    fourth = t.red("mean", x.labels[2:], t.co("mul", square, square))
    m = t.co("add", t.Const((), .5), fourth)
    ratio = t.co("mul", t.co("rsqrt", t.co("sqrt", m)), x)
    op = g.define(t.Defn(ratio), (source,), "ratio").producer
    rule = of(op)
    assert rule.eps_moment(op, [Mono.of(width=-1)], [None]) == (Mono.of(width=-4), .5, UNIT)
    data = torch.arange(16.).view(1, 2, 8) / 8
    stats, eps, residue = rule.eps_statistic(op, [data], None, None)
    torch.testing.assert_close(stats, data.double().pow(4).mean(-1))
    assert eps == .5 and residue == 0.
    assert not rule.renormalises_output(op) and not rule.exactly_scale_free(op)
    assert rule.rescaling(op).stated == {x.index: (NORM_EPS_NEGLIGIBLE,)}
    assert SCALE in rule.invariance(op, frozenset(), [frozenset()])[x.index]
    ctx = SimpleNamespace(dtype=data.dtype)
    assert not torch.allclose(rule.run(op, [data], None, ctx), rule.run(op, [2 * data], None, ctx))
    with rule_memo.scope(fresh=True):
        assert rule.eps_moment(op, [Mono()], [None]) is not None
        rule.predict(op, [(1., 0.)], ctx)
        monkeypatch.setattr(core, "_LIB", None)
        assert not rule.rescaling(op).degrees
        assert rule.eps_moment(op, [Mono()], [None]) is None
        with pytest.raises(DerivationError):
            rule.predict(op, [(1., 0.)], ctx)
        with pytest.warns(CoreUnavailableWarning), pytest.raises(DerivationError):
            _coefficients(g, op.output)


def test_ratio_without_floor_has_an_exact_ray_but_requires_core(monkeypatch):
    from tensor_engine import Mono
    from tensor_engine.primitives.base import SCALE

    g, source, x = _problem()
    stat = t.red("mean", x.labels[2:], t.co("abs", x))
    definition = t.Defn(t.co("mul", t.co("reciprocal", stat), x))
    op = g.define(definition, (source,), "ratio").producer
    rule = of(op)
    action = rule.rescaling(op)
    assert action.degrees == {x.index: 0} and not action.stated
    assert rule.eps_moment(op, [Mono()], [None]) is None and rule.exactly_scale_free(op)
    monkeypatch.setattr(core, "_LIB", None)
    assert not rule.rescaling(op).degrees
    assert SCALE not in rule.invariance(op, frozenset(), [frozenset()])[x.index]
    fourth = red("mean", x.labels[2:], co("sq", co("sq", x)))
    for m in (stat, co("add", stat, c(1.e-6)), co("sqrt", co("sqrt", co("add", fourth, c(1.e-6))))):
        with pytest.raises(DerivationError, match="coordinatewise value, finite-change and adjoint claim"):
            g.define(t.Defn(co("div", x, m)), (source,), "unknown")


def test_rms_comparison_is_exact_across_a_rounded_square():
    from fractions import Fraction
    import torch
    from tensor_engine import Mono
    from tensor_engine.graph import Reduction
    from tensor_engine.primitives.base import EXACT, Base, floor_bound

    eps = 1.2100000000000002

    def solve(form):
        g, source, x = _problem()
        scaled = g.gain(g.scale(source, Mono(), "scaled", base_factor=1.1), "gain", ())
        if form is None:
            y = g.norm(scaled, "probe", gain=False, eps=eps)
        else:
            x = t.Input(x.labels, 1)
            magnitude = co("abs", x)
            square = (co("sq", magnitude), co("abs", co("mul", x, x)), co("pow", magnitude, c(2)))[form]
            m = red("mean", x.labels[2:], square, statistic=Reduction(source.dims))
            total = co("add", m, c(eps))
            expr = (co("div", x, co("sqrt", total)), co("mul", co("rsqrt", total), x),
                    co("div", x, co("pow", total, c(.5))))[form]
            y = g.define(t.Defn(expr), (source, scaled), "probe")
        op = y.producer
        assert op.inputs == (scaled,)
        _, ratio, side = of(op).eps_moment(op, [Mono()], [Base(1.1, EXACT)])
        assert side == EXACT and ratio == Fraction(eps) / Fraction(1.1)**2 < 1
        assert not floor_bound(op)
        values = torch.linspace(-1., 1., 16, dtype=torch.float64).view(1, 2, 8).requires_grad_()
        actual = of(op).run(op, [values], None, SimpleNamespace(dtype=values.dtype))
        expected = values / (values.square().mean(-1, True) + eps).sqrt()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), values), torch.autograd.grad(expected.sum(), values))
        # A later floor needs the quadratic output bound, not just the first ratio's exponent.
        hidden = g.gain(g.linear(y, scaled.dims, "next"), "later", ())
        final = g.norm(hidden, "second", gain=False, eps=2.)
        assert floor_bound(final.producer)
        g.loss(g.linear(final, g.dim("out", base_size=4), "head"), CROSS_ENTROPY)
        d = derive_for(g, ADAM)
        rules = parameterize(d, ADAM)
        assert not d.unsound and not d.issues and NORM_EPS_NEGLIGIBLE in d.unstepped["gain"]
        assert "later" in d.stepped and rules["later"].lr is not None
        return d.forward[y.name], {k: tuple(getattr(r, f) for f in PRODUCT_COEFFICIENTS) for k, r in rules.items()}

    reference = solve(None)
    for form in range(3):
        assert solve(form) == reference


def test_composed_literal_product_keeps_its_side_of_the_floor():
    from fractions import Fraction
    from tensor_engine import Mono
    from tensor_engine.primitives.base import declared_base, floor_bound

    g, source, _ = _problem()
    h = g.scale(g.scale(source, Mono(), "first", base_factor=1.1), Mono(), "second", base_factor=2.7)
    gain = g.gain(h, "gain", ())
    assert declared_base(gain).square == (Fraction(1.1) * Fraction(2.7)) ** 2
    y = g.norm(gain, "probe", gain=False, eps=8.820900000000004)
    assert floor_bound(y.producer)
    _coefficients(g, y)


def test_exact_activation_moment_survives_scaling():
    from fractions import Fraction
    from tensor_engine import Mono
    from tensor_engine.primitives.base import declared_base, floor_bound

    g, source, _ = _problem()
    h = g.scale(g.act(source, "relu"), Mono(), "scale", base_factor=.3)
    gain = g.gain(h, "gain", ())
    assert declared_base(gain).square == Fraction(.3)**2 / 2
    y = g.norm(gain, "probe", gain=False, eps=.045)
    assert floor_bound(y.producer)
    _coefficients(g, y)


def test_quadratic_composition_keeps_a_shared_statistic():
    def solve(shared):
        g, h, x = _problem()
        def square():
            return red("mean", x.labels[2:], co("mul", x, x))
        m = square()
        def ratio(stat, eps):
            return co("mul", x, co("rsqrt", co("add", stat, c(eps))))
        y = co("add", ratio(m, .25), ratio(m if shared else square(), .5))
        return _coefficients(g, g.define(t.Defn(y), [h], "probe"))
    assert solve(True) == solve(False)


def test_overlapping_cuts_require_shared_statistic_storage():
    g, source, x = _problem()
    m = red("mean", x.labels[2:], co("abs", x))
    ratios = [co("div", x, co("add", m, c(e))) for e in (.25, .5)]
    with pytest.raises(DerivationError, match="certified nonzero denominator and inverse moments"):
        g.define(t.Defn(co("add", *ratios)), (source,), "overlap")


@pytest.mark.parametrize("eps", [0., 2.])
def test_reading_back_the_unit_statistic_has_no_transverse_gradient(eps):
    g, source, x = _problem()
    m = red("mean", x.labels[2:], co("abs", x))
    y = g.define(t.Defn(co("div", x, co("add", m, c(eps)) if eps else m)), (source,), "ratio")
    g.loss(g.feature_reduce(g.act(y, "abs"), y.dims, (), "stat", "mean", (-1,), False))
    if eps:
        # m/(m+eps) has a surviving radial derivative, eps/(m+eps)^2.
        assert "lift" in derive_for(g, ADAM).stepped
    else:
        with pytest.raises(DerivationError, match="transverse cotangent"):
            derive_for(g, ADAM)


def test_ratio_refuses_a_copied_scalar():
    g = Graph()
    d, one = g.dim("d", width=1, base_size=8), g.dim("one", base_size=1)
    h = g.linear(g.input("x", g.dim("features", base_size=4), encoding="dense"), one, "lift")
    copied = g.expand(h, (one, d), "copies", new=(1,))
    x = t.Input((t.B, t.P, *t.features(copied.dims)), 0)
    y = g.define(t.Defn(co("div", x, red("mean", x.labels[2:], co("abs", x)))), (copied,), "ratio")
    with pytest.raises(DerivationError, match="non-radial direction"):
        _coefficients(g, y)


def test_a_root_chain_must_not_erase_underflow():
    import torch
    from tensor_engine.defn.run import interpret

    g, source, x = _problem()
    m = red("mean", x.labels[2:], co("abs", x))
    bad = t.Defn(co("div", x, co("pow", co("pow", m, c(128)), c(1/128))))
    values = torch.tensor([[[.25, -.25] * 4]], requires_grad=True)
    y = interpret(bad, None, [values], None, SimpleNamespace(dtype=values.dtype))
    assert y.isinf().all() and torch.autograd.grad(y.sum(), values)[0].isnan().all()
    with pytest.raises(DerivationError, match="certified nonzero denominator and inverse moments"):
        g.define(bad, (source,), "bad")


def test_known_zero_row_cannot_use_the_signal_law():
    g, source, x = _problem()
    m = red("mean", x.labels[2:], co("abs", x))
    y = g.define(t.Defn(co("div", x, co("add", m, c(1.e-6)))), (g.zero(source),), "probe")
    with pytest.raises(DerivationError, match="nonzero input"):
        _coefficients(g, y)


@pytest.mark.parametrize("variant,clamp", [("rms", False), ("layer", False), ("l2", False), ("l2", True)])
@pytest.mark.parametrize("eps", [0., 1e-6])
def test_no_core_keeps_norm_conditional(monkeypatch, variant, clamp, eps):
    g, h, _ = _problem()
    y = g.norm(h, "probe", kind=variant, eps=eps, clamp=clamp)
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    core.clear_cache()
    monkeypatch.setattr(core, "_LIB", None)
    op = y.producer
    assert core.degrees(op, of(op).defn(op)) is None
    scale = of(op).rescaling(op)
    assert PARAM not in scale.degrees and {PARAM: 1} in scale.ties
    assert scale.stated[0] == (NORM_EPS_NEGLIGIBLE,)
    share = BOUNDED_CENTRED_SHARE if variant == "layer" else BOUNDED_RADIAL_SHARE
    assert {share, NONZERO_NORM_ROWS} <= set(of(op).own_stated(op))
    with pytest.warns(CoreUnavailableWarning), rule_memo.scope(fresh=True):
        if variant == "layer":
            # Centring must check the affine premise even without a degree certificate.
            why = core.UNAVAILABLE.name + ": cannot rule out a refuted affine premise at lift"
            with pytest.raises(DerivationError, match=why):
                derive_for(g, ADAM)
        else:
            assert core.UNAVAILABLE in derive_for(g, ADAM).stated


@pytest.mark.parametrize("split,groups,centres", [(False, 2, 2), (False, 3, 3), (True, 2, 2), (False, 1, 2)])
def test_missing_group_partition_refuses_coefficients(split, groups, centres):
    g, h, x = _problem(split)
    axes = x.labels[2:]
    z = co("sub", x, red("mean", axes, x, groups=centres))
    s = red("mean", axes, co("sq", z), groups=groups)
    source = t.Defn(co("mul", z, co("rsqrt", co("add", s, c(1e-6)))))
    reason = ("ungrouped trailing feature statistic" if groups == centres else
              "mean reduction moment bound and a bound on its adjoint")
    with pytest.raises(DerivationError, match=reason):
        _coefficients(g, g.define(source, [h], "probe"))


def test_a_folded_floor_requires_the_declared_constant_executor():
    class Offset(t.Const):
        def resolve(self, ctx):
            return self.value + 1.

    g, h, x = _problem()
    s = red("mean", x.labels[2:], co("sq", x))

    def normalise(floor):
        eps = co("mul", floor, c(1.))
        return t.Defn(co("mul", x, co("rsqrt", co("add", s, eps))))

    with pytest.raises(DerivationError, match="constructor"):  # All overriding constructors need a new law.
        g.define(normalise(Offset((), .25)), [h], "probe")
    # A zero product is rejected before reassociation by the source-scale contract.
    with pytest.raises(DerivationError, match="certified nonzero constant scale"):
        g.define(normalise(c(0.)), [h], "probe")
    assert _coefficients(g, g.define(normalise(c(.25)), [h], "probe")) == _reference(False, .25)


def test_a_contraction_with_a_shape_witness_cannot_expand_as_a_linear_map():
    from tensor_engine.defn.diff import Differential

    g, h, x = _problem()
    j = x.labels[-1]
    i = t.feature(j.dim, "/out")
    args = (x, t.Param((i, j)))
    labels = (*x.labels[:-1], i)
    one = t.move(x.labels, t.Gat(t.P, t.P, (0,)), x)

    def norm(z):
        ms = red("mean", (i,), co("sq", z))
        return t.Defn(co("mul", z, co("rsqrt", co("add", ms, c(0.)))))

    with pytest.raises(DerivationError, match="constructor"):
        g.define(norm(Differential(labels, args, like=one)), [h], "probe")
    assert g.define(norm(t.Ein(labels, args)), [h], "probe").dims == h.dims


def test_clamped_length_requires_the_executed_zero_pullback():
    import torch
    from tensor_engine.defn.run import interpret

    g, h, x = _problem()
    s = red("sum", x.labels[2:], co("sq", x))

    def ratio(root):
        return t.Defn(co("div", x, co("clamp", co(root, s), attr=.5)))

    with pytest.raises(DerivationError, match="same computation and labelled axes"):
        g.define(ratio("sqrt"), [h], "probe")
    source = ratio("sqrt0")
    op = g.define(source, [h], "probe").producer
    ctx = SimpleNamespace(dtype=torch.float64)
    data = torch.arange(16, dtype=ctx.dtype).reshape(1, 2, 8)
    data[:, 0] = 0.
    data.requires_grad_()
    actual = of(op).run(op, [data], None, ctx)
    grad, = torch.autograd.grad(actual.sum(), data)
    assert grad.isfinite().all()
    for definition in (source, of(op).defn(op)):
        y = interpret(definition, op, [data], None, ctx)
        torch.testing.assert_close(y, actual)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), data)[0], grad)


@pytest.mark.parametrize("variant", ["literal_power", "quotient_of_sums", "reciprocal"])
def test_respelt_value_gauges_are_measured_before_lowering(variant, monkeypatch):
    """Compare the rescaling reader on the source DAG against the kernel, not another rule table."""
    import torch
    from tensor_engine.defn.run import interpret

    g, h, x = _problem()
    axes = x.labels[2:]
    square = co("sq", x)
    ms = red("mean", axes, square)
    if variant == "literal_power":
        out = co("mul", x, co("pow", ms, c(-.5)))
    elif variant == "quotient_of_sums":
        count = red("sum", axes, co("div", x, x))
        out = co("div", x, co("sqrt", co("div", red("sum", axes, square), count)))
    else:
        out = co("mul", co("reciprocal", co("sqrt", ms)), x)
    w = t.Param(axes)
    definition = t.Defn(co("mul", out, w))
    op = g.norm(h, "reference", eps=0.).producer
    primitive = of(op)
    ctx = SimpleNamespace(dtype=torch.float64)
    data = torch.arange(1., 17., dtype=ctx.dtype).reshape(1, 2, 8)
    gain = torch.arange(1., 9., dtype=ctx.dtype)
    actual = primitive.run(op, [data], gain, ctx)
    torch.testing.assert_close(interpret(definition, op, [data], gain, ctx), actual)
    with monkeypatch.context() as patch:
        patch.setattr(primitive, "defn", lambda _: definition)
        action = primitive.rescaling(op)
        assert not action.stated and not action.ties
        for slot, moved, weight in ((0, 3 * data, gain), (PARAM, data, 3 * gain)):
            value = interpret(definition, op, [moved], weight, ctx)
            torch.testing.assert_close(value, 3 ** float(action.degrees[slot]) * actual)
        # The same action cannot be hardcoded: another copy of the gain changes its character.
        doubled = t.Defn(co("mul", definition.out, w))
        patch.setattr(primitive, "defn", lambda _: doubled)
        degree = primitive.rescaling(op).degrees[PARAM]
        assert degree != action.degrees[PARAM]
        torch.testing.assert_close(interpret(doubled, op, [data], 3 * gain, ctx),
                                   3 ** float(degree) * actual * gain)


def test_unknown_character_cannot_borrow_the_quadratic_floor(monkeypatch):
    g, h, x = _problem()
    op = g.norm(h, "probe", gain=False, eps=1.e-6).producer
    rule = of(op)
    assert rule.rescaling(op).stated == {x.index: (NORM_EPS_NEGLIGIBLE,)}
    for expr in (co("exp", x), co("add", x, c(1.))):
        with monkeypatch.context() as patch:
            patch.setattr(rule, "defn", lambda _: t.Defn(expr))
            action = rule.rescaling(op)
            assert not action.degrees and not action.stated and {x.index: 1} in action.ties
            from tensor_engine.primitives.base import SCALE
            assert SCALE not in rule.invariance(op, frozenset(), [set()])[x.index]


def test_equivalent_input_occurrences_are_one_scale_slot(monkeypatch):
    g, h, x = _problem()
    op = g.norm(h, "probe", gain=False, eps=0.).producer
    other = t.Input(x.labels, x.index)
    s = red("mean", x.labels[2:], co("sq", other))
    definition = t.Defn(co("div", x, co("sqrt", s)))
    rule = of(op)
    monkeypatch.setattr(rule, "defn", lambda _: definition)
    action = rule.rescaling(op)
    assert not action.ties and not action.stated
    assert action.degrees[x.index] == core.degrees(op, definition).inputs[x.index]


def test_omitted_position_floor_is_not_an_exact_gauge():
    from tensor_engine.graph import Reduction
    from tensor_engine.onset import invariances
    from tensor_engine.primitives.base import SCALE

    g, h, _ = _problem()
    moved = g.reshape(h, h.dims, "move", order=(0, 2, 1))
    over = Reduction.of(g, h.dims, "stat", rank=2)
    y = g.norm(moved, "probe", over=over, gain=False, eps=1.e-6)
    op = y.producer
    scale = of(op).rescaling(op)
    # A missing transfer can pin this input; it cannot grant an unconditional symmetry.
    assert 0 not in scale.degrees or NORM_EPS_NEGLIGIBLE in scale.stated[0]
    g.loss(y, CROSS_ENTROPY)
    assert SCALE not in invariances(g, exact=True).kinds[moved.name]


@pytest.mark.parametrize("native", [False, True])
def test_a_retained_origin_and_floor_cannot_supply_a_quadratic_transfer(monkeypatch, native):
    from tensor_engine.primitives.base import SCALE

    g, h, x = _problem()
    op = g.norm(h, "probe", gain=False, eps=1.e-6).producer
    rule = of(op)
    sq = co("sq", x)
    inv = co("rsqrt", co("add", red("mean", x.labels[2:], sq), c(1.e-6)))
    definition = t.Defn(co("mul", sq, inv), origins=(x.index,))
    monkeypatch.setattr(rule, "defn", lambda _: definition)
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    action = rule.rescaling(op)
    assert x.index not in action.degrees
    assert SCALE not in rule.invariance(op, frozenset(), [set()])[x.index]


@pytest.mark.parametrize("eps", [1.e-6, 100.])
def test_position_only_placement_preserves_the_floored_gate_coefficients(eps, monkeypatch):
    from tensor_engine.defn.layout import result_placement
    from tensor_engine.onset import invariances
    from tensor_engine.primitives.base import SCALE, floor_bound

    def read(record_extent):
        g, h, x = _problem()
        gate = g.gain(h, "gate", ())
        if not record_extent:
            producer = gate.producer
            gate.placement = result_placement(producer, of(producer).defn(producer))
            gate.layout = None
        s = red("mean", x.labels[2:], co("sq", x))
        source = t.Defn(co("div", x, co("sqrt", co("add", s, c(eps)))))
        y = g.define(source, [gate], "probe")
        g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
        assert floor_bound(y.producer) == (eps > 1)
        assert SCALE not in invariances(g, exact=True).kinds[gate.name]
        assert (SCALE in invariances(g).kinds[gate.name]) == (eps < 1)
        d = derive_for(g, ADAM)
        assert ("gate" in d.unstepped) == (eps < 1)
        if eps < 1:
            assert NORM_EPS_NEGLIGIBLE in d.unstepped["gate"]
        return {name: tuple(getattr(r, f) for f in PRODUCT_COEFFICIENTS)
                for name, r in parameterize(d, ADAM).items()}, d.unstepped

    recorded = read(True)
    # Inferred roles must not consume a labelled ray, even when the words look identical.
    monkeypatch.setattr(core, "ray", lambda *_: pytest.fail("unproved producer transport"))
    assert read(False) == recorded


@pytest.mark.parametrize("eps", [0., 1.e-6, 100.])
def test_respelt_position_rays(monkeypatch, eps):
    from dataclasses import replace
    from tensor_engine.primitives.base import SCALE, floor_bound

    g, h, x = _problem()
    op = g.norm(h, "probe", gain=False, eps=eps).producer
    rule = of(op)
    original = rule.defn(op)
    s = co("add", red("mean", x.labels[2:], co("sq", x)), c(eps))
    for out in (co("mul", co("rsqrt", s), x), co("div", x, co("sqrt", s))):
        definition = replace(original, out=out)
        monkeypatch.setattr(rule, "defn", lambda _: definition)
        assert floor_bound(op) == (eps > 1)
        assert (SCALE in rule.invariance(op, frozenset(), [set()])[x.index]) == (eps < 1)
        action = rule.rescaling(op)
        assert (x.index in action.degrees) == (eps < 1)
        assert bool(action.stated) == (0 < eps < 1)


def test_signal_branch_keeps_a_gain_shared_with_the_floor():
    import torch
    from tensor_engine.defn.normalise import projected, without_floor
    from tensor_engine.defn.run import interpret

    g, h, x = _problem()
    shared = c(.25)
    s = red("mean", x.labels[2:], co("sq", x))
    y = co("mul", x, co("rsqrt", co("add", s, shared)))
    source = t.Defn(co("mul", y, shared))
    op = g.define(source, [h], "probe").producer
    data = torch.arange(16., dtype=torch.float64).reshape(1, 2, 8)
    signal = without_floor(source, projected(source.out))
    expected = data * shared.value / data.square().mean(dim=-1, keepdim=True).sqrt()
    torch.testing.assert_close(interpret(signal, op, [data], None, SimpleNamespace(dtype=data.dtype)), expected)
