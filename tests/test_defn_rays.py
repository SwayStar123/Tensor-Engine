"""Normalisers as user definitions, compared with independently built coefficient problems."""
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, CoreUnavailableWarning, DerivationError, Graph, core, derive_for, rule_memo
from tensor_engine.assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, NONZERO_NORM_ROWS,
                                       NORM_EPS_NEGLIGIBLE)
from tensor_engine.defn import term as t
from tensor_engine.defn.term import co, red
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.primitives.base import PARAM


def c(q):
    return t.Const((), q)


def _problem(split=False):
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    dims = (g.dim("groups", base_size=3), d) if split else (d,)
    h = g.linear(g.input("x", g.dim("features", base_size=4), encoding="dense"), dims, "lift")
    return g, h, t.Input((t.B, t.P, *t.features(h.dims)), 0)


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


@pytest.mark.parametrize("eps", [0., 1.e-6, 100.])
def test_respelt_floor_actions(monkeypatch, eps):
    from dataclasses import replace
    from tensor_engine.primitives.base import floor_bound

    g, h, x = _problem()
    op = g.norm(h, "probe", gain=False, eps=eps).producer
    rule = of(op)
    original = rule.defn(op)
    s = co("add", red("mean", x.labels[2:], co("sq", x)), c(eps))
    for out in (co("mul", co("rsqrt", s), x), co("div", x, co("sqrt", s))):
        definition = replace(original, out=out)
        monkeypatch.setattr(rule, "defn", lambda _: definition)
        assert floor_bound(op) == (eps > 1)
        action = rule.rescaling(op)
        assert (x.index in action.degrees) == (eps < 1)
        assert bool(action.stated) == (0 < eps < 1)
