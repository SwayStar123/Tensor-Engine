"""Normalisers as user definitions, compared with independently built coefficient problems."""
import pytest

from tensor_engine import ADAM, CoreUnavailableWarning, DerivationError, Graph, core, derive_for, parameterize, rule_memo
from tensor_engine.assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, NONZERO_NORM_ROWS,
                                       NORM_EPS_NEGLIGIBLE)
from tensor_engine.defn import term as t
from tensor_engine.defn.term import co, red
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of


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
    return {k: (r.init_std, r.multiplier, r.lr) for k, r in rules.items()}, d.numeric_scales


@pytest.mark.parametrize("case", ["layer_hand", "layer_div", "rms_two_axes", "eps_first", "product",
                                  "inverse_first", "l2_floor"])
def test_quadratic_coefficients(case):
    split = case == "rms_two_axes"
    g, h, x = _problem(split)
    axes = x.labels[2:]
    centre = case.startswith("layer")
    summed = case == "l2_floor"
    if centre:
        x = co("sub", x, red("mean", axes, x))
    s = red("sum" if summed else "mean", axes, co("mul", x, x) if case == "product" else co("sq", x))
    v = co("add", c(1e-6), s) if case == "eps_first" else co("add", s, c(1e-6))
    inv = co("rsqrt", v)
    out = co("mul", inv, x) if case == "inverse_first" else co("mul", x, inv)
    if case == "layer_div":
        out = co("div", x, co("sqrt", v))
    ref, z, _ = _problem(split)
    y = ref.norm(z, "probe", gain=False, eps=1e-6, kind="layer" if centre else "l2" if summed else "rms")
    assert _coefficients(g, g.define(t.Defn(out), [h], "probe")) == _coefficients(ref, y)


@pytest.mark.parametrize("case", ["powermean4", "pow4", "mean_abs_norm", "max_norm", "max_neg", "two_axis_max"])
def test_missing_profile_refuses_coefficients(case):
    g, h, x = _problem(case == "two_axis_max")
    axes = x.labels[2:]
    magnitude = co("max", x, co("neg", x)) if case == "max_neg" else co("abs", x)
    if case == "powermean4":
        m = red("mean", axes, co("sq", co("sq", x)))
        divisor = co("sqrt", co("sqrt", co("add", m, c(1e-6))))
    elif case == "pow4":
        divisor = co("pow", red("mean", axes, co("pow", x, c(4))), c(.25))
    else:
        divisor = red("mean" if case == "mean_abs_norm" else "max", axes, magnitude)
    definition = t.Defn(co("div", x, divisor))
    if case == "powermean4":
        assert isinstance(core.degrees(h.producer, definition).inputs[0], core.FloorDegree)
    else:
        assert core.ray(h.producer, definition, x.index, x.labels[:2])
    with pytest.raises(DerivationError, match="sphere profile"):
        _coefficients(g, g.define(definition, [h], "probe"))


@pytest.mark.parametrize("variant", ["rms", "layer", "l2"])
def test_no_core_keeps_norm_conditional(monkeypatch, variant):
    g, h, _ = _problem()
    y = g.norm(h, "probe", kind=variant, eps=0.)
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    core.clear_cache()
    monkeypatch.setattr(core, "_LIB", None)
    op = y.producer
    assert core.degrees(op, of(op).defn(op)) is None
    scale = of(op).rescaling(op)
    assert scale.stated[0] == (NORM_EPS_NEGLIGIBLE,)
    share = BOUNDED_CENTRED_SHARE if variant == "layer" else BOUNDED_RADIAL_SHARE
    assert {share, NONZERO_NORM_ROWS} <= set(of(op).own_stated(op))
    with pytest.warns(CoreUnavailableWarning), rule_memo.scope(fresh=True):
        result = derive_for(g, ADAM)
    assert core.UNAVAILABLE in result.stated


def test_grouped_centre_uses_the_same_partition_for_both_moments():
    import torch
    from types import SimpleNamespace
    from tensor_engine.graph import Reduction

    g, h, x = _problem()
    axes = x.labels[2:]
    z = co("sub", x, red("mean", axes, x, groups=2))
    s = red("mean", axes, co("sq", z), groups=2)
    source = t.Defn(co("mul", z, co("rsqrt", co("add", s, c(1e-6)))))
    y = g.define(source, [h], "probe")
    op = y.producer
    data = torch.arange(16., dtype=torch.float64).reshape(2, 1, 8)
    actual = of(op).run(op, [data], None, SimpleNamespace(dtype=data.dtype))
    expected = torch.nn.functional.group_norm(data.squeeze(1), 2, eps=1e-6)
    torch.testing.assert_close(actual.squeeze(1), expected)
    ref, raw, _ = _problem()
    groups = Reduction.of(ref, raw.dims, "probe", groups=2)
    expected = ref.norm(raw, "probe", gain=False, over=groups, kind="layer", eps=1e-6)
    assert _coefficients(g, y) == _coefficients(ref, expected)
