"""Normalisers as user definitions, compared with independently built coefficient problems."""
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, CoreUnavailableWarning, DerivationError, Graph, core, derive_for, parameterize, rule_memo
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


def _coefficients(g, y):
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert not d.unsettled and not d.unsound and not d.issues
    rules = parameterize(d, ADAM)
    assert set(rules) == set(g.params) and all(not r.refused for r in rules.values())
    return ({k: (r.init_std, r.multiplier, r.lr, r.refused) for k, r in rules.items()},
            d.numeric_scales, sorted(a.name for a in d.stated))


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
    ref, z, _ = _problem(split)
    y = ref.norm(z, "probe", gain=False, eps=eps, clamp="clamp" in case,
                 kind="layer" if centre else "l2" if summed else "rms")
    assert _coefficients(g, g.define(t.Defn(out), [h], "probe")) == _coefficients(ref, y)


@pytest.mark.parametrize("case", ["powermean4", "pow4", "mean_abs_norm", "mean_abs", "max_norm", "max_neg",
                                  "two_axis_max"])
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
        divisor = red("mean" if case.startswith("mean_abs") else "max", axes, magnitude)
        if case == "mean_abs_norm":
            divisor = co("add", divisor, c(1e-6))
    definition = t.Defn(co("div", x, divisor))
    op = SimpleNamespace(inputs=(h,))  # The proposed op takes h, not the inputs of its producer.
    if case in ("powermean4", "mean_abs_norm"):
        assert isinstance(core.degrees(op, definition).inputs[0], core.FloorDegree)
    else:
        assert core.ray(op, definition, x.index, x.labels[:2])
    # The value certificate above is not a coefficient rule.
    with pytest.raises(DerivationError, match="coordinatewise value, finite-change and adjoint claim"):
        _coefficients(g, g.define(definition, [h], "probe"))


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
    reason = "ungrouped trailing feature statistic" if groups == centres else "coordinatewise value, finite-change"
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
        g.define(normalise(Offset((), 0.)), [h], "probe")
    ref, z, _ = _problem()
    y = ref.norm(z, "probe", gain=False, eps=0.)
    assert _coefficients(g, g.define(normalise(c(0.)), [h], "probe")) == _coefficients(ref, y)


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
