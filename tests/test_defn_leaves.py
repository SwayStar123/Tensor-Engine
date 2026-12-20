"""Coefficient and execution boundary of pointwise user terms."""
import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, parameterize
from tensor_engine.assumptions import INDEPENDENT_FACTORS, MULTIPLIER_SCALE_BOUNDS, PRODUCT_CHANGE_MOMENTS
from tensor_engine.claims import MONOMIAL_EXPONENT
from tensor_engine.defn import rules, term as t
from tensor_engine.defn.term import co
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.torch_ops import Context


def _graph(branches):
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    x = g.linear(g.input("x", g.dim("features", base_size=4), encoding="dense"), d, "lift")
    xs = [g.linear(x, d, k) for k in ("a", "b")] if branches else [x]
    return g, xs, [t.Input((t.B, t.P, *t.features(v.dims)), i) for i, v in enumerate(xs)]


def _execute(xs, ops, reference):
    rng = torch.Generator().manual_seed(7)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64, requires_grad=True)

    values = {x: sample(2, 3, 8) for x in xs}
    args = list(values.values())
    ctx = Context(lambda d: d.base_size, lambda d: d.base_size, lambda op: op.attrs.get("base_factor", 1.),
                  lambda op: 1., lambda op: 1., lambda op: 1, {}, dtype=torch.float64)
    for op in ops:
        if op.param:
            args.append(sample(*(d.base_size for d in op.param.shape)))
        values[op.output] = of(op).run(op, [values[x] for x in op.inputs], args[-1] if op.param else None, ctx)
    actual = values[ops[-1].output]
    expected = reference(*args)
    torch.testing.assert_close(actual, expected)
    seed = sample(*actual.shape)
    for a, b in zip(torch.autograd.grad(actual, args, seed), torch.autograd.grad(expected, args, seed), strict=True):
        torch.testing.assert_close(a, b)


def _reweighted(g, x):
    w = g.bias(g.zero(x, "carrier"), "w", x.dims, zero_init=False)
    left = g.offset(g.scale(w, Mono(), "negative", base_factor=-1.), "left", value=1.)
    return g.add(g.mul(x, left, "start"), g.mul(w, g.act(x, "tanh", "end"), "weighted"), "probe")


def _difference(g, a, b):
    return g.add(a, g.scale(b, Mono(), "neg", base_factor=-1.), "diff")


def _coefficients(g, y):
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert not d.unsound and not d.issues and not d.unsettled
    params = parameterize(d, ADAM)
    assert set(params) == set(g.params) and all(not r.refused for r in params.values())
    return d.forward[y.name], [(params[k].init_std, params[k].multiplier, params[k].lr, params[k].eps)
                               for k in g.params]


@pytest.mark.parametrize("branches,formula,reference,build", [
    (True, lambda a, b, w: co("mul", a, co("tanh", b)), lambda a, b: a * b.tanh(),
     lambda g, a, b: g.mul(a, g.act(b, "tanh", "gate"), "probe")),
    (True, lambda a, b, w: co("add", a, co("mul", co("sigmoid", a), b)), lambda a, b: a + a.sigmoid() * b,
     lambda g, a, b: g.add(a, g.mul(g.act(a, "sigmoid", "gate"), b, "write"), "probe")),
    (True, lambda a, b, w: co("add", co("gelu", a), co("tanh", b)),
     lambda a, b: torch.nn.functional.gelu(a) + b.tanh(),
     lambda g, a, b: g.add(g.act(a, "gelu", "l"), g.act(b, "tanh", "r"), "probe")),
    (False, lambda x, w: co("add", x, co("mul", w, co("tanh", x))), lambda x, w: x + w * x.tanh(),
     lambda g, x: g.add(x, g.gain(g.act(x, "tanh", "v"), "weight", x.dims), "probe")),
    (False, lambda x, w: co("add", co("mul", x, co("sub", t.Const((), 1), w)), co("mul", w, co("tanh", x))),
     lambda x, w: torch.lerp(x, x.tanh(), w), _reweighted),
    (False, lambda x, w: co("mul", co("add", x, t.Param(w.labels)), w), lambda x, b, w: (x + b) * w,
     lambda g, x: g.gain(g.bias(x, "b"), "probe", x.dims)),
    (True, lambda a, b, w: co("add", co("mul", co("sub", b, a), w), a), lambda a, b, w: a + w * (b - a),
     lambda g, a, b: g.lerp(a, b, "probe", "w", a.dims)),
    (False, lambda x, w: co("mul", t.Const((), 3.), co("mul", x, w)), lambda x, w: 3 * x * w,
     lambda g, x: g.scale(g.gain(x, "w", x.dims), Mono(), "probe", base_factor=3.)),
    (False, lambda x, w: co("sub", x, co("sigmoid", x)), lambda x: x - x.sigmoid(),
     lambda g, x: _difference(g, x, g.act(x, "sigmoid", "s"))),
    (True, lambda a, b, w: co("mul", a, co("tanh", co("sub", a, b))), lambda a, b: a * (a - b).tanh(),
     lambda g, a, b: g.mul(a, g.act(_difference(g, a, b), "tanh", "gate"), "probe")),
    (False, lambda x, w: co("add", t.Const((), 2.), co("mul", co("tanh", x), w)), lambda x, w: 2 + w * x.tanh(),
     lambda g, x: g.offset(g.gain(g.act(x, "tanh", "t"), "w", x.dims), "probe", value=2.)),
    (False, lambda x, w: co("mul", t.Param(()), x), lambda x, w: w * x, lambda g, x: g.gain(x, "probe", ())),
    (False, lambda x, w: co("div", x, t.Const((), 4)), lambda x: x / 4,
     lambda g, x: g.scale(x, Mono(), "probe", base_factor=.25)),
], ids=["glu_tanh", "gated_residual", "parallel_act", "scaled_residual", "lerp_rewritten",
        "bias_before_gain", "difference_first", "constant_outside", "sigmoid_correction",
        "contrast_gate", "offset_gate", "gain_swapped", "quarter_div"])
def test_pointwise_coefficients(branches, formula, reference, build):
    g, xs, ports = _graph(branches)
    start = len(g.ops)
    out = formula(*ports, t.Param(ports[0].labels[-1:]))
    y = g.define(t.Defn(out), xs, "probe")
    _execute(xs, g.ops[start:], reference)
    ref, inputs, _ = _graph(branches)
    assert _coefficients(g, y) == _coefficients(ref, build(ref, *inputs))


@pytest.mark.parametrize("apart,native", [(True, True), (True, False), (False, True)])
def test_product_law(monkeypatch, apart, native):
    g, (a,), (x,) = _graph(False)
    data = g.input("ids", g.dims["features"], "position_index") if apart else g.tensors["x"]
    b = g.linear(data, a.dims, "other")
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    y = g.define(t.Defn(co("mul", x, t.Input(x.labels, 1))), [a, b], "product")
    g.loss(g.linear(y, g.dim("out"), "head"))
    result = derive_for(g, ADAM)
    assert INDEPENDENT_FACTORS not in result.stated
    if apart and native:
        assert "mul_forward" in result.claims_read and "monomial_exponent" not in result.claims_read
    else:
        assert "monomial_exponent" in result.claims_read and "mul_forward" not in result.claims_read
        assert set(MONOMIAL_EXPONENT.rests) <= set(result.row_regimes["forward", "product"])


def test_refuse_uncertified_denominator():
    g, xs, (a, b) = _graph(True)
    for denominator in (b, t.Const((), 0.), t.Const(a.labels, 0., like=a)):
        with pytest.raises(DerivationError, match="denominator"):
            g.define(t.Defn(co("div", a, denominator)), xs, "quotient")
    assert g.define(t.Defn(co("div", a, t.Const((), 2))), xs, "half").dims == xs[0].dims
    assert rules.read(t.Param(a.labels[-1:])).transfer.parameter is not None


def test_shared_storage_needs_a_common_pointwise_carrier():
    g, (x,), (a,) = _graph(False)
    w = t.Param(a.labels[-1:])
    shared = co("add", co("mul", a, w), w)
    with pytest.raises(DerivationError, match="pointwise use"):
        g.define(t.Defn(t.Stop(shared)), (x,), "bad")
    assert set(g.params) == {"lift"}
    g.define(t.Defn(shared), (x,), "out")
    assert len(g.params) == 2


def test_a_second_factor_is_not_a_unit_order_table():
    g, (x,), (a,) = _graph(False)
    op = g.scale(x, Mono.of(width=-1), "scale").producer
    declared = of(op).rule_set
    assert rules.instantiate(op, co("mul", a, t.Fac()), declared) is declared
    with pytest.raises(DerivationError, match="registered instruction"):
        rules.instantiate(op, co("mul", co("mul", a, t.Fac()), t.Fac()), declared)


def test_an_incorrect_negative_edge_is_not_subtraction(monkeypatch):
    g, xs, (a, b) = _graph(True)
    definition = t.Defn(co("sub", a, b))
    scale = g.scale
    with monkeypatch.context() as patch:
        patch.setattr(g, "scale", lambda x, k, n, **kw: scale(x, k, n, base_factor=-2.))
        with pytest.raises(DerivationError, match="same computation"):
            g.define(definition, xs, "out")
    assert "out_0" not in g.tensors
    assert g.define(definition, xs, "out").dims == xs[0].dims


def test_fused_action_proof_requires_the_composed_program():
    g, xs, (a, b) = _graph(True)
    op = g.lerp(*xs, "out", "weight", xs[0].dims).producer
    declared = of(op).rule_set

    def expression(operation):
        return co("add", a, co("mul", t.Param(a.labels[-1:]), co(operation, b, a)))

    assert rules.instantiate(op, expression("sub"), declared) is declared
    with pytest.raises(DerivationError, match="registered instruction"):
        rules.instantiate(op, expression("add"), declared)


def test_leaf_premises_without_core(monkeypatch):
    g, (a, b), _ = _graph(True)
    ops = [g.gain(a, "gain", a.dims), g.bias(a, "bias", a.dims), g.offset(a, "offset", value=2.),
           g.scale(a, Mono(), "scale"), g.lerp(a, b, "blend", "w", a.dims)]
    monkeypatch.setattr(core, "_LIB", None)
    for y in ops:
        op = y.producer
        p = of(op)
        assert rules.instantiate(op, p.defn(op).out, p.rule_set) is p.rule_set
        assert not p.decided(op)
    gain, _, _, scale, blend = (y.producer for y in ops)
    assert MULTIPLIER_SCALE_BOUNDS in of(scale).stated(scale)
    assert of(gain).assumes == (PRODUCT_CHANGE_MOMENTS, MULTIPLIER_SCALE_BOUNDS)
    assert MULTIPLIER_SCALE_BOUNDS in of(blend).stated(blend)
    assert not of(ops[1].producer).assumes and not of(ops[2].producer).assumes
    assert all(PRODUCT_CHANGE_MOMENTS in of(op).stated(op) for op in (gain, blend))


def test_product_selection_is_not_frozen_by_a_prior_rule_read(monkeypatch):
    from tensor_engine import measurable
    from tensor_engine.defn import memo
    g, (a,), (x,) = _graph(False)
    b = g.linear(g.input("ids", g.dims["features"], "position_index"), a.dims, "other")
    with memo.scope():
        y = g.define(t.Defn(co("mul", x, t.Input(x.labels, 1))), [a, b], "product")
        op = y.producer
        of(op)._rules(op)
        g.loss(g.linear(y, g.dim("out"), "head"))
        independent = derive_for(g, ADAM)
        assert "mul_forward" in independent.claims_read
        with monkeypatch.context() as patch:
            patch.setattr(measurable.Facts, "moments", property(lambda self: {}))
            unknown = derive_for(g, ADAM)
        assert "monomial_exponent" in unknown.claims_read
        assert independent.forward == unknown.forward
        for result in (independent, unknown):
            assert not result.unsound and not result.issues and not result.unsettled
        def coeffs(d):
            return {k: (v.init_std, v.multiplier, v.lr, v.eps) for k, v in parameterize(d, ADAM).items()}
        assert coeffs(independent) == coeffs(unknown)
