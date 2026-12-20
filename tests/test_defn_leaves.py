"""Coefficient and execution boundary of pointwise user terms."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, parameterize
from tensor_engine.assumptions import INDEPENDENT_FACTORS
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
            args.append(sample(8))
        values[op.output] = of(op).run(op, [values[x] for x in op.inputs], args[-1] if op.param else None, ctx)
    actual = values[ops[-1].output]
    expected = reference(*args)
    torch.testing.assert_close(actual, expected)
    seed = sample(*actual.shape)
    for a, b in zip(torch.autograd.grad(actual, args, seed), torch.autograd.grad(expected, args, seed), strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("branches,formula,reference", [
    (True, lambda a, b, w: co("mul", a, co("tanh", b)), lambda a, b: a * b.tanh()),
    (True, lambda a, b, w: co("add", a, co("mul", co("sigmoid", a), b)), lambda a, b: a + a.sigmoid() * b),
    (True, lambda a, b, w: co("add", co("gelu", a), co("tanh", b)),
     lambda a, b: torch.nn.functional.gelu(a) + b.tanh()),
    (False, lambda x, w: co("add", x, co("mul", w, co("tanh", x))), lambda x, w: x + w * x.tanh()),
    (False, lambda x, w: co("add", co("mul", x, co("sub", t.Const((), 1), w)), co("mul", w, co("tanh", x))),
     lambda x, w: torch.lerp(x, x.tanh(), w)),
    (False, lambda x, w: co("mul", co("add", x, t.Param(w.labels)), w), lambda x, b, w: (x + b) * w),
    (True, lambda a, b, w: co("add", co("mul", co("sub", b, a), w), a), lambda a, b, w: a + w * (b - a)),
    (False, lambda x, w: co("mul", t.Const((), 3.), co("mul", x, w)), lambda x, w: 3 * x * w),
], ids=["glu_tanh", "gated_residual", "parallel_act", "scaled_residual", "lerp_rewritten",
        "bias_before_gain", "difference_first", "constant_outside"])
def test_pointwise_coefficients(branches, formula, reference):
    g, xs, ports = _graph(branches)
    start = len(g.ops)
    out = formula(*ports, t.Param(ports[0].labels[-1:]))
    y = g.define(t.Defn(out), xs, "probe")
    _execute(xs, g.ops[start:], reference)
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert not d.unsound and not d.issues and not d.unsettled
    rules = parameterize(d, ADAM)
    n = Mono.of(width=1)
    assert d.forward[y.name] == Mono()
    assert set(rules) == set(g.params)
    for name, rule in rules.items():
        assert not rule.refused and rule.multiplier == Mono()
        if name == "head":
            assert (rule.init_std, rule.lr, rule.eps) == (-n, -n, Mono())
        elif name in ("a", "b"):
            assert (rule.init_std, rule.lr, rule.eps) == (-n * Fraction(1, 2), -n, -n)
        else:
            assert (rule.init_std, rule.lr, rule.eps) == (None if g.params[name].zero_init else Mono(), Mono(), -n)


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
        with pytest.raises(DerivationError, match="certified negation"):
            g.define(definition, xs, "out")
    assert "out_neg" not in g.tensors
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
