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
    d = derive_for(g, ADAM)
    assert not d.unsettled and not d.issues and not d.unsound
    params = parameterize(d, ADAM)
    assert set(params) == {"lift", "head"} and all(not r.refused for r in params.values())
    return {k: (r.init_std, r.multiplier, r.lr) for k, r in params.items()}


def _execution(g, h, y, reference):
    x = torch.linspace(-3, 3, 48, dtype=torch.float64, requires_grad=True).view(2, 3, 8)
    ctx = Context(lambda d: d.base_size, lambda d: d.base_size, lambda op: 1.,
                  lambda op: 1., lambda op: 1., lambda op: 1, {}, dtype=x.dtype)
    values = {h.name: x}
    for op in g.ops[1:]:
        values[op.output.name] = of(op).run(op, [values[v.name] for v in op.inputs], None, ctx)
    actual, expected = values[y.name], reference(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(expected.sum(), x))


@pytest.mark.parametrize("expr,reference,named", [
    pytest.param(lambda x: co("div", x, co("add", c(1), co("exp", co("neg", x)))), F.silu, "silu", id="silu_exp"),
    pytest.param(_sigmoid, torch.sigmoid, "sigmoid", id="sigmoid_tanh"),
    pytest.param(_gelu, lambda x: F.gelu(x, approximate="tanh"), "gelu_tanh", id="gelu_tanh_hand"),
    pytest.param(lambda x: co("max", x, c(0)), F.relu, "relu", id="relu_max"),
    pytest.param(lambda x: co("add", co("relu", x), co("relu", co("neg", x))), torch.abs, "abs", id="abs_relu"),
    pytest.param(lambda x: co("mul", x, co("sigmoid", x)), F.silu, "silu", id="swish_hand"),
    pytest.param(lambda x: co("mul", co("sigmoid", x), x), F.silu, "silu", id="silu_gate"),
    pytest.param(lambda x: co("mul", x, _sigmoid(x)), F.silu, "silu", id="silu_tanh"),
    pytest.param(lambda x: co("max", x, co("neg", x)), torch.abs, "abs", id="abs_max"),
    pytest.param(lambda x: co("abs", co("abs", x)), torch.abs, "abs", id="abs_twice"),
    pytest.param(lambda x: co("div", x, co("add", co("abs", x), c(1))), F.softsign, None, id="softsign"),
    pytest.param(lambda x: co("add", x, co("sin", x)), lambda x: x + x.sin(), None, id="sine_skip"),
    pytest.param(lambda x: co("tanh", co("silu", x)), lambda x: F.silu(x).tanh(), None, id="smooth_clip"),
    pytest.param(lambda x: co("sigmoid", co("sin", x)), lambda x: x.sin().sigmoid(), None, id="phase_gate"),
    pytest.param(lambda x: co("sqrt", t.red("mean", (t.P,), co("sq", x))),
                 lambda x: x.square().mean(1).sqrt(), None, id="rms_pool"),
    pytest.param(lambda x: co("neg", co("tanh", co("neg", x))), torch.tanh, "tanh", id="tanh_odd"),
    pytest.param(lambda x: co("neg", co("sin", co("neg", x))), torch.sin, "sin", id="sin_odd"),
    pytest.param(lambda x: co("gelu", co("identity", x)), F.gelu, "gelu", id="gelu_identity"),
    pytest.param(lambda x: co("identity", co("softplus", x)), F.softplus, "softplus", id="softplus_identity"),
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
    monkeypatch.setattr(core, "available", lambda: False)
    with pytest.raises(DerivationError, match="core unavailable"):
        g.define(t.Defn(co("sq", x)), [h], "sq")
    _coefficients(g, g.define(t.Defn(co("relu", x)), [h], "named"))


def test_exp_needs_a_growing_certificate():
    from tests.test_claims_elementwise import _Ctx

    class Fixed(_Ctx):
        def require_le(self, expr, bound, why):
            if not expr.le(bound):
                raise DerivationError(why)

    g, h, x = _lift()
    op = g.define(t.Defn(co("exp", co("identity", x))), [h], "exp").producer
    with pytest.raises(DerivationError, match="growing scalar chart certificate"):
        rules.forward(op, [Mono.of(width=1)], None, Fixed())
