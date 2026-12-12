"""A new definition composes the same certified rules and refusals as its unfused graph."""
import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.defn import term as t
from tensor_engine.errors import DerivationError
from tensor_engine.objectives import MSE


def _program(case, fused):
    g = Graph()
    d, source = g.dim("d", width=1), g.dim("in")
    i, j = t.feature(d), t.feature(d, "/out")
    w = t.Param((j, i), (("out_dims", 0), ("in_dims", 0)))
    x = g.input("x", d, encoding="dense")
    y = g.input("y", d, encoding="dense")

    def build(out, inputs, reference, factor=Mono()):
        return g.define(t.Defn(out), inputs, "f", factor=factor) if fused else reference()

    if case == "conv":
        x.layout = y.layout = ("batch", d, g.seq)
        tap = g.dim("tap", base_size=3)
        l = t.feature(tap)
        patch = t.move((t.B, i, t.P, l), t.Aff(t.P, t.P, l, lo=1, hi=1, kernel=3), t.Input((t.B, i, t.P), 0))
        kernel = t.Param((j, i, l), (*w.slots, ("in_dims", 1)))
        out = t.co("mul", t.ein((t.B, j, t.P), patch, kernel), t.Input((t.B, j, t.P), 1))

        def reference():
            h = g.conv(x, d, tap, "f_0")
            h.producer.attrs["spatial"] = dict(kernel_size=(3,), padding=(1,))
            return g.mul(h, y, "f")

        result = build(out, [x, y], reference)
    elif case == "softmax":
        pair = g.dim("pair", base_size=2)
        p = t.feature(pair)
        logits = g.linear(x, pair, "logits")
        one = g.dim("one", base_size=1)
        h = t.feature(one)
        left, right = g.linear(y, d, "left"), g.linear(y, d, "right")
        weights = t.softmax(t.Input((t.B, t.P, p), 0), p)
        values = [t.move((t.B, t.P, h, i), t.Bc(h, 1), t.Input((t.B, t.P, i), k)) for k in (1, 2)]
        both = t.move((t.B, t.P, p, i), t.Cat(p, (h, h)), *values)
        out = t.ein((t.B, t.P, i), weights, both)

        def reference():
            w = g.feature_softmax(logits, pair, "f_0")
            a, b = [g.expand(z, (one, d), f"f_{k}", new=(0,)) for k, z in enumerate((left, right), 1)]
            return g.mix(w, g.concat([a, b], (pair, d), "f_3"), pair, "f")

        result = build(out, [logits, left, right], reference)
    else:
        x = g.linear(g.input("data", source, encoding="dense"), d, "embed")
        a, b = (t.Input((t.B, t.P, i), k) for k in range(2))
        if case in ("glu", "unbounded"):
            fn = "exp" if case == "unbounded" else "silu"
            gate = t.co(fn, t.ein((t.B, t.P, j), a, w))
            result = build(t.co("mul", gate, t.Input(gate.labels, 1)), [x, y],
                           lambda: g.mul(g.act(g.linear(x, d, "f_0"), fn, "f_1"), y, "f"))
        elif case == "shift":
            out = t.co("mul", t.Fac(), t.co("tanh", t.co("add", a, b)))
            result = build(out, [x, y], lambda: g.scale(g.act(g.add(x, y, "f_0"), "tanh", "f_1"), None, "f"), None)
        else:
            square = t.red("mean", (i,), t.co("sq", a))
            unit = t.co("mul", a, t.co("rsqrt", t.co("add", square, t.Const((), 1e-5))))
            result = build(t.co("relu", unit), [x],
                           lambda: g.act(g.norm(x, "f_0", gain=False, eps=1e-5), "relu", "f"))
        result = g.linear(result, source, "readout")
    g.loss(result, MSE)
    d = derive_for(g, ADAM)
    return parameterize(d, ADAM), d.factors, d.stated


@pytest.mark.parametrize("case", ["glu", "shift", "rms", "softmax", "conv", "unbounded"])
def test_a_definition_is_enough(case):
    if case == "unbounded":
        with pytest.raises(DerivationError, match="bounded input range") as reference:
            _program(case, False)
        with pytest.raises(DerivationError) as compiled:
            _program(case, True)
        assert str(compiled.value) == str(reference.value)
    else:
        assert _program(case, True) == _program(case, False)


def test_a_weighted_parameter_differential_cannot_lower_to_a_plain_weight():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    y = t.Input((t.B, t.P, t.feature(d)), 0)
    w = t.Param(y.labels[-1:], (("out_dims", 0),))
    assert g.define(t.Defn(t.co("mul", y, w)), [x], "plain").dims == x.dims
    masked = t.Param(w.labels, w.slots, differential=t.Const((), 0.))
    with pytest.raises(DerivationError, match="weighted parameter differential"):
        g.define(t.Defn(t.co("mul", y, masked)), [x], "masked")
