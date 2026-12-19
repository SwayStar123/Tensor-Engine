"""The first-step rules `defn.linear_step` reads from an op's term are structural: respellings of a shipped term (operand
order, constants, nested sums and negations) give the shipped coefficients, variants made of the same constructors
agree across readers, and a term whose parameter gradient or independence is not derived refuses."""
import functools
import math
from dataclasses import fields, is_dataclass, replace

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for, measurable, parameterize
from tensor_engine.along import Along
from tensor_engine.defn import term
from tensor_engine.defn.linear_step import step_rule
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.primitives.base import FirstStepRefused
from tensor_engine.step_constants import Stat, StepContext, affine_gaussian_moments
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.use_kernels import Uses
from tensor_engine.validate import _ratios_of

co, walk = term.co, term.walk
KINDS = ("add", "residual", "mul", "act", "bias", "gain", "offset", "dropout")


def C(v):
    return term.Const((), v)


@functools.cache
def _world():
    g = Graph()
    w = g.dim("width", width=1)
    a, b = (g.input(name, w, encoding="dense") for name in "ab")
    s = g.stream(a, "s", depth=Mono.of(depth=1))
    ops = {"add": g.add(a, b), "mul": g.mul(a, b)}
    h = g.act(ops["add"], "relu", name="act")
    ops["act"] = h
    ops["bias"] = g.bias(ops["mul"], "bias", zero_init=False)
    ops["gain"] = g.gain(h, "gain", (w,))
    ops["offset"] = g.offset(ops["bias"], "off", value=0.5)
    ops["dropout"] = g.dropout(ops["gain"], 0.25, "drop")
    ops["residual"] = g.residual(s, ops["dropout"], "res")
    g.loss(g.linear(g.add(ops["offset"], ops["residual"]), g.dim("classes"), "W"), CROSS_ENTROPY)
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, d, parameterize(d, ADAM), Shape({"width": 8, "classes": 4}, _ratios_of({"width": 1}), {"s": 2}))
    ctx = replace(model.ctx, seq_len=3, notes={})
    sc = StepContext(ctx, 2, 3, tracked=frozenset(), facts=measurable.analyse(g))
    return {k: t.producer for k, t in ops.items()}, sc


def _fixture(kind):
    ops, sc = _world()
    op = ops[kind]
    defn = of(op).defn(op)
    mean = 0.0 if kind == "act" else 0.4    # a derived nonzero mean shows a sign flip (a scalar function reads it centred)
    kurt = affine_gaussian_moments(mean, 1.0, math.sqrt(1 - mean * mean))[2]
    xs = [Stat(1.2, rho=0.2, along=Along(mean), kurt=kurt), Stat(0.7, along=Along(-0.3))][:len(op.inputs)]
    return op, defn, xs, sc


def _leaves(defn):
    nodes = walk(defn.out)
    first = {type(n): n for n in reversed(nodes)}
    inputs = {n.index: n for n in nodes if isinstance(n, term.Input)}
    return (inputs[0], inputs.get(1), first.get(term.Param), first.get(term.Fac), first.get(term.Draw),
            first.get(term.Const))


def _flat(x):
    if is_dataclass(x) and not isinstance(x, type):
        return [v for f in fields(x) if f.name != "context" for v in _flat(getattr(x, f.name))]
    if isinstance(x, np.ndarray):
        return x.ravel().tolist()
    if isinstance(x, (tuple, list)):
        return [v for e in x for v in _flat(e)]
    if hasattr(x, "__dict__") and not callable(x) and not isinstance(x, term.Term):
        return _flat(tuple(vars(x).values()))
    return [] if callable(x) else [x]


def _numbers(rule, sc):
    """The rule's coefficients, its backward on a fixed gradient and its parameter's gradient law."""
    g = Stat(0.8, abs_mean=0.6, kurt=4.0, rho=0.1, loss_kernel=Uses(np.eye(sc.seq_len), 0.0))
    return _flat((rule, rule.backward(g), None if rule.gradient is None else rule.gradient(g)))


def _assert_equal(rule, expected, sc):
    got, want = _numbers(rule, sc), _numbers(expected, sc)
    assert len(got) == len(want)
    for u, v in zip(got, want):
        assert u == pytest.approx(v, rel=1e-12, abs=0.0) if isinstance(v, float) else u == v


def _derive(kind, out):
    op, defn, xs, sc = _fixture(kind)
    body = out(*_leaves(defn))
    wrapped = replace(defn.out, step=body) if isinstance(defn.out, term.Fold) else body
    rule = step_rule(replace(defn, out=wrapped), op, xs, sc)
    assert rule is not None
    return rule


def _shipped(kind):
    op, defn, xs, sc = _fixture(kind)
    return step_rule(defn, op, xs, sc)


# per kind: the shipped term's body respelled from its leaves (x, y, parameter, multiplier, draw, constant)
RESPELLINGS = {
    "add": [lambda a, b, w, f, m, k: co("add", b, a),
            lambda a, b, w, f, m, k: co("add", co("add", a, C(0)), b),
            lambda a, b, w, f, m, k: co("sub", a, co("neg", b)),
            lambda a, b, w, f, m, k: co("neg", co("neg", co("add", a, b))),
            lambda a, b, w, f, m, k: co("div", co("mul", co("add", a, b), C(2)), C(2)),
            lambda a, b, w, f, m, k: co("add", a, co("add", b, term.Stop(C(0))))],
    "residual": [lambda x, y, w, f, m, k: co("add", co("mul", f, y), x),
                 lambda x, y, w, f, m, k: co("sub", x, co("neg", co("mul", y, f))),
                 lambda x, y, w, f, m, k: co("add", co("add", x, C(0)), co("div", co("mul", y, co("mul", f, C(2))),
                                                                          C(2)))],
    "mul": [lambda a, b, w, f, m, k: co("mul", b, a),
            lambda a, b, w, f, m, k: co("mul", co("mul", C(1), a), b),
            lambda a, b, w, f, m, k: co("mul", a, co("div", co("mul", b, C(2)), C(2))),
            lambda a, b, w, f, m, k: co("neg", co("neg", co("mul", a, b)))],
    "act": [lambda x, y, w, f, m, k: co("relu", co("mul", C(1), x)),
            lambda x, y, w, f, m, k: co("relu", co("add", x, C(0))),
            lambda x, y, w, f, m, k: co("relu", co("neg", co("neg", x))),
            lambda x, y, w, f, m, k: co("mul", C(1), co("relu", x)),
            lambda x, y, w, f, m, k: co("relu", co("div", co("mul", x, C(2)), C(2)))],
    "bias": [lambda x, y, w, f, m, k: co("add", w, x),
             lambda x, y, w, f, m, k: co("add", co("add", x, C(0)), w),
             lambda x, y, w, f, m, k: co("sub", x, co("neg", w)),
             lambda x, y, w, f, m, k: co("div", co("mul", co("add", x, w), C(2)), C(2))],
    "gain": [lambda x, y, w, f, m, k: co("mul", w, x),
             lambda x, y, w, f, m, k: co("mul", co("mul", C(1), x), w),
             lambda x, y, w, f, m, k: co("div", co("mul", x, co("mul", w, C(2))), C(2))],
    "offset": [lambda x, y, w, f, m, k: co("add", k, x),
               lambda x, y, w, f, m, k: co("add", co("add", x, C(0)), k),
               lambda x, y, w, f, m, k: co("sub", x, co("neg", k)),
               lambda x, y, w, f, m, k: co("div", co("mul", co("add", x, k), C(2)), C(2))],
    "dropout": [lambda x, y, w, f, m, k: co("mul", m, x),
                lambda x, y, w, f, m, k: co("mul", co("mul", C(1), x), m),
                lambda x, y, w, f, m, k: co("mul", co("add", x, C(0)), m),
                lambda x, y, w, f, m, k: co("div", co("mul", co("mul", x, m), C(2)), C(2))],
}
CASES = [(kind, i) for kind in KINDS for i in range(len(RESPELLINGS[kind]))]


@pytest.mark.parametrize("kind, i", CASES)
def test_a_respelled_term_gives_the_shipped_coefficients(kind, i):
    """Operand order, units, zeros, stops on constants and paired scalings do not change the derived rule."""
    _, _, _, sc = _fixture(kind)
    _assert_equal(_derive(kind, RESPELLINGS[kind][i]), _shipped(kind), sc)


def test_a_constant_times_a_sum_equals_the_sum_of_the_constant_multiples():
    _, _, _, sc = _fixture("add")
    _assert_equal(_derive("add", lambda a, b, *_: co("mul", C(2), co("add", a, b))),
                  _derive("add", lambda a, b, *_: co("add", co("mul", C(2), a), co("mul", b, C(2)))), sc)


# the same function spelled through different readers (a constant peeled outside or read inside a form)
IDENTITIES = {
    "-(ab) = (-a)b = a(-b)": ("mul", lambda a, b, *_: co("neg", co("mul", a, b)),
                              lambda a, b, *_: co("mul", co("neg", a), b), lambda a, b, *_: co("mul", a, co("neg", b))),
    "2(ab) = (2a)b = a(b 2)": ("mul", lambda a, b, *_: co("mul", C(2), co("mul", a, b)),
                               lambda a, b, *_: co("mul", co("mul", C(2), a), b),
                               lambda a, b, *_: co("mul", a, co("mul", b, C(2)))),
    "relu(2x) = 2 relu(x)": ("act", lambda x, *_: co("relu", co("mul", C(2), x)),
                             lambda x, *_: co("mul", co("relu", x), C(2))),
    "relu(x) 0 = 0 x": ("act", lambda x, *_: co("mul", co("relu", x), C(0)), lambda x, *_: co("mul", C(0), x)),
    "2(m x) = m(2x)": ("dropout", lambda x, y, w, f, m, k: co("mul", C(2), co("mul", m, x)),
                       lambda x, y, w, f, m, k: co("mul", m, co("mul", C(2), x))),
    "-(m x) = m(-x)": ("dropout", lambda x, y, w, f, m, k: co("neg", co("mul", m, x)),
                       lambda x, y, w, f, m, k: co("mul", m, co("neg", x))),
    "2(x + .5) = 2x + 1": ("offset", lambda x, y, w, f, m, k: co("mul", C(2), co("add", x, k)),
                           lambda x, y, w, f, m, k: co("add", co("mul", C(2), x), C(1.0))),
    "-(x + .5) = -x - .5": ("offset", lambda x, y, w, f, m, k: co("neg", co("add", x, k)),
                            lambda x, y, w, f, m, k: co("sub", co("neg", x), k)),
    "-(x + w) = (x + w)(-1)": ("bias", lambda x, y, w, *_: co("neg", co("add", x, w)),
                               lambda x, y, w, *_: co("mul", co("add", x, w), C(-1))),
    "(x + w)(-1) = -x + w": ("bias", lambda x, y, w, *_: co("mul", co("add", x, w), C(-1)),
                             lambda x, y, w, *_: co("add", co("neg", x), w)),
    "-(a + b) = -a - b": ("add", lambda a, b, *_: co("neg", co("add", a, b)),
                          lambda a, b, *_: co("sub", co("neg", a), b)),
}


@pytest.mark.parametrize("name", IDENTITIES)
def test_spellings_through_different_readers_give_one_rule(name):
    kind, *spellings = IDENTITIES[name]
    _, _, _, sc = _fixture(kind)
    rules = [_derive(kind, spelling) for spelling in spellings]
    for rule in rules[1:]:
        _assert_equal(rule, rules[0], sc)


def _step(kind, out):
    op, defn, xs, sc = _fixture(kind)
    return step_rule(replace(defn, out=out(*_leaves(defn))), op, xs, sc)


@pytest.mark.parametrize("out", [lambda x, y, w, *_: co("relu", co("mul", w, x)),
                                 lambda x, y, w, *_: co("mul", w, co("relu", x)),
                                 lambda x, y, w, *_: co("mul", co("relu", x), w)],
                         ids=["relu(w x)", "w relu(x)", "relu(x) w"])
def test_a_parameter_whose_gradient_is_not_derived_refuses_where_its_init_is_known(out):
    """The gain's init is known, so it reads as a constant, but only a sum of forms derives its gradient."""
    assert _step("gain", out) is None


@pytest.mark.parametrize("out", [lambda x, y, w, *_: co("mul", x, co("neg", w)),
                                 lambda x, y, w, *_: co("div", x, w),
                                 lambda x, y, w, *_: co("mul", x, co("mul", w, C(1))),
                                 lambda x, y, w, *_: co("mul", co("mul", x, w), C(2))],
                         ids=["x (-w)", "x / w", "x (w 1)", "2 (x w)"])
def test_a_drawn_parameter_read_other_than_as_a_summand_is_refused_as_a_gain(out):
    """A parameter of unknown init that multiplies or divides is a scale mixture, however it is spelled."""
    with pytest.raises(FirstStepRefused, match="random draw at init, read as a known value"):
        _step("bias", out)


def test_the_identity_activation_derives_through_its_constant_partial():
    """identity's partial is the constant 1, which the adjoint's constants absorb: its gradient is the form's constant."""
    rule = _step("act", lambda x, *_: co("identity", co("mul", C(2), x)))
    assert rule.backward(Stat(0.8))[0].rms == pytest.approx(1.6)


def test_one_tensor_under_both_inputs_of_a_product_refuses():
    """a * a (one tensor, two inputs) is not a product of independent factors."""
    g = Graph()
    a = g.input("a", g.dim("d"), encoding="dense")
    op = g.mul(a, a, "aa").producer
    _, _, _, sc = _fixture("mul")
    assert step_rule(of(op).defn(op), op, [Stat(1.0), Stat(1.0)], sc) is None
