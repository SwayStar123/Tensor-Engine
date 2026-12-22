"""The first-step rules `defn.linear_step` reads from an op's term are structural: respellings of a shipped term (operand
order, constants, nested sums and negations, index maps and sums spelled in several steps) give the shipped
coefficients, variants made of the same constructors agree across readers, and a term whose parameter gradient or
independence is not derived refuses."""
import functools
import math
from unittest import mock
from dataclasses import fields, is_dataclass, replace
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for, measurable, parameterize
from tensor_engine.along import INDEPENDENT, Along
from tensor_engine.defn import entry_map, term
from tensor_engine.defn.linear_step import step_rule
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.frontend import ParameterMap
from tensor_engine.primitives.base import FirstStepRefused
from tensor_engine.provenance import copy_sums, scoped
from tensor_engine.step_constants import GAUSSIAN_ROWS, Stat, StepContext, affine_gaussian_moments
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.use_kernels import Uses
from tensor_engine.validate import _ratios_of

co, walk = term.co, term.walk
MAPS = {"gain + 1": (lambda v: 1 + v, 1.0), "gain * 2": (lambda v: 2 * v, 2.0)}   # value-changing maps, their derivative
PLAIN = "unmapped gain"
KINDS = ("add", "residual", "mul", "act", "bias", "gain", "offset", "dropout", *MAPS)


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


@functools.cache
def _mapped_world():
    """One gain per parameter map and an unmapped one, the map set before the derivation (the frontend's
    ``parameter_map``)."""
    g = Graph()
    w = g.dim("width", width=1)
    a = g.input("a", w, encoding="dense")
    ops = {name: g.gain(a, name, (w,)) for name in (*MAPS, PLAIN)}
    for name, (apply, derivative) in MAPS.items():
        ops[name].producer.attrs["parameter_map"] = ParameterMap(1.0, derivative, apply, value_changing=True)
    g.loss(g.linear(functools.reduce(g.add, ops.values()), g.dim("classes"), "W"), CROSS_ENTROPY)
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, d, parameterize(d, ADAM), Shape({"width": 8, "classes": 4}, _ratios_of({"width": 1}), {}))
    ctx = replace(model.ctx, seq_len=3, notes={})
    return {k: t.producer for k, t in ops.items()}, StepContext(ctx, 2, 3, tracked=frozenset(), facts=measurable.analyse(g))


def _fixture(kind):
    ops, sc = _mapped_world() if kind in (*MAPS, PLAIN) else _world()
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
RESPELLINGS.update({name: RESPELLINGS["gain"] for name in MAPS})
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


class _NumericMeta(type):
    """Equality is not type identity: a subclass can compare equal to its numeric base."""
    __hash__ = type.__hash__

    def __eq__(cls, other):
        return cls is other or other is cls.__base__


@pytest.mark.parametrize("without_core", [False, True])
def test_unit_evidence_does_not_come_from_a_rounded_product(monkeypatch, without_core):
    from tensor_engine import core
    from tensor_engine.step_constants import Population, StepRule, scale_rule

    op, body, xs, sc = _fixture("gain")
    if without_core:
        monkeypatch.setattr(core, "_LIB", None)
        sc = replace(sc, facts=None)
    x, _, w, *_ = _leaves(body)

    def law(c):
        return step_rule(replace(body, out=co("add", x, co("mul", c, w))), op, xs, sc)

    class Computed(int, metaclass=_NumericMeta):
        def __call__(self, ctx):
            return 2

    class Resolved(term.Const):
        def resolve(self, ctx):
            return 2

    assert law(Resolved((), 1)) is None
    assert law(C(Computed(1))) is None
    assert law(co("mul", C(.1), C(10))) is None
    unit = law(C(1))
    assert unit.gradient is not None
    _assert_equal(unit, step_rule(replace(body, out=co("add", x, w)), op, xs, sc), sc)
    # A numerical scale alone carries neither an identity proof nor the unscaled population information.
    rule = StepRule(lambda g: (g,), covariance=(1., 2.))
    scaled = scale_rule(rule, .1 * 10, xs)
    g = Stat(1., population=Population(x, 1., 1., 1.))
    assert scaled.covariance is None and scaled.backward(g)[0].population is None


@pytest.mark.parametrize("without_core", [False, True])
def test_drawn_bias_requires_its_positive_addend_and_fresh_independence(monkeypatch, without_core):
    from tensor_engine import core

    op, body, xs, sc = _fixture("bias")
    if without_core:
        monkeypatch.setattr(core, "_LIB", None)
    with scoped({}):
        sc = replace(sc, facts=measurable.analyse(sc.facts.graph))
        x, _, w, *_ = _leaves(body)
        nested = replace(body, out=co("sub", x, co("neg", w)))
        assert step_rule(nested, op, xs, replace(sc, facts=None)) is None
        rule = step_rule(nested, op, xs, sc)
        if measurable.independent_of_weight(sc.facts, op):
            _assert_equal(rule, step_rule(body, op, xs, sc), sc)
        else:
            assert rule is None


@pytest.mark.parametrize("without_core", [False, True])
def test_mask_needs_declared_determinism(monkeypatch, without_core):
    from tensor_engine import core
    op, body, xs, sc = _fixture("dropout")
    x, _, _, _, draw, _ = _leaves(body)

    if without_core:
        monkeypatch.setattr(core, "_LIB", None)
        sc = replace(sc, facts=None)

    class FalsePositive(float, metaclass=_NumericMeta):
        def __bool__(self):
            return False

    def masked(rate, training=True, per="example", factor=None):
        law = replace(draw.law, per=per, rate=rate, factor=factor)
        out = co("mul", x, term.Draw(law.axes(x.labels), law))
        return step_rule(replace(body, out=out), op, xs, replace(sc, ctx=replace(sc.ctx, training=training)))

    assert masked(FalsePositive(.25), factor=op) is None
    for rule in (masked(0), masked(.25, training=False)):
        assert rule.inherit and rule.backward(Stat(.8))[0].rms == pytest.approx(.8)
        assert not rule.structured and rule.abs_mean == xs[0].abs
    for rate in (2 ** -60, Fraction(1, 2 ** 60), 1 - Fraction(1, 2 ** 1074), 1 - Fraction(1, 2 ** 1100)):
        with pytest.raises(FirstStepRefused, match="representable keep"):
            masked(rate, per="coordinate")
    g = Graph()
    source = g.input("x", g.dim("d"), encoding="dense")
    tiny = g.dropout(source, Fraction(1, 2 ** 1100), "tiny").producer
    with pytest.raises(FirstStepRefused, match="representable keep"):
        step_rule(of(tiny).defn(tiny), tiny, xs, sc)
    from tensor_engine import DerivationError
    from tensor_engine.defn.mask import Inverted
    port = term.Input((term.B, term.P, *term.features(source.dims)), 0)
    user = term.Defn(co("mul", port, term.Draw(port.labels, Inverted(.5))))
    assert g.define(user, [source], "bound").producer.attrs["p"] == .5
    opaque = Inverted(rate=FalsePositive(.5))
    with pytest.raises(DerivationError, match="literal inverted Bernoulli rate"):
        g.define(term.Defn(co("mul", port, term.Draw(port.labels, opaque))), [source], "opaque")
    with pytest.raises(DerivationError, match="fixed Bernoulli probability"):
        g.define(term.Defn(of(tiny).defn(tiny).out), [source], "rebound")
    for rate in (1 - Fraction(1, 2 ** 1100), Fraction(10 ** 16, 10 ** 16 + 1)):
        unusable = term.Draw(port.labels, Inverted(rate))
        with pytest.raises(DerivationError, match="representable Bernoulli probability"):
            g.define(term.Defn(co("mul", port, unusable)), [source], "unusable")
    rounded = g.dropout(source, .05, "rounded").producer
    with pytest.raises(DerivationError, match="same computation"):
        g.define(term.Defn(of(rounded).defn(rounded).out), [source], "rounded_again")
    assert masked(.25, per="coordinate").kurt == pytest.approx(xs[0].kurt / .75)
    for rate in (2 ** -60, .25):  # even when 1 - rate rounds to 1
        with pytest.raises(FirstStepRefused, match="one mask per example"):
            masked(rate)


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


# ----- index maps and sums (`Move`, `Red`): reshape, selection, copies, feature_reduce ---------------------------------

IDENTITY = term.Radix((), ())


@functools.cache
def _moves():
    g = Graph()
    w, a, b, ab, kept, n = (g.dim(name, width=int(name == "width")) for name in ("width", "a", "b", "ab", "kept", "n"))
    one = g.dim("one", base_size=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (w, a, b), "W")
    ops = {"merge": g.reshape(h, (w, ab), "merged"),
           "select": g.slice(h, (w, a, kept), "kept", select={2: (Fraction(0), Fraction(2, 3))}),
           "pick": g.slice(h, h.dims, "picked", position_index=(1, [0, 2, 2])),
           "copies": g.expand(g.linear(g.input("t", g.dim("vocab")), w, "embed"), (n, w), "copies", new=(0,)),
           "fixed": g.expand(g.linear(g.input("u", g.dim("tok")), a, "embed_a"), (a, w), "fixed", new=(1,)),
           "stacked": g.expand(g.linear(g.input("v", g.dim("tok2")), a, "embed_s"), (n, a), "stacked", new=(0,)),
           "sum": g.feature_reduce(h, (a,), (w, one, b), "sum", "sum", (3,), True),
           "mean": g.feature_reduce(h, (b,), (w, a, one), "mean", "mean", (4,), True),
           "wide": g.feature_reduce(h, (w,), (one, a, b), "wide", "sum", (2,), True),
           "both": g.feature_reduce(h, (a, b), (w, one, g.dim("two", base_size=1)), "both", "sum", (3, 4), True)}
    drawn = g.linear(g.input("id", g.dims["vocab"]), (w, a, b), "drawn")
    ops["lookup_sum"] = g.feature_reduce(drawn, (a,), ops["sum"].dims, "lookup_sum", "sum", (3,), True)
    g.loss(g.linear(g.add(g.add(ops["merge"], ops["merge"]), ops["merge"]), g.dim("classes"), "O"), CROSS_ENTROPY)
    for name, t in ops.items():
        g.loss(g.linear(t, g.dim(f"c_{name}"), f"O_{name}"), CROSS_ENTROPY)
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    sizes = {"in": 8, "width": 16, "a": 2, "b": 3, "ab": 6, "kept": 2, "n": 2, "one": 1, "vocab": 4, "tok": 4, "tok2": 4, "classes": 4, "two": 1,
             **{f"c_{name}": 4 for name in ops}}
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(sizes, _ratios_of({"width": 1}), {}))
    ctx = replace(model.ctx, seq_len=3, notes={})
    with scoped({}):
        examined = frozenset(c.site for c in copy_sums(g))
    return {k: t.producer for k, t in ops.items()}, StepContext(ctx, 2, 3, tracked=frozenset(), examined=examined,
                                                                 facts=measurable.analyse(g))


def _moved(kind, out=None):
    ops, sc = _moves()
    op = ops[kind]
    defn = of(op).defn(op)
    x = Stat(1.2, rho=0.2, positions=3, along=INDEPENDENT, row=GAUSSIAN_ROWS)
    return op, defn if out is None else replace(defn, out=out(defn.out)), [x], sc


def _core(t):
    """The outermost `Move` or `Red` of a term (constants stay outside it)."""
    return [n for n in walk(t) if isinstance(n, (term.Move, term.Red))][-1]


def _swap(t, old, new):
    if t is old:
        return new
    if isinstance(t, term.Co):
        return replace(t, args=tuple(_swap(a, old, new) for a in t.args))
    if isinstance(t, term.Move):
        return replace(t, args=tuple(_swap(a, old, new) for a in t.args))
    if isinstance(t, term.Red):
        return replace(t, arg=_swap(t.arg, old, new))
    return t


def _under(spelling):
    """A respelling of the core of a term, constants around it kept."""
    return lambda t: _swap(t, (core := _core(t)), spelling(core))


def _shipped_move(kind):
    op, defn, xs, sc = _moved(kind)
    return step_rule(defn, op, xs, sc)


def _apart(kind, out):
    op, defn, xs, sc = _moved(kind, out)
    return step_rule(defn, op, xs, sc)


def _scaled_leaf(c):
    """The core's input leaf as c times it."""
    def spell(core):
        leaf = next(n for n in walk(core) if isinstance(n, term.Input))
        return _swap(core, leaf, co("mul", C(c), leaf))
    return spell


def _relabelled(core):
    return term.move(core.labels, IDENTITY, core)


def _permuted_and_back(core):
    return term.move(core.labels, IDENTITY, term.move(tuple(reversed(core.labels)), IDENTITY, core))


MOVE_RESPELLINGS = {
    "wrapped in an identity move": _under(_relabelled),
    "permuted and permuted back": _under(_permuted_and_back),
    "2 inside, 1/2 outside": lambda t: co("mul", C(0.5), _under(_scaled_leaf(2.0))(t)),
    "scaled and unscaled outside": lambda t: co("div", co("mul", t, C(2)), C(2)),
}
MOVE_KINDS = ("merge", "select", "pick", "copies", "sum", "mean", "both")


@pytest.mark.parametrize("kind", MOVE_KINDS)
@pytest.mark.parametrize("spelling", MOVE_RESPELLINGS)
def test_an_index_map_or_sum_respelled_gives_the_shipped_coefficients(kind, spelling):
    """A map spelled through identity moves, a permutation and its inverse, a constant moved across it or paired constants
    around it is the shipped map: the entry table, and so every coefficient, is the same."""
    _, _, _, sc = _moved(kind)
    _assert_equal(_apart(kind, MOVE_RESPELLINGS[spelling]), _shipped_move(kind), sc)


def _crop_as_gather(core):
    """The crop of 2 of 3 entries as the fixed indices (0, 1)."""
    return term.move(core.labels, term.Gat(core.ix.axis, core.ix.window, (0, 1)), core.args[0])


def _merge_in_two_steps(core):
    """a, b -> ab as a rename of a and then the merge."""
    first, second = core.ix.axes
    renamed = replace(first, name=first.name + ":renamed")
    (inner,) = core.args
    step = term.move(tuple(renamed if lab == first else lab for lab in inner.labels), term.Radix((first,), (renamed,)),
                     inner)
    return term.move(core.labels, replace(core.ix, axes=(renamed, second)), step)


def _copies_as_repeated_gather(core):
    """n copies as a broadcast of one and the indices (0, 0)."""
    axis, (inner,) = core.ix.axis, core.args
    one = term.Label("one", term.FEATURE, extent=1)
    step = term.move(tuple(one if lab == axis else lab for lab in core.labels), term.Bc(one, 1), inner)
    return term.move(core.labels, term.Gat(one, axis, (0, 0)), step)


CONSTRUCTOR_SPELLINGS = {"select": _crop_as_gather, "merge": _merge_in_two_steps, "copies": _copies_as_repeated_gather}


@pytest.mark.parametrize("kind", CONSTRUCTOR_SPELLINGS)
def test_a_map_spelled_with_other_index_constructors_gives_the_shipped_coefficients(kind):
    """A crop as an `Aff` or as `Gat` indices, a merge in one `Radix` or two, copies as a `Bc` or as `Gat` indices
    repeated: one entry table, so one rule."""
    _, _, _, sc = _moved(kind)
    _assert_equal(_apart(kind, _under(CONSTRUCTOR_SPELLINGS[kind])), _shipped_move(kind), sc)


def _copies(spelling=lambda t: t, **context):
    op, defn, xs, sc = _moved("copies", spelling)
    return step_rule(defn, op, xs, replace(sc, **context))


@pytest.mark.parametrize("spelling", [lambda t: t, *MOVE_RESPELLINGS.values(), _under(_copies_as_repeated_gather)])
def test_copies_of_a_site_provenance_reads_coherent_sum_their_gradients_however_spelled(spelling):
    """K identical copies' gradients add to K times one's (K^2 in mean square), against sqrt(K) for independent ones;
    the coherence is the op's, so every spelling of its copies reads it."""
    (independent,) = _copies(spelling).backward(Stat(1.0, along=Along(0.0)))
    (coherent,) = _copies(spelling, coherent=frozenset({"copies"})).backward(Stat(1.0, along=None))
    assert independent.rms == pytest.approx(math.sqrt(2), rel=1e-12)
    assert coherent.rms == pytest.approx(2.0, rel=1e-12)


def test_copies_at_a_site_provenance_did_not_examine_refuse_where_a_trained_gradient_reads_them():
    """Whether copies' gradients coincide is provenance's to say; a copy it never examined is not read as independent
    where a trained parameter's gradient reads the result, and passes where none does."""
    op = _moved("copies")[0]
    g = Stat(1.0, along=Along(0.0))
    with pytest.raises(FirstStepRefused, match="did not examine"):
        _copies(examined=frozenset(), tracked=frozenset({op.inputs[0].name})).backward(g)
    (unread,) = _copies(examined=frozenset(), tracked=frozenset()).backward(g)
    assert unread.rms == pytest.approx(math.sqrt(2), rel=1e-12)


def test_a_map_that_names_no_position_numbers_one_position_whatever_their_count():
    """Feature copies read at the entry count of one position, so they derive where numbering every position of a long
    sequence would exceed the limit; a position pick names the position axis and still numbers them all."""
    ops, sc = _moves()
    read = lambda kind: entry_map.read(_core(of(ops[kind]).defn(ops[kind]).out), ops[kind], sc.ctx, 3)   # noqa: E731
    with mock.patch.object(entry_map, "ENTRIES", 16):
        assert read("copies").inputs == (16,)
        with pytest.raises(entry_map.Unread, match="more than"):
            read("pick")


def _sums(t):
    return [n for n in walk(t) if isinstance(n, term.Red)]


def test_a_mean_is_the_sum_times_one_over_the_count():
    """A `Red` mean over a of 2 entries is the sum's rule scaled by 1/2, whichever reader takes the constant."""
    op, defn, xs, sc = _moved("sum")
    (red,) = _sums(defn.out)
    mean = co("mul", _swap(defn.out, red, replace(red, how="mean")), C(2))
    _assert_equal(step_rule(replace(defn, out=mean), op, xs, sc), step_rule(defn, op, xs, sc), sc)


def test_a_sum_over_two_labels_is_two_nested_sums():
    op, defn, xs, sc = _moved("both")
    (red,) = _sums(defn.out)
    inner, outer = red.over
    nested = term.red("sum", (outer,), term.red("sum", (inner,), red.arg))
    _assert_equal(step_rule(replace(defn, out=_swap(defn.out, red, nested)), op, xs, sc), step_rule(defn, op, xs, sc), sc)


def test_a_fixed_axis_sum_needs_a_gaussian_law_not_just_matching_moments(monkeypatch):
    from tensor_engine import core
    from tensor_engine.step_constants import SCALED_ROWS, _input_stat, _rule

    ops, sc = _moves()

    def apply(op, source):
        return _rule(op, [source], 1., sc, replace(sc.ctx, seq_len=1, notes={}), None, 0)[1]

    def producer(key):
        op = ops[key].inputs[0].producer
        return apply(op, _input_stat(op.inputs[0], sc))

    class Unknown:
        def __ne__(self, other):
            return False

    scaled, gaussian = producer("sum"), producer("lookup_sum")
    with pytest.raises(FirstStepRefused, match="Gaussian law"):
        apply(ops["lookup_sum"], replace(gaussian, row=Unknown()))
    assert scaled.row == SCALED_ROWS and gaussian.row == GAUSSIAN_ROWS
    reduced = apply(ops["lookup_sum"], gaussian)
    assert reduced.rms == pytest.approx(gaussian.rms * math.sqrt(2) * abs(sc.ctx.factor(ops["lookup_sum"])))
    assert reduced.row is None
    with pytest.raises(FirstStepRefused, match="Gaussian law"):
        apply(ops["lookup_sum"], replace(gaussian, kurt=3.0))
    with pytest.raises(FirstStepRefused, match="requires declared independent, centered"):
        apply(ops["lookup_sum"], replace(gaussian, along=Along(0.0)))
    with pytest.raises(FirstStepRefused, match="Gaussian law"):
        apply(ops["sum"], scaled)
    monkeypatch.setattr(core, "_LIB", None)
    with scoped({}):
        sc = replace(sc, facts=measurable.analyse(sc.facts.graph))
        with pytest.raises(FirstStepRefused, match="Gaussian law"):
            apply(ops["sum"], producer("sum"))
        lookup = producer("lookup_sum")
        if lookup.row == GAUSSIAN_ROWS:
            assert apply(ops["lookup_sum"], lookup).rms == pytest.approx(
                lookup.rms * math.sqrt(2) * abs(sc.ctx.factor(ops["lookup_sum"])))
        else:
            with pytest.raises(FirstStepRefused, match="Gaussian law"):
                apply(ops["lookup_sum"], lookup)
        with pytest.raises(FirstStepRefused, match="Gaussian law"):
            apply(ops["lookup_sum"], replace(lookup, row=Unknown()))


def test_a_sum_over_a_fixed_axis_follows_the_entries_second_moments():
    """Over independent zero-mean entries (a, b) the sum over a has Sum_{i,j} S[(i,b),(j,c)] = a I at (b, c): zero mean
    and a times the mean square, Gaussian as its entries; its gradient, broadcast along a, is the output's covariance
    at every a."""
    op, defn, _, sc = _moved("sum")
    a, b = 2, 3
    totals = np.einsum("ibjc->bc", np.eye(a * b).reshape(a, b, a, b))
    rule = step_rule(defn, op, [Stat(1.1, positions=3, along=INDEPENDENT, row=GAUSSIAN_ROWS)], sc)
    assert rule.rms == pytest.approx(1.1 * math.sqrt(np.mean(np.diag(totals))) * abs(sc.ctx.factor(op)))
    assert (rule.along.mean, rule.along.cov, rule.kurt, rule.abs_mean) == (0.0, None, 3.0, None)
    rng = np.random.default_rng(0)
    h = rng.normal(size=(b, b))
    cov = h @ h.T
    cov = cov / np.mean(np.diag(cov))
    g = rule.backward(Stat(0.8, along=Along(0.0, cov)))[0]
    np.testing.assert_allclose(g.along.second(a * b), np.einsum("bc,ij->ibjc", cov, np.ones((a, a))).reshape(a * b, a * b),
                               rtol=1e-12)


@pytest.mark.parametrize("along", [Along(0.9), Along(0.0, np.eye(6)), None])
def test_a_sum_of_entries_that_are_not_independent_zero_mean_refuses(along):
    """A nonzero mean or a covariance along the fixed axes changes the law of the sum (Jensen: a nonzero-mean Gaussian
    has mean absolute value above sqrt(2/pi) rms), which no `Stat` field here derives: refused, not read as zero-mean."""
    op, defn, xs, sc = _moved("sum")
    with pytest.raises(FirstStepRefused, match="requires declared independent, centered"):
        step_rule(defn, op, [replace(xs[0], along=along)], sc)


def test_a_sum_over_a_growing_axis_refuses_naming_its_broadcast_gradient():
    """A gradient identical along a growing axis is no `Stat` field: the sum over width is refused, never read as
    independent gradients."""
    op, defn, xs, sc = _moved("wide")
    with pytest.raises(FirstStepRefused, match="broadcasts its gradient identically"):
        step_rule(defn, op, xs, sc)


@pytest.mark.parametrize("name", MAPS)
def test_a_mapped_gains_gradient_law_is_the_unmapped_laws_times_the_derivative(name):
    """The adjoint's parameter differential is the map's derivative at init: the law is a real unmapped gain's law with
    its multiplier scaled by it."""
    g = Stat(0.8, abs_mean=0.6, kurt=4.0, rho=0.1, loss_kernel=Uses(np.eye(_fixture(name)[3].seq_len), 0.0))
    law = _shipped(name).gradient(g)
    plain = _shipped(PLAIN).gradient(g)
    derivative = MAPS[name][1]
    assert law.multiplier == pytest.approx(derivative * plain.multiplier, rel=1e-12)
    for u, v in zip(_flat(law), _flat(replace(plain, multiplier=law.multiplier)), strict=True):
        assert u == pytest.approx(v, rel=1e-12, abs=0.0) if isinstance(v, float) else u == v


def test_a_definition_with_a_parameter_derivative_is_not_defined_as_a_plain_gain():
    """`Graph.define` refuses a term whose differential the shipped gain does not carry (it would be dropped)."""
    from tensor_engine.errors import DerivationError
    g = Graph()
    d = g.dim("d", base_size=2)
    i, = term.features((d,))
    x = g.input("x", (d,), encoding="dense")
    w = term.Param((i,), (("out_dims", 0),), differential=term.Const((), 2.0))
    with pytest.raises(DerivationError):
        g.define(term.Defn(co("mul", term.Input((term.B, term.P, i), 0), w)), [x], "mapped")


def test_a_mapped_gains_broadcast_copies_are_counted_as_the_unmapped_gains():
    """The parameter's adjoint without its derivative factor is what the base counts read."""
    from tensor_engine.defn.bases import base_counts
    counts = []
    for mapped in (False, True):
        g = Graph()
        h, d = g.dim("heads", width=1, base_size=2), g.dim("d", width=1, base_size=4)
        op = g.gain(g.input("a", (h, d), encoding="dense"), "gain", (d,)).producer
        if mapped:
            op.attrs["parameter_map"] = ParameterMap(1.0, 2.0, lambda v: 2 * v, value_changing=True)
        counts.append([c.what for c in base_counts(op, g, of(op).defn(op))])
    assert counts[0] and counts[0] == counts[1]
