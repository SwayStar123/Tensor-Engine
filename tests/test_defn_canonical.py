"""A respelling must give the same coefficient problem, not merely a readable graph."""
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, parameterize
from tensor_engine.assumptions import CLOSED_ARITHMETIC
from tensor_engine.defn import term as t
from tensor_engine.defn.canonical import canonical
from tensor_engine.defn.reads import valued
from tensor_engine.defn.run import interpret
from tensor_engine.defn.term import co
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.torch_ops import Context
from tests.cached import cache


def c(q):
    return t.Const((), q)


def _rms(x, variant):
    square = co("mul", x, x) if variant == "rms_xx" else co("sq", x)
    ms = t.red("mean", x.labels[-1:], square)
    eps = c(1e-6)
    v = co("add", eps, ms) if variant == "rms_eps_first" else co("add", ms, eps)
    if variant == "rms_div":
        return co("div", x, co("sqrt", v))
    inv = co("rsqrt", v)
    return co("mul", inv, x) if variant == "rms_inverse_first" else co("mul", x, inv)


def _pair(g, xs, case):
    x, *rest = [t.Input((t.B, t.P, *t.features(a.dims)), i) for i, a in enumerate(xs)]
    if case.startswith("rms"):
        return _rms(x, case), lambda: g.norm(xs[0], "probe", gain=False, eps=1e-6)
    if case.startswith("linear"):
        j = x.labels[-1]
        i = t.feature(j.dim, "/out")
        args = (x, t.Param((j, i))) if case == "linear_transpose" else (t.Param((i, j)), x)
        return t.ein((*x.labels[:-1], i), *args), lambda: g.linear(xs[0], xs[0].dims, "probe")
    if rest:
        y, = rest
        if case == "quarter_skip":
            out = co("add", co("div", x, c(4)), y)
            return out, lambda: g.add(xs[1], g.scale(xs[0], Mono(), "probe_0", base_factor=.25), "probe")
        return co("add", *((x, y) if case == "residual_ab" else (y, x))), lambda: g.add(*xs, "probe")
    if case == "half_gain":
        # Match the reference gain's initialization; a draw now allocates its own broadcast storage.
        return (co("mul", c(.5), co("mul", x, t.Param(x.labels[-1:], start=t.Start.ONES))),
                lambda: g.scale(g.gain(xs[0], "probe_0", xs[0].dims), Mono(), "probe", base_factor=.5))
    variants = {"half_mul": co("mul", x, c(.5)), "half_left": co("mul", c(.5), x),
                "half_div": co("div", x, c(2)), "nested": co("mul", co("mul", c(.25), x), c(2))}
    return variants[case], lambda: g.scale(xs[0], Mono(), "probe", base_factor=.5)


def _execution(case, source, xs, ops, y):
    rng = torch.Generator().manual_seed(7)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64, requires_grad=True)

    values = {a.name: sample(2, 3, 8) for a in xs}
    params = [x for x in t.walk(source) if isinstance(x, t.Param)]
    w = sample(*(l.dim.base_size for l in params[0].labels)) if params else None
    ctx = Context(lambda d: d.base_size, lambda d: d.base_size, lambda op: op.attrs.get("base_factor", 1.),
                  lambda op: 1., lambda op: 1., lambda op: 1, {}, dtype=torch.float64)
    args = list(values.values())
    expected = interpret(t.Defn(source), None, args, w, ctx)
    for op in ops:
        weight = w.mT if case == "linear_transpose" else w
        values[op.output.name] = of(op).run(op, [values[x.name] for x in op.inputs], weight if op.param else None, ctx)
    actual = values[y.name]
    torch.testing.assert_close(actual, expected)
    if w is not None:
        args.append(w)
    seed = sample(*actual.shape)
    for u, v in zip(torch.autograd.grad(actual, args, seed), torch.autograd.grad(expected, args, seed), strict=True):
        torch.testing.assert_close(u, v)


def _coefficients(case, define):
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    h = g.linear(g.input("x", g.dim("features", base_size=4), encoding="dense"), d, "lift")
    xs = [g.linear(h, d, k) for k in ("a", "b")] if case in ("residual_ab", "residual_ba", "quarter_skip") else [h]
    source, reference = _pair(g, xs, case)
    start = len(g.ops)
    y = g.define(t.Defn(source), xs, "probe") if define else reference()
    if define:
        _execution(case, source, xs, g.ops[start:], y)
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    result = derive_for(g, ADAM)
    assert not result.unsettled and not result.issues and not result.unsound
    rules = parameterize(result, ADAM)
    assert set(rules) == set(g.params) and all(not r.refused for r in rules.values())
    return {k: (r.init_std, r.multiplier, r.lr) for k, r in rules.items()}, result.numeric_scales


@cache
def _reference(case):
    return _coefficients(case, False)


# Solve the identical shipped graph only once per family of respellings.
@pytest.mark.parametrize("case, reference", [
    pytest.param(case, family[0], id=case)
    for family in (
        ("rms_user", "rms_div", "rms_eps_first", "rms_xx", "rms_inverse_first"),
        ("half_mul", "half_div", "half_left", "nested"),
        ("residual_ab", "residual_ba"), ("linear_transpose", "linear_weight_first"),
        ("quarter_skip",), ("half_gain",),
    )
    for case in family
])
def test_coefficients(case, reference):
    assert _coefficients(case, True) == _reference(reference)


X, Y = (t.Input((t.B, t.P), i) for i in range(2))
ROOT = co("sqrt", Y)


@pytest.mark.parametrize("expr", [
    co("neg", X), co("add", X, co("neg", Y)), co("mul", X, X),
    *(co("pow", X, c(n)) for n in (2, .5, -.5, -1)),
    co("reciprocal", ROOT), co("div", c(1), ROOT), co("div", X, ROOT), co("div", X, c(3)),
    co("mul", c(3), co("mul", X, c(2))), *(co(fn, Y, X) for fn in ("mul", "add", "min", "max")),
    t.ein((t.B,), Y, X), co("mul", co("mul", X, c(2)), t.Param((t.P,))),
    co("mul", X, co("mul", c(2), t.Param((t.P,)))),
    t.red("sum", (t.P,), co("mul", X, t.Param((t.P,)))),
])
def test_normal_form_execution(expr):
    rng = torch.Generator().manual_seed(7)
    xs = [torch.rand(3, 5, generator=rng, dtype=torch.float64) + .1 for _ in range(2)]
    w = torch.randn(5, generator=rng, dtype=torch.float64)

    def run(out):
        return interpret(t.Defn(out), None, xs, w, SimpleNamespace(dtype=w.dtype))

    torch.testing.assert_close(run(canonical(expr)), run(expr))


def test_shared_diamond_and_zero_slope():
    x = co("sqrt0", X)
    for _ in range(20):
        x = co("add", x, x)
    out = canonical(x)
    for _ in range(20):
        assert out.args[0] is out.args[1]
        out = out.args[0]
    assert out.fn == "sqrt0"


@pytest.mark.parametrize("fn", ["div", "sq", "sqrt0"])
def test_core_against_torch(fn):
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    op = g.scale(x, Mono(), "scale").producer
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    left, right = {"div": (co("div", a, c(2)), co("mul", c(.5), a)),
                   "sq": (co("mul", a, a), co("sq", a)),
                   "sqrt0": (co("sqrt0", a), co("sqrt", a))}[fn]
    data = torch.arange(8, dtype=torch.float64, requires_grad=True).view(1, 2, 4)

    def run(out):
        y = interpret(t.Defn(out), op, [data], None, SimpleNamespace(dtype=data.dtype))
        return y, torch.autograd.grad(y.sum(), data)[0]

    def wire(out):
        return valued(op, t.Defn(out), "", axes=a.labels)[0]

    assert core.available()
    assert core.equivalent(wire(left), wire(right)) == all(torch.equal(u, v) for u, v in zip(run(left), run(right)))


def test_no_core_requires_exact_spelling(monkeypatch):
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    monkeypatch.setattr(core, "available", lambda: False)
    with pytest.raises(DerivationError, match="same computation"):
        g.define(t.Defn(_rms(a, "rms_div")), [x], "refused")
    assert not g.ops
    assert g.define(t.Defn(_rms(a, "rms_user")), [x], "exact").dims == x.dims


def test_a_wrong_proposal_cannot_replace_the_source(monkeypatch):
    from tensor_engine.defn import rules

    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    monkeypatch.setattr(rules, "canonical", lambda out, **kw: co("mul", a, c(.25)))
    with pytest.raises(DerivationError, match="same computation"):
        g.define(t.Defn(co("div", a, c(2))), [x], "wrong")
    assert not g.ops


def test_closed_scales_match_literals(monkeypatch):
    from tensor_engine.defn.closed import fold_closed
    from tests.generality_probes import Probe, half_softmax, temperature
    from tests.test_generality import run

    def scaled(x):
        return t.softmax(co("div", x, co("exp", co("log", c(2.)))), x.labels[-1])

    assert core.available()
    assert run(Probe(scaled, temperature, shipped=half_softmax)) is None
    unit = co("log", co("log", co("exp", co("exp", c(1.)))))
    three = co("log", co("exp", c(3.)))
    assert run(Probe(lambda x: co("mul", co("mul", x, unit), three), lambda x: 3*x,
                     shipped=lambda g, x: g.scale(x, Mono(), "probe", base_factor=3.))) is None
    monkeypatch.setattr(core, "_LIB", None)
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    for source in (scaled(a), co("mul", co("mul", a, unit), three)):
        assert fold_closed(source) is source
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            g.define(t.Defn(source), [x], "refused")
        assert not g.ops


def test_unproved_constant_is_not_a_scale():
    from tensor_engine.defn.closed import fold_closed

    assert core.available()
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    factors = (
        co("log", c(1.)), co("sin", c(torch.pi)), co("exp", co("log", c(-2.))),
        co("exp", co("log", t.red("mean", a.labels, a))),  # scalar, not closed
    )
    for factor in factors:
        source = co("div", a, factor)
        assert fold_closed(source) is source
        with pytest.raises(DerivationError, match="scalar chart|precision|denominator"):
            g.define(t.Defn(source), [x], "refused")
        assert not g.ops
    assert CLOSED_ARITHMETIC not in g.stated


def test_closed_value_is_platform_independent():
    from tensor_engine.defn.canonical import number
    from tensor_engine.defn.closed import fold_closed

    assert core.available()
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    # exp(20) overflows float16 and exp(log(4)) rounds in bfloat16: the proved value, not the kernel, is folded.
    for factor, value in ((co("log", co("exp", c(20.))), 20.), (co("exp", co("log", c(4.))), 4.)):
        folded = fold_closed(co("div", a, factor))
        assert type(folded.args[1]) is t.Const and number(folded.args[1]) == value
    g.define(t.Defn(co("div", a, c(3.))), [x], "plain")
    assert CLOSED_ARITHMETIC not in g.stated
    y = g.define(t.Defn(co("div", a, co("log", co("exp", c(20.))))), [x], "folded")
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    assert CLOSED_ARITHMETIC in derive_for(g, ADAM).stated


def test_closed_substitution_checks_original_constructors_and_axes():
    class UnknownStop(t.Stop):
        pass

    assert core.available()
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    z = co("div", a, co("exp", co("log", c(2.))))
    shift = UnknownStop(t.red("max", a.labels[-1:], z))
    e = co("exp", co("sub", z, shift))
    with pytest.raises(DerivationError, match="execution law for this constructor"):
        g.define(t.Defn(co("div", e, t.red("sum", a.labels[-1:], e))), [x], "refused")
    assert not g.ops
    invalid = t.Red(a.labels, "mean", (t.P,), z, groups=2)
    with pytest.raises(DerivationError, match="labelled axes"):
        g.define(t.Defn(invalid), [x], "unplaced")
    assert not g.ops
