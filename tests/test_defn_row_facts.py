"""Valued Defn boundary: real row certificates vs the executed values and torch pullbacks."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import DerivationError, Graph, core
from tensor_engine.defn import term as t
from tensor_engine.defn.run import interpret

DT = torch.float64
CTX = SimpleNamespace(dtype=DT)
FIXED = core.Shift("invariant")
UNKNOWN = core.Shift("unknown")


def inputs():
    g = Graph()
    m, d = g.dim("m", base_size=2), g.dim("d", base_size=3)
    x = g.input("x", (m, d), encoding="dense")
    op = g.gain(x, "w", (d,)).producer
    arg = t.Input((t.B, *t.features(x.dims)), 0)
    z = torch.tensor([[[0.2, -1.5, 0.6], [1.1, 0.3, -0.5]],
                      [[0.9, 0.7, -1.2], [0.2, -2.0, 0.8]]], dtype=DT, requires_grad=True)
    return op, arg, z


def ratio(a, axes):
    return t.co("div", a, t.red("sum", axes, a))


@pytest.mark.parametrize("variant", ["plain", "max", "mean", "temperature", "bias", "two", "log", "cap", "sink"])
def test_row_characters_and_simplex_follow_the_executed_term(variant):
    op, x, z = inputs()
    axes = x.labels[1:] if variant == "two" else x.labels[-1:]
    dims = tuple(x.labels.index(lab) for lab in axes)
    w = torch.tensor([-0.8, 0.7, 1.4], dtype=DT)
    a = x
    if variant == "mean":
        a = t.co("sub", x, t.red("mean", axes, x))
    if variant == "temperature":
        a = t.co("div", x, t.Const((), 2))
    if variant == "bias":
        a = t.co("add", x, t.Param(axes))
    if variant == "cap":
        a = t.co("tanh", x)
    numerator = t.co("exp", a)
    out = ratio(numerator, axes)
    if variant == "log":
        out = t.co("sub", a, t.co("log", t.red("sum", axes, numerator)))
    if variant in ("max", "sink"):
        out = t.softmax(x, axes[0], sink=t.Const((), 0.5) if variant == "sink" else None)
        numerator = out.args[0]
    defn = t.Defn(out)
    facts = core.row_facts(op, defn, 0, axes)
    y = interpret(defn, op, [z], w, CTX)
    moved = z - z.amax(dims, keepdim=True).detach()
    other = interpret(defn, op, [moved], w, CTX)
    seed = torch.arange(y.numel(), dtype=DT).reshape_as(y)
    grad, = torch.autograd.grad(y, z, seed)
    if variant in ("cap", "sink"):
        assert facts[out].value == facts[out].held == UNKNOWN
        assert not torch.allclose(y, other)
        assert not torch.allclose(grad.sum(dims), torch.zeros_like(y.sum(dims)))
    else:
        assert facts[out].value == facts[out].held == FIXED
        torch.testing.assert_close(y, other)
        torch.testing.assert_close(grad.sum(dims), torch.zeros_like(y.sum(dims)))
    if variant in ("log", "sink"):
        assert not facts[out].simplex
        if variant == "log":
            assert facts[out.args[1]].value == core.Shift("shifted", 1)
            torch.testing.assert_close(y, z.log_softmax(-1))
        else:
            assert (y.sum(dims) < 1).all()
    else:
        assert facts[out].simplex == axes
        assert ((y > 0) & (y <= 1)).all()
        torch.testing.assert_close(y.sum(dims), torch.ones_like(y.sum(dims)))
    if variant == "max":
        assert facts[numerator].hi == (1, False)
        assert facts[numerator].value == FIXED
        assert facts[numerator].held == core.Shift("scaled", 1)
    if variant == "mean":
        assert facts[numerator].value == FIXED and facts[numerator].hi is None
    if variant == "temperature":
        assert facts[numerator].value == core.Shift("scaled", Fraction(1, 2))
    if variant == "cap":
        assert (facts[a].lo, facts[a].hi) == ((-1, True), (1, True))


def test_only_shifts_constant_over_the_summed_labels_cancel():
    op, x, z = inputs()
    axes = x.labels[-1:]
    scale = t.Const((), 0.5)
    logits = t.co("mul", scale, x)
    a = t.co("mul", t.co("sigmoid", t.Param(axes)), t.co("exp", logits))
    out = ratio(a, x.labels[1:])
    defn = t.Defn(out)
    facts = core.row_facts(op, defn, 0, axes)
    assert facts[a].value == core.Shift("scaled", Fraction(1, 2))
    assert facts[out].value == UNKNOWN and facts[out].simplex == x.labels[1:]
    assert core.row_facts(op, defn, 0, x.labels[1:])[out].value == FIXED
    w = torch.tensor([0.3, -0.5, 0.7], dtype=DT)
    y = interpret(defn, op, [z], w, CTX)
    assert not torch.allclose(y, interpret(defn, op, [z - z.amax(-1, keepdim=True)], w, CTX))
    torch.testing.assert_close(y, interpret(defn, op, [z - z.amax((1, 2), keepdim=True)], w, CTX))


def test_stopping_an_input_can_break_only_the_backward():
    op, x, z = inputs()
    out = t.co("sub", x, t.Stop(x))
    defn = t.Defn(out)
    fact = core.row_facts(op, defn, 0, x.labels[-1:])[out]
    assert fact.value == FIXED and fact.held == core.Shift("shifted", 1)
    y = interpret(defn, op, [z], None, CTX)
    assert (y == 0).all()
    grad, = torch.autograd.grad(y.sum(), z)
    assert (grad == 1).all()


def test_ranges_and_a_non_exponential_simplex():
    op, x, z = inputs()
    axes = x.labels[-1:]
    a = t.co("sigmoid", x)
    b = t.co("add", t.Const((), 1), a)
    weighted = t.co("mul", t.Const((), -2), b)
    total = t.red("sum", axes, weighted)
    dot = t.ein(x.labels[:-1], a, b)
    score = t.co("div", b, t.co("sub", dot, total))
    out = ratio(score, axes)
    defn = t.Defn(out)
    facts = core.row_facts(op, defn)
    assert (facts[a].lo, facts[a].hi) == ((0, True), (1, True))
    assert facts[total].lo[0] == -12 and facts[total].hi[0] == -6
    assert facts[dot].lo[0] == 0 and facts[dot].hi[0] == 6
    assert facts[score].lo[0] == Fraction(1, 18) and facts[score].hi[0] == Fraction(1, 3)
    assert facts[out].simplex == axes
    y = interpret(defn, op, [z], None, CTX)
    torch.testing.assert_close(y.sum(-1), torch.ones_like(z[..., 0]))
    bad = ratio(t.co("div", b, x), axes)
    assert not core.row_facts(op, t.Defn(bad))[bad].simplex


def test_row_facts_refuse_ineligible_max_and_absent_core(monkeypatch):
    op, x, _ = inputs()
    axes = x.labels[-1:]
    mx = t.red("max", axes, x, first=t.Const(x.labels, True))
    assert not core.row_facts(op, t.Defn(t.co("sub", x, mx)), 0, axes)
    defn = t.Defn(t.softmax(x, axes[0]))
    monkeypatch.setattr(core, "_LIB", None)
    assert core.row_facts(op, defn, 0, axes) == {}
    assert core.row_facts(op, defn) == {}


def test_shared_squaring_widens_before_the_endpoint_needs_billions_of_bits():
    op, x, z = inputs()
    a = t.co("mul", t.Const((), 2), t.co("sigmoid", x))
    for _ in range(32):
        a = t.co("mul", a, a)
    axes = x.labels[-1:]
    out = ratio(a, axes)
    defn = t.Defn(out)
    facts = core.row_facts(op, defn, 0, axes)
    assert facts[a].lo == (0, True) and facts[a].hi is None
    assert facts[out].simplex == axes
    y = interpret(defn, op, [torch.zeros_like(z)], None, CTX)
    torch.testing.assert_close(y, torch.ones_like(z) / z.shape[-1])


def test_point_literals_need_the_core(monkeypatch):
    from tensor_engine.defn.bounds import point
    _, x, _ = inputs()
    axis = x.labels[-1]
    two = t.Const((), 2.)
    scaled_mass = t.co("mul", two, t.red("sum", (axis,), t.softmax(x, axis)))
    assert point(scaled_mass).value == point(t.co("exp", t.co("log", two))).value == 2.
    assert point(t.red("sum", (axis,), t.co("exp", x))) is None
    assert point(t.co("exp", t.co("log", x))) is None  # log's domain is not proved
    monkeypatch.setattr(core, "_LIB", None)
    assert point(scaled_mass) is None


def test_literal_logits_are_the_certified_term(monkeypatch):
    from tensor_engine.defn import canonical
    from tensor_engine.defn.bounds import ratio as certified
    _, x, _ = inputs()
    axis = x.labels[-1]
    two = t.Const((), 2.)
    temperatures = (t.co("exp", t.co("log", two)), t.co("mul", two, t.red("sum", (axis,), t.softmax(x, axis))))
    shifted = t.co("sub", x, t.Stop(t.red("max", (axis,), x)))
    spellings = [t.softmax(t.co("div", z, temperature), axis) for temperature in temperatures for z in (x, shifted)]

    def logits():
        rows = (certified(out).logits for out in spellings)
        return {(row.fn, row.args[0] is x, canonical.number(row.args[1])) for row in rows}

    assert logits() == {("mul", True, Fraction(1, 2))}
    # A wrong Python normal form for the logits alone (read's own proposals keep their source check).
    right = canonical.canonical
    monkeypatch.setattr(canonical, "canonical", lambda root, **kw: right(root, **kw) if kw else t.co("mul", root, two))
    assert logits() == {("div", True, 2)}
    # The unlicensed proposal never reaches the derivation: the literal's quotient is refused instead.
    for case in ("temp_extra_exp", "temp_inner_simplex"):
        with pytest.raises(DerivationError, match="nonzero denominator"):
            _probe(case, True)


def _coefficients(g, y, mass=True, selected=False):
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.objectives import CROSS_ENTROPY
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert not d.unsettled and not d.issues and not d.unsound and not d.violations
    if selected:
        assert any("identical runtime leading shapes" in s.statement and "same adjoints" in s.statement
                   for s in d.stated)
    if mass:
        assert any("positive mass" in s.name for s in d.stated)
        assert any("smooth live exponential rows" == s.name for s in d.stated)
    from tensor_engine.primitives.base import default_start, parameter_law
    laws = {op.param.name: (default_start(op), parameter_law(op)) for op in g.ops if op.param is not None}
    rules = parameterize(d, ADAM)
    from tensor_engine.parameterization import COEFFICIENTS, rule_for
    from tensor_engine.sde import Undetermined
    assert d.stepped == g.params.keys() == rules.keys()
    coefficients = {}
    for name in g.params:
        rule = rule_for(rules, name, trainable=True)
        coefficients[name] = {field: getattr(rule, field) for field in COEFFICIENTS}
        for field, value in coefficients[name].items():
            assert not isinstance(value, Undetermined), (name, field, value)
            assert value is not None or field == "init_std" and g.params[name].zero_init, (name, field)
    return coefficients, d.numeric_scales, laws


def _graph():
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    h = g.linear(g.input("x", g.dim("features", base_size=4), encoding="dense"), d, "lift")
    return g, h, t.Input((t.B, t.P, *t.features(h.dims)), 0)


def _probabilities(x):
    return ratio(t.co("exp", x), x.labels[-1:])


def _probe(case, define):
    from tensor_engine import Mono
    g, h, x = _graph()
    axis = x.labels[-1]
    d, = h.dims
    two = t.Const((), 2.)
    shift = t.Stop(t.red("max", (axis,), x))
    z = t.co("sub", x, shift)
    ref = lambda: h
    if case == "softmax_noshift":
        out = _probabilities(x)
    elif case in ("softmax_live_max", "softmax_mean_shift"):
        how = "max" if case == "softmax_live_max" else "mean"
        out = _probabilities(t.co("sub", x, t.red(how, (axis,), x)))
    elif case in ("mean_first", "mean_last"):
        mean = t.Stop(t.red("mean", (axis,), x))
        args = (mean, x) if case == "mean_first" else (x, mean)
        out = _probabilities(t.co("add", *args))
    elif case == "biased_cap":
        out = _probabilities(t.co("add", t.co("tanh", x), t.Param((axis,))))
        ref = lambda: g.bias(g.act(h, "tanh", "probe_0"), "probe_1", zero_init=True)
    elif case == "learned_gate":
        gate = t.co("mul", t.co("sigmoid", x), t.Param((), start=t.Start.ONES))
        out = _probabilities(t.co("sub", gate, t.red("mean", (axis,), gate)))
        ref = lambda: g.gain(g.act(h, "sigmoid", "probe_0"), "probe_1", ())
    elif case == "tempered_silu":
        z = t.co("silu", t.co("div", x, two))
        out = _probabilities(t.co("sub", z, t.red("max", (axis,), z)))
        ref = lambda: g.act(g.scale(h, Mono(), "probe_0", base_factor=.5), "silu", "probe_1")
    elif case == "softmax_bias":
        out = t.softmax(t.co("add", x, t.Param((axis,))), axis)
        ref = lambda: g.bias(h, "probe_0", zero_init=True)
    elif case == "learned_temperature":
        out = t.softmax(t.co("mul", x, t.Param((), start=t.Start.ONES)), axis)
        ref = lambda: g.gain(h, "probe_0", ())
    elif case == "bare_simplex":
        out = t.softmax(t.co("div", x, t.red("sum", (axis,), t.softmax(x, axis))), axis)
    elif case in ("softmax_capped", "sigmoid_logits", "relu_logits", "silu_logits"):
        fn = "tanh" if case == "softmax_capped" else case.split("_")[0]
        out = t.softmax(t.co(fn, x), axis)
        ref = lambda: g.act(h, fn, "probe_0")
    else:
        ref = lambda: g.scale(h, Mono(), "probe_0", base_factor=.5)
        if case == "temp_extra_exp":
            two = t.co("exp", t.co("log", two))
        if case == "temp_inner_simplex":
            two = t.co("mul", two, t.red("sum", (axis,), t.softmax(x, axis)))
        a = x if case == "softmax_temp" else z
        a = t.co("mul", t.Const((), .5), a) if case == "temp_reordered" else t.co("div", a, two)
        out = _probabilities(a) if case == "softmax_temp_hand" else t.softmax(a, axis)
    y = g.define(t.Defn(out), [h], "probe") if define else g.feature_softmax(ref(), d, "probe")
    return _coefficients(g, y, define)


@pytest.mark.parametrize("case", [
    "softmax_noshift", "softmax_mean_shift", "softmax_live_max", "softmax_bias", "softmax_temp",
    "softmax_temp_hand", "temp_reordered", "temp_extra_exp", "temp_inner_simplex", "bare_simplex", "learned_temperature",
    "softmax_capped", "sigmoid_logits", "relu_logits", "silu_logits", "mean_first", "mean_last",
    "biased_cap", "learned_gate", "tempered_silu",
])
def test_ratio_coefficients(case):
    assert _probe(case, True) == _probe(case, False)


@pytest.mark.parametrize("mixed", [False, True])
def test_softmax_two_axes(mixed):
    g, h, _ = _graph()
    if not mixed:
        h = g.linear(h, (g.dim("m", base_size=3), *h.dims), "matrix")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    with pytest.raises(DerivationError, match="joint.*axes"):
        g.define(t.Defn(ratio(t.co("exp", x), x.labels[-2:])), [h], "probe")


@pytest.mark.parametrize("case", ["elementwise", "unshifted_sink", "elementwise_sink", "no_core"])
def test_uncertified_ratio_refused(case, monkeypatch):
    from tensor_engine.defn.bounds import ratio as certified
    g, h, x = _graph()
    if "sink" in case:
        axis = t.Label("key", t.KEY)
        x = t.Input((t.B, t.P, axis), 0)
        sink = t.Param(())
        clean = t.softmax(x, axis, sink=sink)
        assert certified(clean).sink is sink
        offset = t.Stop(x) if case == "elementwise_sink" else clean.args[0].args[0].args[1]
        mass = t.co("exp", t.co("sub", x, offset))
        extra = t.co("exp", sink if case == "unshifted_sink" else t.co("sub", sink, offset))
        out = t.co("div", mass, t.co("add", t.red("sum", (axis,), mass), extra))
    elif case == "no_core":
        monkeypatch.setattr(core, "_LIB", None)
        out = _probabilities(x)
    else:
        out = _probabilities(t.co("sub", x, t.Stop(x)))
    assert certified(out) is None
    with pytest.raises(DerivationError, match="coordinatewise value|translation"):
        g.define(t.Defn(out), [h], "probe")


def _selected(define, normalized, compound, spelling=None):
    g, h, _ = _graph()
    n = g.dim("n", base_size=4)
    logits = g.linear(h, n, "scores")
    values = g.input("values", (n, *h.dims), encoding="dense")
    if compound and define:
        scores = logits
    elif compound == "sigmoid":
        scores = g.act(logits, "sigmoid", "probe_0")
    else:
        scores = g.feature_softmax(logits, n, "probe_0")
    if define:
        member, feature = t.features(values.dims)
        a = t.Input((t.B, t.P, member), 0)
        v = t.Input((*a.labels, feature), 1)
        s = _probabilities(a) if compound else a
        if compound == "sigmoid":
            s = t.co("sigmoid", a)
        sel = t.Sel(s.labels, s, member, 2)
        w = t.co("mul", sel, s)
        if normalized:
            den = t.red("sum", (member,), w)
            w = t.co("div", w, den if normalized == "exact" else t.co("add", t.Const((), 0.), den))
        elif spelling == "measure_literal":
            w = t.co("mul", t.Const((), 2.), t.co("mul", s, sel))
        out = t.ein((t.B, t.P, feature), v, w)
        if spelling == "reassociated":
            out = t.co("mul", t.co("mul", t.Const((), .5), out), t.co("mul", t.Const((), 1.), t.Const((), 4.)))
        elif normalized:
            out = t.co("mul", t.Const((), 2.), out)
        y = g.define(t.Defn(out), [scores, values], "probe")
    else:
        from tensor_engine import Mono
        y = g.route(scores, values, n, Mono(), "probe", top_base_size=2, normalize=bool(normalized),
                    base_scale=2. if normalized or spelling in ("reassociated", "measure_literal") else 1.)
    return _coefficients(g, y, define and compound is True, selected=define)


@pytest.mark.parametrize("normalized,compound,spelling", [
    (False, False, None), (True, False, None), ("exact", False, None), (False, True, None), (False, "sigmoid", None),
    (True, False, "reassociated"), (False, False, "reassociated"), (False, False, "measure_literal"),
])
def test_respelled_selected_sum(normalized, compound, spelling):
    assert _selected(True, normalized, compound, spelling) == _selected(False, normalized, compound, spelling)


def test_agrees_requires_core_for_nonidentical_arithmetic(monkeypatch):
    from tensor_engine.defn.correspondence import agrees
    from tensor_engine.defn.program import Reading
    g, h, x = _graph()
    from tensor_engine import Mono
    op = g.scale(h, Mono(), "scale", base_factor=.5).producer
    actual = t.co("mul", x, t.Const((), .5))
    source = t.co("mul", t.Const((), .5), x)
    cell = Reading(source, (Reading(x),))
    assert agrees(cell, actual, op)
    monkeypatch.setattr(core, "_LIB", None)
    assert not agrees(cell, actual, op)
    assert not agrees(cell, t.co("mul", x, t.Const((), 2.)), op)


@pytest.mark.parametrize("sink", [False, True, "reverse_sum", "reverse_peak", "mean", "zero", "zero_reversed"])
def test_key_row_coefficients(sink):
    def build(define):
        g, x, _ = _graph()
        heads = g.dim("heads", base_size=2)
        q, k, v = (g.linear(x, (heads, *x.dims), n) for n in ("q", "k", "v"))
        scores = g.contract(q, k, x.dims, "scores", scale=None)
        if define:
            axis = t.Label("key", t.KEY)
            head = t.feature(heads)
            z = t.Input((t.B, t.P, axis, head), 0)
            out = t.softmax(z, axis, sink=t.Param((head,)) if sink else None)
            if sink is True:
                for start in (t.Start.ONES, t.Start.INVERSE_DEPTH):
                    bad = t.softmax(z, axis, sink=t.Param((head,), start=start))
                    with pytest.raises(DerivationError, match="start"):
                        g.define(t.Defn(bad), [scores], "bad")
            if sink in ("zero", "zero_reversed"):
                mass, extra = t.co("exp", z), t.co("exp", t.Param((head,)))
                den = (t.red("sum", (axis,), mass), extra)
                out = t.co("div", mass, t.co("add", *(den[::-1] if sink == "zero_reversed" else den)))
            if sink == "reverse_sum":
                mass, den = out.args
                out = t.co("div", mass, t.co("add", *den.args[::-1]))
            if sink in ("reverse_peak", "mean"):
                p = t.Param((head,))
                peak = t.co("max", p, t.red("max", (axis,), z))
                shift = t.Stop(peak) if sink == "reverse_peak" else t.red("mean", (axis,), z)
                mass, extra = (t.co("exp", t.co("sub", a, shift)) for a in (z, p))
                out = t.co("div", mass, t.co("add", t.red("sum", (axis,), mass), extra))
                wrong_sign = t.co("exp", t.co("add", p, shift))
                bad = t.co("div", mass, t.co("add", t.red("sum", (axis,), mass), wrong_sign))
                with pytest.raises(DerivationError, match="coordinatewise|translation"):
                    g.define(t.Defn(bad), [scores], "bad")
            wrong = t.Input((t.B, t.P, head, axis), 0)
            with pytest.raises(DerivationError, match="physical input axis"):
                g.define(t.Defn(t.softmax(wrong, axis)), [scores], "wrong")
            weights = g.define(t.Defn(out), [scores], "weights")
            if sink:
                from tensor_engine.primitives import of
                assert any("intermediate offset" in p.statement for p in g.stated)
                op = weights.producer
                data = torch.linspace(-1, 2, 12, dtype=DT).reshape(1, 3, 2, 2).requires_grad_()
                bias = torch.tensor([.2, -.4], dtype=DT, requires_grad=True)
                source = interpret(t.Defn(out), op, [data], bias, CTX)
                emitted = of(op).defn(op).executes_as([data], bias, CTX)
                torch.testing.assert_close(source, emitted)
                seed = torch.arange(data.numel(), dtype=DT).reshape_as(data)
                torch.testing.assert_close(torch.autograd.grad(source, (data, bias), seed),
                                           torch.autograd.grad(emitted, (data, bias), seed))
        elif sink:
            weights = g.sink_softmax(scores, "weights", sink="weights", mask="none")
        else:
            weights = g.softmax(scores, "weights", mask="none")
        y = g.attend(weights, v, "attended")
        return _coefficients(g, g.linear(y, x.dims, "merge"), define)
    assert build(True) == build(False)


def test_rows_require_the_query_prefix_on_the_exact_score_port(monkeypatch):
    from tensor_engine.defn.queries import row_input
    g, x, _ = _graph()
    q = g.linear(x, (x.dims[0], g.dim("inner", base_size=3)), "q")
    scores = g.contract(q, q, q.dims[-1], "scores")
    op = g.softmax(scores, "weights").producer
    key = t.Label("key", t.KEY)
    feature, = t.features(x.dims)
    z = t.Input((t.B, t.P, key, feature), 0)

    def masked(target):
        visible = t.Pred((target, key), ("<=", key, target))
        logits = t.Co(z.labels, "where", (visible, z, t.Const((), -float("inf"))))
        return t.softmax(logits, key)

    def rows(out):
        return row_input(op, t.Defn(out)) is op.inputs[0]
    clean = masked(t.P)
    assert rows(clean)
    from tensor_engine.defn.bounds import ratio as certified
    a = certified(clean).logits
    mean = t.red("mean", (key,), a)
    assert not rows(ratio(t.co("exp", t.co("sub", a, mean)), (key,)))
    assert not rows(masked(t.B))
    assert not rows(masked(feature))
    monkeypatch.setattr(core, "_LIB", None)
    assert not rows(masked(t.P))
    assert certified(t.softmax(z, key, sink=t.Param((feature,)))) is None


def test_uncertified_selector_reordering_refuses(monkeypatch):
    g = Graph()
    n, d = (g.dim(name, base_size=4) for name in ("n", "d"))
    s = g.input("scores", n, encoding="dense")
    v = g.input("values", (n, d), encoding="dense")
    m, feature = t.features(v.dims)
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", t.Sel(x.labels, x, m, 2), x)
    out = t.ein((t.B, t.P, feature), t.Input((*x.labels, feature), 1), w)
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match="same computation"):
        g.define(t.Defn(out), [s, v], "probe")


def test_live_max_ties_have_the_same_pullback():
    op, x, z = inputs()
    z = torch.ones_like(z, requires_grad=True)
    over = x.labels[-1:]
    out = _probabilities(t.co("sub", x, t.red("max", over, x)))
    y = interpret(t.Defn(out), op, [z], None, CTX)
    seed = torch.arange(y.numel(), dtype=DT).reshape_as(y)
    actual, = torch.autograd.grad(y, z, seed)
    expected, = torch.autograd.grad(z.softmax(-1), z, seed)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_literals_do_not_enter_real_certificates(value):
    op, x, _ = inputs()
    bad = t.Const((), value)
    assert not core.row_facts(op, t.Defn(t.co("mul", t.Const((), 0.), t.co("add", x, bad))))
    assert not core.row_facts(op, t.Defn(_probabilities(t.co("add", x, bad))))
    g, h, x = _graph()
    with pytest.raises(DerivationError, match="finite"):
        g.define(t.Defn(_probabilities(t.co("add", x, bad))), [h], "bad")


def test_recenter_checks_the_declared_statistic():
    from dataclasses import replace
    from tensor_engine.graph import Reduction
    g, h, x = _graph()
    mass, total = _probabilities(x).args
    for dims in [(g.dim("other", base_size=3),), h.dims]:
        out = t.co("div", mass, replace(total, statistic=Reduction(dims)))
        if dims == h.dims:
            assert g.define(t.Defn(out), [h], "clean").dims == h.dims
        else:
            with pytest.raises(DerivationError, match="statistic|coordinatewise|labelled"):
                g.define(t.Defn(out), [h], "bad")


def test_shared_row_offsets_are_checked_once_per_edge(monkeypatch):
    from tensor_engine.defn import rules
    _, _, x = _graph()
    axis = x.labels[-1]
    z = x
    for _ in range(1100):
        z = t.co("sub", z, t.Stop(t.red("max", (axis,), z)))
    rows = [_probabilities(t.co("mul", z, t.Const((), i))) for i in range(2, 26)]
    out = rows[0]
    for row in rows[1:]:
        out = t.co("add", out, row)
    submitted = 0
    original = core.row_facts

    def counted(op, definition, *args):
        nonlocal submitted
        submitted += len(t.walk(definition.out))
        return original(op, definition, *args)

    monkeypatch.setattr(core, "row_facts", counted)
    result = rules.read(out)
    assert submitted <= 3 * len(t.walk(out))
    stack = [result]
    scales = []
    while stack:
        cell = stack.pop()
        if cell.node.fn == "add":
            stack.extend(cell.operands)
        else:
            logits, = cell.operands
            assert logits.node.fn == "mul" and isinstance(logits.node.args[0], t.Input)
            scales.append(logits.node.args[1].value)
    assert sorted(scales) == list(range(2, 26))


@pytest.mark.parametrize("fn,reverse", [("add", False), ("mul", False), ("mul", True)])
def test_ratio_cannot_change_a_parameter_start(fn, reverse):
    g, h, x = _graph()
    w = t.Param(() if reverse else x.labels[-1:], start=t.Start.INVERSE_DEPTH)
    args = (w, x) if reverse else (x, w)
    logits = t.Co(x.labels, fn, args)
    with pytest.raises(DerivationError, match="same computation|start"):
        g.define(t.Defn(_probabilities(logits)), [h], "bad")
    assert set(g.params) == {"lift"}


@pytest.mark.parametrize("distinct", [False, True])
def test_only_defined_offsets_can_be_erased(monkeypatch, distinct):
    import numpy as np
    from tensor_engine.defn import bounds, rules
    axis = t.Label("key", t.KEY)
    x = t.Input((t.B, t.P, axis), 0)

    shared = t.Param(())

    def row(shift, logits=x):
        p = shared if distinct else t.Param(())
        mass, extra = (t.co("exp", t.co("sub", a, shift)) for a in (logits, p))
        return t.co("div", mass, t.co("add", t.red("sum", (axis,), mass), extra))

    one = t.Const((), 1.)
    bad = [t.co("div", one, t.Const((), 0.)), t.co("log", t.Const((), -1.)),
           t.co("sqrt", t.Const((), -1.)), t.Const((), np.array(float("nan")))]
    folded = t.co("sub", shared, shared)
    for _ in range(5):
        folded = t.co("exp", folded)
    for offset in [*bad, folded]:
        assert bounds.ratio(row(offset)) is None
    # No positive-log domain rule in the scalar safety guard yet.
    assert bounds.ratio(row(t.co("log", one))) is None
    # Even finite fixed arithmetic lacks a floating-intermediate certificate; do not erase it.
    for offset in (t.co("exp", t.Const((), 1000.)), t.co("div", one, t.Const((), 1e-320)),
                   t.co("mul", t.Const((), 1e200), t.Const((), 1e200)), t.co("exp", t.Const((), 0.)),
                   t.co("div", one, one), t.co("sqrt", one)):
        assert bounds.ratio(row(offset)) is None
    assert bounds.ratio(row(t.red("mean", (axis,), x))).sink is not None
    op, a, _ = inputs()
    table = t.Const(a.labels[-1:], [0., float("nan"), 1.])
    assert not core.row_facts(op, t.Defn(t.co("mul", t.Const((), 0.), t.co("add", a, table))))
    assert not core.row_facts(op, t.Defn(_probabilities(t.co("add", a, bad[-1]))))

    shift = shared if distinct else t.red("mean", (axis,), x)
    for _ in range(64):
        shift = t.co("tanh", shift)
    out = row(shift)
    for i in range(23):
        logits = t.co("mul", x, t.Const((), i + 2.)) if distinct else x
        out = t.co("add", out, row(shift, logits))
    submitted = 0
    original = core.row_facts

    def counted(op, definition, *args):
        nonlocal submitted
        submitted += len(t.walk(definition.out))
        return original(op, definition, *args)

    monkeypatch.setattr(core, "row_facts", counted)
    assert rules.read(out).node.fn == "add"
    assert 0 < submitted <= 3 * len(t.walk(out))


def test_zero_product_requires_a_finite_literal_witness(monkeypatch):
    from tensor_engine.graph import Op, Tensor
    op = Op("", (), Tensor("product", ()))
    zero = t.Const((), 0.)
    value = torch.tensor(7., dtype=DT)
    clean = t.Defn(t.co("mul", zero, t.Buf((), lambda ctx: value, recorded=value)))
    assert interpret(clean, op, [], None, CTX).item() == 0
    fact = core.row_facts(op, clean)[clean.out]
    assert fact.lo == fact.hi == (0, False)

    unresolved = t.Buf((), lambda ctx: torch.tensor(float("nan"), dtype=ctx.dtype))
    for factor in (unresolved, t.Const((), lambda ctx: float("inf"))):
        product = t.Defn(t.co("mul", zero, factor))
        assert interpret(product, op, [], None, CTX).isnan().item()
        assert not core.row_facts(op, product)
        g, h, x = _graph()
        with pytest.raises(DerivationError, match="finite"):
            g.define(t.Defn(_probabilities(t.co("add", x, factor))), [h], "bad")

    monkeypatch.setattr(core, "_LIB", None)
    assert not core.row_facts(op, clean)


def test_recorded_buffers_must_be_real():
    from tensor_engine.graph import Op, Tensor
    op = Op("", (), Tensor("product", ()))
    for data, valid in [(float("nan"), False), ([float("inf")], False), ([1., 2.], True)]:
        buf = t.Buf((), recorded=data)
        product = t.co("mul", t.Const((), 0.), buf)
        assert bool(core.row_facts(op, t.Defn(product))) == valid


@pytest.mark.parametrize("extra", [False, True])
def test_masked_rows_require_execution_correspondence(extra):
    g, x, _ = _graph()
    heads = g.dim("heads", base_size=2)
    q = g.linear(x, (heads, *x.dims), "q")
    scores = g.keymask(g.contract(q, q, x.dims, "scores"), "masked", "window", count=1)
    axis, head = t.Label("key", t.KEY), t.feature(heads)
    z = t.Input((t.B, t.P, axis, head), 0)
    p = t.Param((head,)) if extra else None
    shift = t.red("mean", (axis,), z)
    mass = t.co("exp", t.co("sub", z, shift))
    den = t.red("sum", (axis,), mass)
    if extra:
        den = t.co("add", den, t.co("exp", t.co("sub", p, shift)))
    bad = t.co("div", mass, den)
    with pytest.raises(DerivationError, match="same computation|masked"):
        g.define(t.Defn(bad), [scores], "bad")
    clean = t.softmax(z, axis, sink=p)
    # Even a stable masked row needs the actual query domain for initialization moments.
    with pytest.raises(DerivationError, match="masked"):
        g.define(t.Defn(clean), [scores], "weights")
    direct = g.sink_softmax(scores, "direct") if extra else g.softmax(scores, "direct", mask="none")
    assert not core.row_facts(direct.producer, t.Defn(clean), 0, (axis,))


@pytest.mark.parametrize("nested", [False, True])
def test_padded_logits_require_the_actual_row_support_certificate(nested):
    from tensor_engine.defn import bounds, init
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import Base, EXACT
    g = Graph()
    d, wide, block = (g.dim(name, base_size=size) for name, size in (("d", 2), ("wide", 4), ("block", 2)))
    x = g.input("x", d, encoding="dense")
    v, z = (g.linear(x, wide, name) for name in ("v", "z"))
    op = g.pool(v, z, block, "pool", overlap=True, out=d, bias=False).producer
    clean = of(op).defn(op).out
    weights, values = clean.arg.args
    logits = bounds.ratio(weights).logits
    mean = t.red("mean", clean.over, logits)
    centered = t.co("sub", logits, mean)
    bad = t.softmax(centered, clean.over[0]) if nested else ratio(t.co("exp", centered), clean.over)
    out = t.red("sum", clean.over, t.co("mul", bad, values))
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size, ratios={})
    xs = [torch.ones((1, 4, 4), dtype=DT)] * 2
    bases = [Base(1., EXACT)] * 2
    assert interpret(t.Defn(clean), op, xs, None, ctx).isfinite().all()
    assert interpret(t.Defn(out), op, xs, None, ctx).isnan().any()
    assert init.base_value(None, op, clean, bases, g) is not None
    assert init.base_value(None, op, out, bases, g) is None


def _selection_probe(exponential):
    from tensor_engine.primitives import of
    g = Graph()
    n, d = g.dim("n", base_size=4), g.dim("d", base_size=1)
    s = g.input("scores", n, encoding="dense")
    v = g.input("values", (n, d), encoding="dense")
    m, f = t.features(v.dims)
    x = t.Input((t.B, t.P, m), 0)
    if exponential:
        p = _probabilities(x)
    else:
        square = t.red("sum", (m,), t.co("sq", x))
        p = t.co("div", x, t.co("clamp", t.co("sqrt0", square), attr=0.))
    w = t.co("mul", t.Sel(p.labels, p, m, 2), p)
    out = t.ein((t.B, t.P, f), t.Input((*x.labels, f), 1), w)
    op = g.define(t.Defn(out), [s, v], "probe").producer
    scores = op.inputs[0].producer

    def execute(logits, values):
        ctx = SimpleNamespace(dtype=logits.dtype, buffer=None, ratios={}, size=lambda d: d.base_size,
                              factor=lambda op: op.attrs.get("base_factor", 1.))
        source = interpret(t.Defn(out), op, [logits, values], None, ctx)
        stable = of(scores).defn(scores).executes_as([logits], None, ctx)
        emitted = of(op).defn(op).executes_as([stable, values], None, ctx)
        return source, emitted

    return g, execute


@pytest.mark.parametrize("exponential", [False, True])
def test_rewritten_selection_needs_float_order_preservation(exponential):
    g, execute = _selection_probe(exponential)
    assert any("selected indices" in s.statement for s in g.stated)

    dtype = torch.float32 if exponential else torch.float16

    def supports(a, b):
        """Per row (a_i, b_i): whether source and emitted select the same entries, and agree in value."""
        a, b = (torch.as_tensor(x, dtype=dtype).reshape(-1) for x in (a, b))
        rest = (.5, -1.) if exponential else (2., 1.)
        logits = torch.stack([a, b, *(torch.full_like(a, r) for r in rest)], -1)[None]
        values = torch.tensor([1., 10., 20., 30.], dtype=dtype).expand(*logits.shape)[..., None].clone()
        values.requires_grad_(True)
        source, emitted = execute(logits, values)
        u, v = (torch.autograd.grad(y.sum(), values)[0] for y in (source, emitted))
        return ((u != 0) == (v != 0)).flatten(2).all(-1)[0], torch.isclose(source, emitted).flatten(2).all(-1)[0]

    def split(a, b):
        return any((~same & ~close).any() for same, close in (supports(a, b), supports(b, a)))

    # In fp16 the explicit sum of squares rounds before sqrt; vector_norm ties these adjacent scores. exp's float32
    # rounding is the platform's libm: adjacent pairs that one spelling ties and the other orders differ by machine,
    # so the witness is searched among adjacent pairs (the original one first).
    if exponential:
        b = torch.linspace(-0.9, -0.1, 255)
        near = (torch.cat([torch.tensor([-0.4999999403953552]), torch.nextafter(b, torch.zeros_like(b))]),
                torch.cat([torch.tensor([-0.5]), b]))
    else:
        near = (1.6318359375, 1.6328125)
    separated = (-0.4, -0.5) if exponential else (1.75, 1.5)
    assert all(bool(x.all()) for x in supports(*separated))
    assert split(*near)


def test_selection_premise_covers_score_gradient_underflow():
    g, execute = _selection_probe(True)
    assert any("score and value gradients" in s.statement for s in g.stated)

    def gradients(shift):
        logits = (torch.tensor([[[0., -2., -6., -7.]]], dtype=torch.float32) + shift).requires_grad_()
        values = torch.tensor([[[[2.**-64], [0.], [0.], [0.]]]], dtype=logits.dtype, requires_grad=True)
        source, emitted = execute(logits, values)
        (ds, dv), (es, ev) = (torch.autograd.grad(y.sum(), (logits, values)) for y in (source, emitted))
        assert torch.equal(dv, ev) and torch.equal(source, emitted)
        return ds, es

    clean, stable = gradients(0.)
    assert stable.isfinite().all() and stable.any()
    torch.testing.assert_close(clean, stable, atol=0., rtol=1e-5)
    # 2^-64 / sum(exp(logits + 80)) underflows before the source multiplies back by exp.
    ds, es = gradients(80.)
    assert not ds.any() and torch.equal(es, stable)


def test_row_facts_do_not_inherit_the_replaced_executor(monkeypatch):
    from dataclasses import replace
    from tensor_engine.activations import ACTIVATIONS
    op, x, _ = inputs()
    out = ratio(t.co("sigmoid", x), x.labels[-1:])
    definition = t.Defn(out)
    assert core.row_facts(op, definition)[out].simplex
    monkeypatch.setitem(ACTIVATIONS, "sigmoid", replace(ACTIVATIONS["sigmoid"], torch=lambda a: a))
    assert not core.row_facts(op, definition)


def test_row_facts_bind_the_loaded_execution_table(monkeypatch):
    from tensor_engine import torch_ops
    op, x, z = inputs()
    y = _probabilities(x)
    out = ratio(t.co("sigmoid", x), x.labels[-1:])
    definition = t.Defn(out)
    assert core.row_facts(op, definition)[out].simplex
    data = torch.tensor([[[-1., 2., 0.]]], dtype=z.dtype)
    assert (interpret(definition, op, [data], None, CTX) > 0).all()
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "sigmoid", lambda a: a)
    assert (interpret(definition, op, [data], None, CTX) < 0).any()
    assert not core.row_facts(op, definition)
    assert core.row_facts(op, t.Defn(y))[y].simplex


def test_repeated_translations_cannot_amplify_the_previous_shift():
    from tensor_engine.defn.bounds import ratio as certified
    op, x, z = inputs()
    a = t.co("sigmoid", t.co("sigmoid", x))
    for i in range(11):
        a = t.co("add", a, t.Stop(t.red("max", x.labels[-1:], a)))
        if not i:
            single = _probabilities(a)
            assert certified(single)
            assert interpret(t.Defn(single), op, [z], None, CTX).isfinite().all()
    out = _probabilities(a)
    assert interpret(t.Defn(out), op, [z], None, CTX).isnan().any()
    assert certified(out) is None


def test_logit_port_binds_the_actual_activation_executor(monkeypatch):
    from tensor_engine import torch_ops
    from tensor_engine.primitives import of
    g, h, x = _graph()
    definition = t.Defn(_probabilities(t.co("abs", x)))
    weights = g.define(definition, [h], "clean").producer
    activation, = weights.inputs
    z = torch.tensor([[[-1., 2.] * 4]], dtype=DT, requires_grad=True)

    def expanded():
        op = activation.producer
        a = of(op).defn(op).executes_as([z], None, CTX)
        return of(weights).defn(weights).executes_as([a], None, CTX)

    source = interpret(definition, weights, [z], None, CTX)
    torch.testing.assert_close(expanded(), source)
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "abs", lambda a: a)
    assert not torch.allclose(expanded(), source)
    with pytest.raises(DerivationError, match="executor"):
        g.define(definition, [h], "bad")


def test_family_member_execution_cannot_override_the_claim(monkeypatch):
    from tensor_engine import torch_ops
    from tensor_engine.primitives import of
    g, h, x = _graph()
    key = "leaky_relu@0.2"
    definition = t.Defn(_probabilities(t.co(key, x)))
    weights = g.define(definition, [h], "clean").producer
    act = weights.inputs[0].producer
    z = torch.tensor([[[-1., 2.] * 4]], dtype=DT)

    def executed():
        return of(act).defn(act).executes_as([z], None, CTX)

    torch.testing.assert_close(executed(), torch.where(z > 0, z, .2 * z))
    monkeypatch.setitem(torch_ops.ACTIVATIONS, key, torch.zeros_like)
    assert (executed().abs() < .2 * z.abs()).all()
    with pytest.raises(DerivationError, match="executor"):
        g.define(definition, [h], "bad")


@pytest.mark.parametrize("spelling", ["direct", "product"])
def test_runtime_registration_cannot_shadow_scalar_semantics(monkeypatch, spelling):
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.primitives import of
    g, h, x = _graph()
    z = torch.tensor([[[-2., 1., -1., 2.] * 2]], dtype=DT)
    square = t.co("sq", x) if spelling == "direct" else t.co("mul", x, x)
    source = t.Defn(_probabilities(square))
    clean = g.define(source, [h], "probe")
    op = clean.producer
    assert core.row_facts(op, source)[source.out].simplex
    expected = z.square().softmax(-1)
    torch.testing.assert_close(interpret(source, op, [z], None, CTX), expected)
    logits = op.inputs[0].producer
    a = of(logits).defn(logits).executes_as([z], None, CTX)
    torch.testing.assert_close(of(op).defn(op).executes_as([a], None, CTX), expected)
    ref, r, _ = _graph()
    control = ref.feature_softmax(ref.mul(r, r, "probe_0"), r.dims[0], "probe")
    assert _coefficients(g, clean) == _coefficients(ref, control, mass=False)

    monkeypatch.setitem(ACTIVATIONS, "sq", ACTIVATIONS["identity"])
    with pytest.raises(DerivationError, match="unambiguous registration"):
        g.act(h, "sq", "shadow")
    with pytest.raises(DerivationError, match="executor"):
        g.define(source, [h], "bad")


@pytest.mark.parametrize("singleton", ["scores", "values", None])
def test_selection_gather_cannot_broadcast_position_extents(singleton):
    from tensor_engine.primitives import of
    g = Graph()
    n, d = g.dim("members", base_size=2), g.dim("features", base_size=1)
    scores = g.input("scores", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    if singleton == "scores":
        scores = g.position_reduce(scores, "mean", keepdim=True)
    if singleton == "values":
        values = g.position_reduce(values, "mean", keepdim=True)
    m, f = t.features((n, d))
    s = t.Input((t.B, t.P, m), 0)
    v = t.Input((*s.labels, f), 1)
    w = t.co("mul", t.Sel(s.labels, s, m, 1), s)
    source = t.Defn(t.ein((t.B, t.P, f), v, w))
    a = torch.tensor([[[2., 1.], [2., 1.]]], dtype=DT)
    b = torch.tensor([[[[3.], [0.]], [[5.], [0.]]]], dtype=DT)
    if singleton == "scores":
        a = a[:, :1]
    if singleton == "values":
        b = b[:, :1]
    a.requires_grad_()
    b.requires_grad_()
    ctx = SimpleNamespace(dtype=DT, buffer=None, ratios={}, size=lambda d: d.base_size, factor=lambda op: 1.)
    expected = interpret(source, None, [a, b], None, ctx)
    assert expected.shape == (1, 2, 1)
    ds, dv = torch.autograd.grad(expected.sum(), (a, b))
    if singleton:
        assert ds.sum() == (6 if singleton == "values" else 8) and dv.sum() == 4
        with pytest.raises(DerivationError, match="matching executed"):
            g.define(source, [scores, values], "probe")
        return
    op = g.define(source, [scores, values], "probe").producer
    result = of(op).defn(op).executes_as([a, b], None, ctx)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), (a, b)), (ds, dv))


def test_sink_kernel_cannot_reshape_a_head_across_an_extra_position():
    g = Graph()
    h, d, e = (g.dim(name, base_size=size) for name, size in (("h", 2), ("d", 3), ("e", 4)))
    q, k = (g.input(name, (h, d, e), encoding="dense") for name in ("q", "k"))
    first = g.contract(q, k, e, "first")
    scores = g.contract(first, first, d, "second")
    lead = t.leading(scores, pairwise=True)
    z = t.Input((*lead, t.feature(h)), 0)
    out = t.softmax(z, lead[2], sink=t.Param(z.labels[-1:]))
    with pytest.raises(DerivationError, match="extra logit layout"):
        g.define(t.Defn(out), [scores], "weights")
    assert not g.params


def test_bare_pair_placement_needs_the_core(monkeypatch):
    g, h, _ = _graph()
    scores = g.contract(h, h, h.dims, "scores")
    definition = t.Defn(t.Input((t.B, t.P, t.Label("key", t.KEY)), 0))
    assert g.define(definition, [scores], "plain") is scores
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match="physical input axis"):
        g.define(definition, [scores], "unsupported")


def test_synthetic_ports_refuse_unencodable_labels():
    from tensor_engine.defn.bounds import ratio as certified
    axis = t.Label("key", t.KEY)
    _, x, _ = inputs()
    for label in (t.Label("storage", t.STORAGE), t.Label("packed", t.FEATURE, packed=x.labels[1:])):
        z = t.Input((t.B, t.P, axis, label), 0)
        assert not certified(t.softmax(z, axis))
        assert not certified(t.softmax(z, axis, sink=t.Param((label,))))


def test_scalar_values_need_a_selection_law():
    g = Graph()
    n = g.dim("members", base_size=3)
    scores, values = (g.input(k, n, encoding="dense") for k in ("scores", "values"))
    axis = t.feature(n)
    s = t.Input((t.B, t.P, axis), 0)
    w = t.co("mul", s, t.Sel(s.labels, s, axis, 2))
    out = t.ein((t.B, t.P), w, t.Input(s.labels, 1))
    with pytest.raises(DerivationError, match="scalar.*selection|selection.*scalar"):
        g.define(t.Defn(out), [scores, values], "probe")


@pytest.mark.parametrize("size,k,reason", [(None, 1, "reference size"), (2, 0, "positive integer"),
                                          (2, 3, "reference k = 3 exceeds")])
def test_bad_member_counts_are_derivation_refusals(size, k, reason):
    g = Graph()
    n, d = g.dim("members", base_size=size), g.dim("features", base_size=2)
    s = g.input("scores", n, encoding="dense")
    v = g.input("values", (n, d), encoding="dense")
    m, f = t.features((n, d))
    a = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", t.Sel(a.labels, a, m, k), a)
    out = t.ein((t.B, t.P, f), w, t.Input((*a.labels, f), 1))
    with pytest.raises(DerivationError, match=reason):
        g.define(t.Defn(out), [s, v], "bad")
    assert not g.ops


def test_reversed_extra_parameter_axes_refuse_before_allocation():
    g = Graph()
    h, d, e = (g.dim(name, base_size=size) for name, size in (("h", 2), ("d", 3), ("e", 4)))
    q, k = (g.input(name, (h, d, e), encoding="dense") for name in ("q", "k"))
    scores = g.contract(q, k, e, "scores")
    axis = t.Label("key", t.KEY)
    z = t.Input((t.B, t.P, axis, *t.features((h, d))), 0)
    out = t.softmax(z, axis, sink=t.Param(z.labels[:2:-1]))
    with pytest.raises(DerivationError, match="extra logit layout"):
        g.define(t.Defn(out), [scores], "weights")
    assert not g.params


def test_selected_broadcast_adjoint_does_not_become_a_plain_contraction():
    from tensor_engine.defn import diff, selection
    g = Graph()
    n, d = g.dim("members", base_size=2), g.dim("features", base_size=1)
    scores = g.input("scores", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    primal = g.input("primal", d, encoding="dense")
    m, f = t.features((n, d))
    s = t.Input((t.B, t.P, m), 0)
    v = t.Input((*s.labels, f), 1)
    u = t.Input((t.B, t.P, f), 2)
    w = t.co("mul", t.Sel(s.labels, s, m, 1), s)
    pull = diff.adjoint(t.Defn(t.ein(s.labels, v, u)), w)[2]
    plain = t.ein(u.labels, *pull.args)
    a = torch.tensor([[[2., 1.], [2., 1.]]], dtype=DT)
    b = torch.tensor([[[[3.], [0.]], [[5.], [0.]]]], dtype=DT)
    xs = [a, b, torch.ones((1, 1, 1), dtype=DT)]
    assert interpret(t.Defn(pull), None, xs, None, CTX).item() == 16
    assert interpret(t.Defn(plain), None, xs, None, CTX).flatten().tolist() == [6., 10.]
    assert selection.selected_sum(plain) and selection.selected_sum(pull) is None
    with pytest.raises(DerivationError, match="broadcast adjoint"):
        g.define(t.Defn(pull), [scores, values, primal], "bad")
    from tensor_engine.graph import Op
    op = Op("", (scores, values, primal), primal)
    unselected = diff.adjoint(t.Defn(t.ein(s.labels, v, u)), s)[2]
    assert core.row_facts(op, t.Defn(t.ein(u.labels, *unselected.args)))
    assert not core.row_facts(op, t.Defn(unselected))


@pytest.mark.parametrize("fixed_key", [False, True])
@pytest.mark.parametrize("extra", [False, True])
def test_unproduced_scores_read_their_counts_by_label_role(fixed_key, extra):
    from tensor_engine import Mono
    from tensor_engine.primitives.base import key_position_count
    from tensor_engine.primitives.softmax import ATTENDING, VISIBLE
    from tensor_engine.rulelang.semantics import quantity
    g = Graph(seq=Mono.of(width=1))
    d = g.dim("d", base_size=2)
    a = g.input("x", d, encoding="dense")
    a.layout = ("batch", *((g.counts.seq, 2) if fixed_key else (2, g.counts.seq)), d)
    key = t.Label("key", t.KEY, extent=2 if fixed_key else "infer")
    h = t.feature(d)
    x = t.Input((t.B, t.P, key, h), 0)
    out = t.Defn(t.softmax(x, key, sink=t.Param((h,)) if extra else None))
    if not fixed_key:
        # The term's key is the layout's secondary axis: its growing extent has no witness.
        with pytest.raises(DerivationError, match="finite extent for a secondary carried position"):
            g.define(out, [a], "bad")
        assert not g.params
        return
    op = g.define(out, [a], "row").producer
    assert (-quantity(VISIBLE, op), quantity(ATTENDING, op), key_position_count(op)) == (Mono(), g.counts.seq, 2)


@pytest.mark.parametrize("masked", ["scores", "values"])
def test_selection_cannot_skip_masked_members(masked):
    g = Graph()
    n, d = g.dim("members", base_size=2), g.dim("features", base_size=1)
    scores = g.input("scores", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    for x in (scores, values):
        x.layout = ("batch", g.counts.seq, g.counts.seq, *x.dims)
    if masked == "scores":
        scores = g.keymask(scores, "masked", "window", count=1)
    else:
        values = g.keymask(values, "masked", "window", count=1)
    m, f = t.features((n, d))
    lead = t.leading(scores)
    s = t.Input((*lead, m), 0)
    v = t.Input((*lead, m, f), 1)
    w = t.co("mul", t.Sel(s.labels, s, m, 1), s)
    source = t.Defn(t.ein((*lead, f), v, w))
    with pytest.raises(DerivationError, match="finite selection"):
        g.define(source, [scores, values], "bad")


@pytest.mark.parametrize("extra", [False, True])
def test_key_counts_must_cover_all_contributing_ports(extra):
    from tensor_engine import Mono
    g = Graph(seq=Mono.of(sequence=1))
    h, d = g.dim("heads", base_size=2), g.dim("d", base_size=3)
    q, k = (g.input(name, (h, d), encoding="dense") for name in ("q", "k"))
    a, b = g.contract(q, k, d, "first"), g.contract(k, q, d, "second")
    other = g.input("extra", h, encoding="dense")
    other.layout = ("batch", g.counts.seq, Mono.of(width=1), h)
    axis, head = t.Label("key", t.KEY), t.feature(h)
    z = t.Input((t.B, t.P, axis, head), 0)
    out = t.Defn(t.softmax(z, axis, sink=t.Param((head,)) if extra else None))
    partial = g.concat([a, other], (h,), "partial", along="positions", physical_axis=2)
    with pytest.raises(DerivationError, match="key and query counts"):
        g.define(out, [partial], "bad")
    fixed = g.contract(q, k, d, "fixed", keys=Mono())
    mixed = g.concat([a, fixed], (h,), "mixed", along="positions", physical_axis=2)
    with pytest.raises(DerivationError, match="uniform key and query counts"):
        g.define(out, [mixed], "heterogeneous")
    total = g.concat([a, b], (h,), "total", along="positions", physical_axis=2)
    assert g.define(out, [total], "weights").dims == (h,)


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_pair_provenance_requires_matching_leading_ranks(extra, reverse):
    g = Graph()
    h, d, e = (g.dim(name, base_size=size) for name, size in (("h", 2), ("d", 3), ("e", 4)))
    a, b = (g.input(name, (h, d, e), encoding="dense") for name in ("a", "b"))
    q = g.input("q", (h, d), encoding="dense")
    first = g.contract(a, b, e, "first")
    operands = (first, q) if reverse else (q, first)
    scores = g.contract(*operands, d, "scores")
    lead = t.leading(scores, pairwise=True)
    z = t.Input((*lead, t.feature(h)), 0)
    out = t.softmax(z, lead[2], sink=t.Param(z.labels[-1:]) if extra else None)
    with pytest.raises(DerivationError, match="pair.*layout|extra logit layout"):
        g.define(t.Defn(out), [scores], "bad")
    assert not g.params


def _rectangular(define, extra, queries=None, consumer=None, producer=("input", "memory", 1)):
    from tensor_engine import Mono
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.primitives.base import key_position_count

    g = Graph()
    width, head, classes = (g.dim(name) for name in ("width", "head", "classes"))
    x = g.input("x", width, encoding="dense")
    memory = g.input("memory", width, encoding="dense")
    g.counts.position_extents[("memory", 1)] = (2, Mono())
    if queries is not None:
        g.counts.position_extents[("x", 1)] = (queries, Mono())
    count = producer
    q = g.linear(x, head, "W_q")
    k, v = (g.linear(memory, head, name) for name in ("W_k", "W_v"))
    scores = g.contract(q, k, head, "scores", key_count=count)
    if define:
        axis = t.Label("key", t.KEY)
        z = t.Input((t.B, t.P, axis), 0)
        out = t.softmax(z, axis, sink=t.Param(()) if extra else None)
        probs = g.define(t.Defn(out), [scores], "probs")
    elif extra:
        probs = g.sink_softmax(scores, "probs", sink="probs", mask="none", key_count=count)
    else:
        probs = g.softmax(scores, "probs", mask="none", key_count=count)
    assert key_position_count(probs.producer) == count
    attended = g.attend(probs, v, "attended", key_count=consumer)
    if queries is not None:
        attended = g.slice(attended, (head,), "first", position_index=(1, slice(0, 1)))
    g.loss(g.linear(attended, classes, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("extra", [False, True])
def test_defined_row_moments_use_the_query_extent(extra):
    """Three queries, two keys, one loss position. Integrate the row under the iid Gaussian score law."""
    import numpy as np
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.constants import MOMENT_TOLERANCE
    from tests.step_constants_cases import ATTENTION_BASE

    g = _rectangular(True, extra, queries=3)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(ATTENTION_BASE, {}, {}))
    laws = model.predicted_rms(1, with_laws=True)
    grid, weights = map(torch.from_numpy, np.polynomial.hermite_e.hermegauss(64))
    logits = torch.cartesian_prod(grid, grid) * laws["scores"][0].rms
    if extra:
        logits = torch.cat((logits, torch.zeros_like(logits[:, :1])), dim=1)
    p = logits.softmax(dim=1)[:, :2]
    measure = torch.outer(weights, weights).flatten() / (2 * torch.pi)
    energy = (measure @ p.square().sum(1)).item()
    overlap = (measure @ p).square().sum().item()    # distinct queries have independent scores
    expected = np.full((3, 3), overlap)
    np.fill_diagonal(expected, energy)
    law, = laws["attended"]
    assert law.moments == pytest.approx((laws["W_v"][0].rms * energy ** .5, overlap / energy),
                                        rel=MOMENT_TOLERANCE)
    np.testing.assert_allclose(law.gram[t.POSITION].table(), expected, rtol=MOMENT_TOLERANCE)


@pytest.mark.parametrize("queries", [1, 3])
@pytest.mark.parametrize("extra", [False, True])
def test_rectangular_rows_carry_the_finite_key_count(queries, extra):
    from tensor_engine import ADAM
    from tests.step_constants_cases import ATTENTION_BASE, predict

    def build(define):
        return predict(_rectangular(define, extra, consumer=("input", "memory", 1)), ADAM, ATTENTION_BASE, {}, 2, queries)

    actual, reference = build(True), build(False)
    assert actual.params.keys() == reference.params.keys()
    assert any(k[0] == "W_q" for k in actual.params)
    assert actual.backward["scores"] == reference.backward["scores"]
    assert any(actual.backward["scores"])


def test_masked_key_join_is_not_a_single_visibility_domain():
    g = Graph()
    d = g.dim("d", base_size=3)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    a = g.contract(q, k, d, "first")
    part = g.keymask(a, "restricted", "window", count=2)
    joined = g.concat([part, part], (), "joined", along="positions", physical_axis=2)
    key = t.Label("key", t.KEY)
    x = t.Input((t.B, t.P, key), 0)
    with pytest.raises(DerivationError, match="masked"):
        g.define(t.Defn(t.softmax(x, key)), [joined], "bad")


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("sampled", [False, True])
def test_masked_moments_require_query_domain_and_joint_visibility(extra, sampled):
    from tensor_engine import Mono
    g = Graph()
    d = g.dim("d", base_size=3)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    g.counts.position_extents[("q", 1)] = (2, Mono())
    domain = 2 if sampled else 3
    g.counts.position_extents[("k", 1)] = (domain, Mono())
    scores = g.contract(q, k, d, "scores", key_count=domain)
    if sampled:
        selector = g.contract(q, k, d, "selector", key_count=domain)
        masked = g.keymask(scores, "selected", "topk", selector=selector, count=1)
    else:
        masked = g.keymask(scores, "window", "window", count=domain)
    axis = t.Label("key", t.KEY)
    x = t.Input((t.B, t.P, axis), 0)
    out = t.Defn(t.softmax(x, axis, sink=t.Param(()) if extra else None))
    with pytest.raises(DerivationError, match="masked"):
        g.define(out, [masked], "bad")
    assert g.define(out, [scores], "clean").dims == scores.dims


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("bad_count", [{"producer": 4}, {"consumer": 4}, {"producer": None}])
def test_row_key_domain_must_match_values_and_consumer(extra, bad_count):
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.step_constants_cases import ATTENTION_BASE
    g = _rectangular(True, extra, queries=3, **bad_count)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(ATTENTION_BASE, {}, {}))
    with pytest.raises(DerivationError, match="key extent"):
        model.predicted_rms(1)


def test_row_wire_shares_equal_port_reads():
    op, x, z = inputs()
    repeated = t.Input(x.labels, x.index)
    out = t.co("add", x, repeated)
    facts = core.row_facts(op, t.Defn(out), 0, x.labels[-1:])
    assert facts[x] == facts[repeated]
    shift = facts[out].value
    assert shift.kind == "shifted"
    y = interpret(t.Defn(out), op, [z], None, CTX)
    moved = interpret(t.Defn(out), op, [z + 1], None, CTX)
    torch.testing.assert_close(moved - y, torch.full_like(y, float(shift.coefficient)))


@pytest.mark.parametrize("scaled", [False, True, None])
def test_selected_sum_moment_reads_only_executed_factors(scaled, monkeypatch):
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    n, d = g.dim("members", base_size=2), g.dim("features", base_size=2)
    scores = g.input("scores", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    m, f = t.features((n, d))
    s = t.Input((t.B, t.P, m), 0)
    v = t.Input((*s.labels, f), 1)
    w = t.co("mul", t.Sel(s.labels, s, m, 2), s)
    total = t.ein((t.B, t.P, f), w, v)
    out = total if scaled is None else t.co("mul", total, t.Const((), 2.))
    if scaled:
        out = t.co("mul", t.Fac(), out)
    ctx = SimpleNamespace(dtype=DT, factor=lambda op: 3., size=lambda dim: dim.base_size)
    op = Op("", (scores, values), values)
    data = [torch.ones(1, 1, 2, dtype=DT), torch.eye(2, dtype=DT)[None, None]]
    predicted = laws.evaluate(out, op, [laws.opaque((x.square().mean().sqrt().item(), 0.)) for x in data], ctx)
    executed = interpret(t.Defn(out), op, data, None, ctx)
    assert predicted.rms == pytest.approx(executed.square().mean().sqrt().item())
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError):
        laws.evaluate(out, op, [laws.opaque((1., 0.))] * 2, ctx)


def test_shared_key_joins_keep_a_compact_count():
    from tensor_engine.graph import count_value
    from tensor_engine.primitives.base import key_position_count
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    x = g.contract(q, k, d, "scores")
    for i in range(8):
        a = g.concat([x, x], (), f"joined{i}", along="positions", physical_axis=2)
        b = g.concat([x, x], (), f"peer{i}", along="positions", physical_axis=2)
        x = g.add(a, b, f"scores{i}")
    key = t.Label("key", t.KEY)
    z = t.Input((t.B, t.P, key), 0)
    probs = g.define(t.Defn(t.softmax(z, key)), [x], "weights")
    count = key_position_count(probs.producer)
    reads = []

    def source(axis):
        reads.append(axis)
        return 3

    assert count_value(count, source) == torch.cat([torch.empty(3)] * 2**8).numel()
    assert reads == [None]


def test_shared_position_extent_visits_each_sum_once():
    from tensor_engine.graph import count_value
    calls = []
    axis = ("add", ("input", "q", 1), 1)
    for _ in range(12):
        axis = ("add", axis, axis)

    def extent(e):
        calls.append(e)
        return 2

    assert count_value(axis, extent) == 3 * 2**12
    assert calls == [("input", "q", 1)]


def test_no_core_does_not_inherit_a_rectangular_key_declaration(monkeypatch):
    from tensor_engine.primitives.base import first_step_keys
    from tensor_engine.errors import FirstStepRefused
    g = _rectangular(False, False)
    op = g.tensors["attended"].producer
    ctx = SimpleNamespace(position_count=lambda e: 3 if e is None else 2)
    sc = SimpleNamespace(ctx=ctx, extent=lambda source: source)
    domain = (("input", "memory", 1),)
    assert first_step_keys(op, sc, 2, domain) == 2
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(FirstStepRefused, match="key-side operand"):
        first_step_keys(op, sc, 2, domain)


def test_stop_preserves_the_physical_value_axis():
    from tensor_engine.defn import laws
    from tensor_engine.primitives import of
    from tensor_engine.primitives.keymask import Visibility
    g = _rectangular(False, False, consumer=2)
    op = g.tensors["attended"].producer
    weights, values = op.inputs
    y = of(op).defn(op).out
    p, v = y.args
    wrapped = t.ein(y.labels, p, t.Stop(v))
    ctx = SimpleNamespace(position_axis=lambda source: axes[source], position_count=lambda n: n,
                          notes={weights: (0., Visibility("none", key_counts=(2,)))})
    inputs = [laws.opaque((1., 0.))] * 2
    axes = {weights: 3, values: 2}
    assert laws.evaluate(wrapped, op, inputs, ctx).moments == laws.evaluate(y, op, inputs, ctx).moments
    axes[values] = 1
    with pytest.raises(DerivationError, match="key extent"):
        laws.evaluate(wrapped, op, inputs, ctx)


def test_pair_count_interns_shared_count_expressions():
    from tensor_engine.defn import memo, program
    from tensor_engine.graph import count_value
    calls = []

    class Size(int):
        def __hash__(self):
            calls.append(self)
            return super().__hash__()

    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    size = ("add", Size(2), 1)
    for _ in range(12):
        size = ("add", size, size)
    x = g.contract(q, k, d, "scores", key_count=size)
    axis = t.Label("key", t.KEY)
    row = t.softmax(t.Input((t.B, t.P, axis), 0), axis)
    calls.clear()
    with memo.scope():
        count = program.pair_count(row, x)
        assert count_value(count, None) == 3 * 2**12
        assert program.pair_count(row, x) is count
    assert len(calls) < 100


def test_undefined_stopped_offset_is_not_cancelled():
    from tensor_engine.defn.bounds import ratio as certified
    g, h, x = _graph()
    offset = t.Stop(t.co("log", t.Const((), -1.)))
    out = _probabilities(t.co("sub", x, offset))
    assert interpret(t.Defn(out), None, [torch.ones(1, 1, 8, dtype=DT)], None, CTX).isnan().all()
    assert certified(out) is None
    with pytest.raises(DerivationError):
        g.define(t.Defn(out), [h], "bad")


def test_selected_mass_uses_the_same_entries_and_axis(monkeypatch):
    from tensor_engine.defn.bounds import own_sum
    from tensor_engine.defn import selection
    op, x, data = inputs()
    m, f = x.labels[-2:]
    score = t.Input(x.labels[:-1], 0)
    mask = t.Sel(score.labels, score, m, 2)
    mass = t.co("mul", mask, score)
    total = t.red("sum", (m,), mass)
    floor = t.Const((), .5)
    weight = t.co("div", mass, t.co("add", floor, total))
    v = t.Input(x.labels, 1)
    out = t.ein((t.B, f), v, weight)
    z = torch.tensor([[2., 4.], [1., 3.]], dtype=DT)
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size)
    y = interpret(t.Defn(out), op, [z, data], None, ctx)
    torch.testing.assert_close(y, (data * z[..., None]).sum(1) / (z.sum(1, keepdim=True) + .5))
    assert own_sum(weight) == (mass, (m,), floor)
    assert selection.selected_sum(out)
    wrong = t.co("div", mass, t.red("sum", (m,), score))
    assert not own_sum(wrong)
    assert not selection.selected_sum(t.ein((t.B, f), v, wrong))
    # A literal inside a normalised measure would rescale its floor.
    doubled = t.co("mul", t.Const((), 2.), mass)
    rescaled = t.co("div", doubled, t.co("add", floor, t.red("sum", (m,), doubled)))
    assert own_sum(rescaled) and not selection.selected_sum(t.ein((t.B, f), v, rescaled))
    # The ranked score is one factor, however it is spelled.
    for score_ in (t.co("mul", score, t.co("sigmoid", score)), t.co("mul", score, score), t.co("sq", score)):
        ranked = t.co("mul", t.Sel(score_.labels, score_, m, 2), score_)
        assert selection.selected_sum(t.ein((t.B, f), v, ranked))
    literal = t.co("mul", t.Const((), 2.), mass)
    assert selection.selected_sum(t.ein((t.B, f), v, literal))
    assert selection.selected_sum(t.co("mul", t.co("mul", t.Const((), 2.), t.ein((t.B, f), v, mass)), t.Const((), 4.)))
    monkeypatch.setattr(core, "_LIB", None)
    assert not own_sum(weight)
    assert not selection.selected_sum(out)
    assert not selection.selected_sum(t.ein((t.B, f), v, literal))
    assert not selection.selected_sum(t.co("mul", t.co("mul", t.Const((), 2.), t.ein((t.B, f), v, mass)),
                                           t.Const((), 4.)))


def test_distinct_logits_do_not_rebuild_a_shared_stopped_offset(monkeypatch):
    from tensor_engine.defn import bounds, correspondence, memo
    _, _, x = _graph()
    offset = t.red("mean", x.labels[-1:], x)
    for _ in range(80):
        offset = t.co("tanh", offset)
    offset = t.Stop(offset)
    original, visits = correspondence.rebuild, []

    def counted(node, children):
        visits.append(node)
        return original(node, children)

    monkeypatch.setattr(correspondence, "rebuild", counted)
    with memo.scope():
        for i in range(24):
            other = t.Input(x.labels, i + 1)
            assert bounds.ratio(_probabilities(t.co("sub", other, offset))) is None
    assert len(visits) < 10 * len(t.walk(offset))


def test_count_outputs_share_their_additive_prefix():
    from tensor_engine.graph import CountDAG, count_value
    visits = []

    class Edges(tuple):
        def __iter__(self):
            visits.append(self)
            return super().__iter__()

    counts = CountDAG()
    prefix = counts.read(1)
    for _ in range(64):
        prefix = counts.join(Edges((prefix, prefix)))
    for i in range(32):
        root = counts.join((prefix, counts.read(i)))
        assert count_value(counts.emit(root), None) == 2**64 + i
    assert len(visits) <= 3 * 64


def _selection_op(m, f):
    from tensor_engine.graph import Op, Tensor
    return Op("", (Tensor("scores", (m.dim,)), Tensor("values", (m.dim, f.dim))), Tensor("out", (f.dim,)))


@pytest.mark.parametrize("k", [0, 3])
def test_direct_selection_moments_require_an_executable_count(k):
    from tensor_engine.defn import laws
    _, x, data = inputs()
    m, f = x.labels[-2:]
    score = t.Input(x.labels[:-1], 0)
    v = t.Input(x.labels, 1)
    w = t.co("mul", t.Sel(score.labels, score, m, k), score)
    if not k:
        w = ratio(w, (m,))
    out = t.ein((t.B, f), w, v)
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size)
    with pytest.raises(DerivationError, match="between 1 and 2 members"):
        laws.evaluate(out, _selection_op(m, f), [laws.opaque((1., 0.))] * 2, ctx)
    if k:
        with pytest.raises(RuntimeError, match="out of range"):
            interpret(t.Defn(out), None, [torch.ones(2, 2, dtype=DT), data], None, ctx)
    else:
        assert interpret(t.Defn(out), None, [torch.ones(2, 2, dtype=DT), data], None, ctx).isnan().all()


def test_valid_offset_prefixes_are_submitted_once(monkeypatch):
    from tensor_engine.defn import bounds, memo
    _, _, x = _graph()
    offset = t.red("mean", x.labels[-1:], x)
    original, sizes = core.row_facts, []

    def counted(op, definition, *args):
        sizes.append(len(t.walk(definition.out)))
        return original(op, definition, *args)

    monkeypatch.setattr(core, "row_facts", counted)
    with memo.scope():
        for _ in range(96):
            offset = t.Stop(offset)
            row = _probabilities(t.co("sub", x, offset))
            assert bounds.ratio(row).logits is x
    assert sum(sizes) < 20 * 96


def test_key_counts_stay_shared_in_bound_attributes():
    from tensor_engine.graph import count_value
    from tensor_engine.primitives.base import key_position_count
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    prefix = ("input", "k", 1)
    for n in range(2, 40):
        prefix = ("add", prefix, n)
    previous = None
    for i in range(1, 16):
        scores = g.contract(q, k, d, f"score{i}", key_count=("add", prefix, i))
        count = key_position_count(scores.producer)
        assert count_value(count, lambda axis: 3) == 3 + sum(range(2, 40)) + i
        if previous is not None:
            assert count[1] is previous[1]
        previous = count


def test_explicit_sequence_bound_survives_count_binding():
    from tensor_engine.graph import count_value
    from tensor_engine.primitives.base import key_position_count
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    expr = ("slice", 8, None, ("add", None), None)
    scores = g.contract(q, k, d, "scores", key_count=expr)
    count = key_position_count(scores.producer)
    assert count_value(count, lambda _: 3) == count_value(expr, lambda _: 3) == len(range(8)[:3])


@pytest.mark.parametrize("rms,eps", [(0., 0.), (1., -2.), (1., float("nan"))])
def test_direct_selection_moments_require_defined_normalization(rms, eps):
    from tensor_engine.defn import laws
    _, x, data = inputs()
    m, f = x.labels[-2:]
    score = t.Input(x.labels[:-1], 0)
    mass = t.co("mul", t.Sel(score.labels, score, m, 2), score)
    den = t.co("add", t.red("sum", (m,), mass), t.Const((), eps))
    out = t.ein((t.B, f), t.co("div", mass, den), t.Input(x.labels, 1))
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size)
    xs = [torch.full((2, 2), rms, dtype=DT), data]
    assert not interpret(t.Defn(out), None, xs, None, ctx).isfinite().all()
    with pytest.raises(DerivationError, match="normalization"):
        laws.evaluate(out, _selection_op(m, f), [laws.opaque((rms, 0.)), laws.opaque((1., 0.))], ctx)


def test_additive_mass_prefixes_have_bounded_local_wires(monkeypatch):
    from tensor_engine.defn import bounds, memo
    _, _, x = _graph()
    mass = x
    original, sizes = core.row_facts, []

    def counted(op, definition, *args):
        sizes.append(len(t.walk(definition.out)))
        return original(op, definition, *args)

    monkeypatch.setattr(core, "row_facts", counted)
    with memo.scope():
        for _ in range(64):
            mass = t.co("add", mass, x)
            assert bounds.own_sum(ratio(mass, x.labels[-1:])) == (mass, x.labels[-1:], None)
    assert sum(sizes) <= 6 * 64


def test_selected_scores_cannot_serve_as_their_own_values():
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    d = g.dim("members", base_size=2)
    s = g.input("scores", d, encoding="dense")
    m = t.feature(d)
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", x, t.Sel(x.labels, x, m, 2))
    out = t.ein((t.B, t.P), w, x)
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size)
    data = torch.tensor([[[1., -1.]]], dtype=DT)
    op = Op("", (s,), s)
    assert interpret(t.Defn(out), op, [data], None, ctx).item() == 2.
    with pytest.raises(DerivationError, match="distinct"):
        laws.evaluate(out, op, [laws.opaque((1., 0.))], ctx)


@pytest.mark.parametrize("extra", [False, True])
def test_row_domain_includes_executed_contraction_keys(extra):
    from tensor_engine.primitives import of
    from tensor_engine.primitives.attend import attend
    from tests.plants.refusals_3 import context
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k, v = (g.input(name, d, encoding="dense") for name in ("q", "k", "v"))
    scores = g.contract(q, k, d, "scores", key_count=1)
    probs = (g.sink_softmax if extra else g.softmax)(scores, "p", mask="none", key_count=2)
    ctx = context(seq_len=3, position_axis=lambda x: 1 if x is k else 2 if x is v else 3)
    # A singleton score row broadcasts rather than normalizing over the two values.
    p = of(probs.producer).defn(probs.producer).executes_as([torch.zeros(1, 3, 1)], torch.zeros(()), ctx)
    values = torch.ones(1, 2, 2)
    torch.testing.assert_close(attend(p, values), torch.full((1, 3, 2), 1. if extra else 2.))
    with pytest.raises(DerivationError, match="key extent"):
        of(probs.producer).predict(probs.producer, [(1., 0.)], ctx)
    assert probs not in ctx.notes


def test_balanced_key_extent_is_not_a_shared_subtree():
    from tensor_engine.graph import count_value
    from tensor_engine.primitives.base import key_position_count
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    expr = ("add", *(("input", name, 1) for name in ("l", "m", "r")))
    scores = g.contract(q, k, d, "scores", key_count=expr)
    assert count_value(key_position_count(scores.producer), lambda e: len(e[1])) == 3


def test_compound_external_rankings_are_not_repeatedly_encoded(monkeypatch):
    from tensor_engine.defn import selection
    _, x, _ = inputs()
    m = x.labels[-2]
    s = t.Input((t.B, m), 0)
    v = t.Input((t.B, *x.labels[1:]), 1)
    bias = t.Buf((m,))
    original, sizes = core.row_facts, []

    def counted(op, definition, *args):
        sizes.append(len(t.walk(definition.out)))
        return original(op, definition, *args)

    monkeypatch.setattr(core, "row_facts", counted)
    for _ in range(64):
        bias = t.co("tanh", bias)
        mask = t.Sel(s.labels, t.co("add", s, bias), m, 1)
        out = t.ein((t.B, x.labels[-1]), t.co("mul", s, mask), v)
        assert selection.selected_sum(out) is None
    assert sum(sizes) <= 3 * 64


def test_selected_values_cannot_be_a_view_of_their_scores():
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    d, f = g.dim("members", base_size=2), g.dim("feature", base_size=1)
    scores = g.input("scores", d, encoding="dense")
    values = g.expand(scores, (d, f), "alias", new=(1,))
    m, feature = t.features((d, f))
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", x, t.Sel(x.labels, x, m, 2))
    out = t.ein((t.B, t.P, feature), w, t.Input((*x.labels, feature), 1))
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size)
    data = torch.tensor([[[1., -1.]]], dtype=DT)
    op = Op("", (scores, values), values)
    assert interpret(t.Defn(out), op, [data, data[..., None]], None, ctx).item() == 2.
    with pytest.raises(DerivationError, match="distinct"):
        laws.evaluate(out, op, [laws.opaque((1., 0.))] * 2, ctx)


def test_input_score_key_axis_must_agree_with_the_declared_domain():
    from tensor_engine.primitives import of
    from tests.plants.refusals_3 import context
    g = Graph()
    h, d = g.dim("heads", base_size=2), g.dim("d", base_size=3)
    scores = g.input("scores", h, encoding="dense")
    scores.layout = ("batch", g.counts.seq, 1, h)
    v = g.input("v", (h, d), encoding="dense")
    probs = g.softmax(scores, "p", mask="none", key_count=2)
    output = g.attend(probs, v, "out")
    ctx = context(seq_len=3, position_axis=lambda x: 2 if x is v else 3)
    with pytest.raises(DerivationError, match="key extent"):
        weights = of(probs.producer).predict(probs.producer, [(1., 0.)], ctx)
        of(output.producer).predict(output.producer, [weights, (1., 0.)], ctx)


def test_repeated_input_references_are_wire_leaves():
    from tensor_engine.graph import count_value
    from tensor_engine.primitives.base import key_position_count
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    expr = ("mul", *(tuple(["input", k.name, 1]) for _ in range(3)))
    scores = g.contract(q, k, d, "scores", key_count=expr)
    assert count_value(key_position_count(scores.producer), lambda e: 2) == 8


def test_a_prediction_shares_count_evaluation_across_consumers():
    from dataclasses import replace
    from tensor_engine.primitives.base import finite_keys
    from tests.plants.refusals_3 import context
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    prefix = ("input", k.name, 1)
    calls = []

    class Extents(dict):
        def __getitem__(self, key):
            calls.append(key)
            return super().__getitem__(key)

    ctx = context(seq_len=3, position_extents=Extents({(k.name, 1): (2, g.counts.seq)}))
    for i in range(1, 25):
        prefix = ("add", prefix, 1)
        op = g.contract(q, k, d, f"scores{i}", key_count=prefix).producer
        assert finite_keys(op, ctx) == 2 + i
    assert calls == [(k.name, 1)]
    other = replace(ctx, position_extents={(k.name, 1): (4, g.counts.seq)})
    assert finite_keys(op, other) == 4 + i


def test_key_slice_cannot_inherit_the_unsliced_extent():
    from tensor_engine.primitives import of
    from tests.plants.refusals_3 import context
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    scores = g.contract(q, k, d, "scores", key_count=2)
    cropped = g.slice(scores, (), "cropped", position_index=(2, slice(0, 1)))
    probs = g.softmax(cropped, "weights", mask="none", key_count=2)
    ctx = context(seq_len=2, position_axis=lambda source: 2)
    with pytest.raises(DerivationError, match="key extent"):
        of(probs.producer).predict(probs.producer, [(1., 0.)], ctx)


def test_separately_written_composite_count_operands():
    from tensor_engine.graph import CountDAG, count_value
    expr = ("mul", *(tuple(["add", 1, 2]) for _ in range(4)))
    dag = CountDAG()
    assert count_value(dag.emit(dag.read(expr)), None) == 81


def test_distinct_joins_of_two_growing_count_prefixes_do_not_rescan():
    from tensor_engine.graph import CountDAG, count_value
    visits = []

    class Edges(tuple):
        def __iter__(self):
            visits.append(self)
            return super().__iter__()

    dag = CountDAG()
    left, right, step = map(dag.read, [2, 3, 1])
    memo = {}
    for i in range(64):
        left = dag.join(Edges((left, step)))
        right = dag.join(Edges((right, step)))
        root = dag.join(Edges((left, right)))
        assert count_value(dag.emit(root), None, _memo=memo) == 5 + 2 * (i + 1)
    assert len(visits) <= 6 * 64


def test_repeated_key_count_stays_exact_without_expanding_the_size_wire():
    from tensor_engine.graph import CountDAG, count_value, count_tree
    expr = ("input", "source", 1)
    for _ in range(20):
        expr = ("mul", expr, expr)
    dag = CountDAG()
    count = dag.emit(dag.read(expr))
    assert count_value(count, lambda _: 1) == 1
    assert not count_tree(count)


def test_shared_key_expression_has_a_bounded_graph_content_key():
    from tensor_engine.primitives.base import key_position_count
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    expr = ("input", "k", 1)
    for _ in range(14):
        expr = ("mul", expr, expr)
    scores = g.contract(q, k, d, "scores", key_count=expr)
    assert g.executed() is g
    assert g.canonical_classes() == [[[scores.producer]]]
    assert len(repr(key_position_count(scores.producer))) < 100 * 14


def test_remapped_count_hash_agrees_with_its_tuple():
    from tensor_engine.primitives.base import key_position_count
    g = Graph()
    d = g.dim("d", base_size=2, width=1)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    g.contract(q, k, d, "scores", key_count=("add", ("mul", 2, d), 1))
    moved = g.along({"width": Fraction(2)})
    count = key_position_count(moved.tensors["scores"].producer)
    key = ("add", ("mul", 2, moved.dims["d"]), 1)
    assert count == key
    assert {count: "same"}[key] == "same"


def test_joined_visibility_needs_the_lengths_of_each_window():
    from tensor_engine.primitives.keymask import Visibility
    from tensor_engine.primitives.softmax import visible_rows
    left = Visibility("window", count=2)
    right = Visibility("window", count=2)
    expected = torch.cat([torch.from_numpy(part.mask(2, n)) for part, n in ((left, 1), (right, 3))], 1)
    assert expected[1].sum() == 3
    with pytest.raises(DerivationError, match="constituent"):
        visible_rows(Visibility.join([left, right]), 2, 4)


def test_selected_moment_refuses_member_copies():
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    n, d = g.dim("members", base_size=2), g.dim("d", base_size=1)
    scores = g.input("scores", n, encoding="dense")
    source = g.input("source", d, encoding="dense")
    values = g.expand(source, (n, d), "copies", new=(0,))
    m, feature = t.features((n, d))
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", x, t.Sel(x.labels, x, m, 2))
    out = t.ein((t.B, t.P, feature), ratio(w, (m,)), t.Input((*x.labels, feature), 1))
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size)
    data = torch.tensor([[[1.]], [[-1.]]], dtype=DT)
    op = Op("", (scores, values), values)
    xs = [torch.ones(2, 1, 2, dtype=DT), data.unsqueeze(-1).expand(2, 1, 2, 1)]
    torch.testing.assert_close(interpret(t.Defn(out), op, xs, None, ctx), data)
    with pytest.raises(DerivationError, match="distinct"):
        laws.evaluate(out, op, [laws.opaque((1., 0.))] * 2, ctx)


def test_member_join_with_shared_blocks_is_not_uncorrelated():
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    n, half, d = (g.dim(name, base_size=size) for name, size in (("n", 4), ("half", 2), ("d", 1)))
    scores = g.input("scores", n, encoding="dense")
    block = g.input("block", (half, d), encoding="dense")
    values = g.concat([block, block], (n, d), "copies")
    m, feature = t.features((n, d))
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", x, t.Sel(x.labels, x, m, 4))
    out = t.ein((t.B, t.P, feature), ratio(w, (m,)), t.Input((*x.labels, feature), 1))
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size, notes={})
    pairs = torch.cartesian_prod(*[torch.tensor([-1., 1.], dtype=DT)] * 2)
    op = Op("", (scores, values), values)
    xs = [torch.ones(4, 1, 4, dtype=DT), pairs.repeat(1, 2).reshape(4, 1, 4, 1)]
    torch.testing.assert_close(interpret(t.Defn(out), op, xs, None, ctx).flatten(), pairs.mean(1))
    with pytest.raises(DerivationError, match="distinct"):
        laws.evaluate(out, op, [laws.opaque((1., 0.))] * 2, ctx)


def test_shared_key_expression_declines_tree_only_read_evidence():
    from tensor_engine import index_maps as im
    from tensor_engine.graph import CountDAG
    expr = ("input", "source", 1)
    for _ in range(12):
        expr = ("mul", expr, expr)
    dag = CountDAG()
    count = dag.emit(dag.read(expr))
    assert len(im._Encoder().expr(im._Bound(count))) < 100
    assert im._seed(im._Bound(count), 1) == (im.TOP, ())


def test_selected_source_support_shares_upstream_work(monkeypatch):
    from tensor_engine.defn import laws
    from tensor_engine.primitives import base
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    outputs = []
    for i in range(32):
        x = g.act(x, "tanh", f"prefix{i}")
        outputs.append(x)
    visits = []
    original = base._upstream

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        visits.extend(result)
        return result

    monkeypatch.setattr(base, "_upstream", counted)
    ctx = SimpleNamespace(notes={})
    for out in outputs:
        assert laws._member_sources(out, ctx).data == {g.tensors["x"].source}
    assert len(visits) <= 2 * len(outputs)


def test_selected_members_do_not_gain_independence_on_regrouping():
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    n, half, copies, d = (g.dim(name, base_size=size) for name, size in (
        ("n", 4), ("half", 2), ("copies", 2), ("d", 1)))
    scores = g.input("scores", n, encoding="dense")
    block = g.input("block", (half, d), encoding="dense")
    expanded = g.expand(block, (copies, half, d), "shared", new=(0,))
    values = g.reshape(expanded, (n, d), "merged")
    m, feature = t.features((n, d))
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", x, t.Sel(x.labels, x, m, 4))
    out = t.ein((t.B, t.P, feature), ratio(w, (m,)), t.Input((*x.labels, feature), 1))
    with pytest.raises(DerivationError, match="distinct"):
        laws.evaluate(out, Op("", (scores, values), values), [laws.opaque((1., 0.))] * 2,
                      SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size, notes={}))


def test_unrecorded_stream_writes_cannot_be_separated():
    from tensor_engine import Mono
    from tensor_engine.defn import laws
    g = Graph()
    n, f = g.dim("n", base_size=4), g.dim("f", base_size=2)
    s = g.input("s", n, encoding="dense")
    stream = g.stream(s, "stream", Mono.of(depth=1))
    v = g.input("v", (n, f), encoding="dense")
    ctx = SimpleNamespace(notes={})
    assert laws._separate_members(s, v, n, ctx)
    assert not laws._separate_members(stream, v, n, ctx)


def test_growing_draw_support_has_bounded_evidence(monkeypatch):
    from tensor_engine.defn import laws, evidence
    g = Graph()
    n, d = g.dim("n", base_size=4), g.dim("d", base_size=2)
    x = g.input("scores", n, encoding="dense")
    v = g.input("values", (n, d), encoding="dense")
    ctx = SimpleNamespace(notes={})
    sizes = []
    original = evidence.supports

    def counted(*groups):
        sizes.append(sum(map(len, groups)))
        return original(*groups)

    monkeypatch.setattr(evidence, "supports", counted)
    for i in range(32):
        x = g.linear(x, n, f"w{i}")
        assert laws._separate_members(x, v, n, ctx)
    assert max(sizes) <= 3


def test_lipschitz_count_reads_shared_dim_once():
    from tensor_engine.lipschitz import key_count
    from tests.plants.refusals_3 import context
    g = Graph()
    d = g.dim("d", base_size=1)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    expr = d
    for _ in range(12):
        expr = ("mul", expr, expr)
    op = g.contract(q, k, d, "scores", key_count=expr).producer
    bound = key_count(op, context(size=lambda dim: dim.base_size))
    assert bound.value == 1
    assert bound.scale == f"scores: a key count read from {d}"


@pytest.mark.parametrize("repeat", [True, False])
def test_member_write_needs_the_actual_fresh_parameter_occurrence(repeat):
    from tensor_engine.defn import laws
    g = Graph()
    m, d = g.dim("members", base_size=2), g.dim("width", base_size=1)
    scores = g.input("scores", m, encoding="dense")
    source = g.input("source", d, encoding="dense")
    latent = g.linear(source, d, "latent")
    if repeat:
        x = g.expand(latent, (m, d), "copies", new=(0,))
        values = g.linear(x, m, "values", over=d)
    else:
        values = g.linear(latent, (m, d), "values")
        values.producer.param.init_law = "const"
        values.producer.param.init_constant = 1.
    ctx = SimpleNamespace(notes={})
    assert not laws._separate_members(scores, values, m, ctx)


def test_selected_energy_is_not_a_joint_position_gram():
    from tensor_engine.defn import laws
    g = Graph()
    m, f = g.dim("members", base_size=2), g.dim("feature", base_size=2)
    score = t.Input((t.B, t.P, t.feature(m)), 0)
    v = t.Input((*score.labels, t.feature(f)), 1)
    mass = t.co("mul", t.Sel(score.labels, score, score.labels[-1], 1), score)
    out = t.ein((t.B, t.P, t.feature(f)), ratio(mass, score.labels[-1:]), v)
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size)
    # Independent winning indices; member values are shared between the two positions.
    winners = torch.cartesian_prod(torch.arange(2), torch.arange(2))
    scores = torch.nn.functional.one_hot(winners, 2).to(DT)
    members = torch.eye(2, dtype=DT).reshape(1, 1, 2, 2).expand(4, 2, 2, 2)
    op = _selection_op(t.feature(m), t.feature(f))
    y = interpret(t.Defn(out), op, [scores, members], None, ctx)
    assert (y[:, 0] * y[:, 1]).sum(1).mean() == .5
    with pytest.raises(DerivationError, match="joint selection"):
        laws.evaluate(out, op, [laws.opaque((1., 0.)), laws.opaque((1., 1.))], ctx)


def test_position_extent_count_dag_survives_broadcast():
    from tensor_engine.graph import count_value
    from tensor_engine.index_maps import extents
    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding="dense")
    for i in range(12):
        x = g.concat([x, x], (d,), f"joined{i}", along="positions")
    out = g.add(x, x, "doubled")
    size = extents(g)[out].axis
    assert count_value(size, lambda _: 3) == 3 * 2**12
    assert len(repr(size)) < 1000


def test_selected_values_cannot_condition_on_the_ranking_input():
    from tensor_engine.defn import laws
    g = Graph()
    d, m, f = g.dim("d", base_size=2), g.dim("m", base_size=2), g.dim("f", base_size=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.reshape(x, (m,), "same"), "sigmoid", "scores")
    values = g.grouped(x, m, f, "members")
    # Selection on one input changes the conditional value mean at shared weights.
    assert not laws._separate_members(scores, values, m, SimpleNamespace(notes={}))


def test_positive_rms_does_not_certify_selected_mass():
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    n, d = g.dim("n", base_size=2), g.dim("d", base_size=1)
    scores = g.act(g.input("raw", n, encoding="dense"), "relu", "scores")
    values = g.input("v", (n, d), encoding="dense")
    m, f = t.features((n, d))
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", x, t.Sel(x.labels, x, m, 2))
    out = t.ein((t.B, t.P, f), ratio(w, (m,)), t.Input((*x.labels, f), 1))
    op = Op("", (scores, values), values)
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size, notes={})
    zs = torch.cartesian_prod(*[torch.tensor([-1., 1.], dtype=DT)] * 2)
    xs = [zs.relu()[:, None], torch.ones(4, 1, 2, 1, dtype=DT)]
    assert interpret(t.Defn(out), op, xs, None, ctx).isnan().sum() == 1
    with pytest.raises(DerivationError, match="normalization"):
        laws.evaluate(out, op, [laws.opaque((xs[0].square().mean().sqrt().item(), 0.)),
                                 laws.opaque((1., 0.))], ctx)


def test_raw_count_sharing_and_growing_position_broadcasts(monkeypatch):
    from tensor_engine import index_maps as im
    from tensor_engine.graph import count_tree
    prefix = ("input", "source", 1)
    for _ in range(14):
        prefix = ("mul", prefix, prefix)
    assert not count_tree(prefix)
    original, sizes = im._Encoder.expr, []

    def counted(self, expr):
        result = original(self, expr)
        sizes.append(len(result))
        return result

    monkeypatch.setattr(im._Encoder, "expr", counted)
    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding="dense")
    piece = g.input("piece", d, encoding="dense")
    for i in range(24):
        x = g.concat([x, piece], (d,), f"join{i}", along="positions")
        x = g.add(x, x, f"same{i}")
    assert im.extents(g)[x].axis is not None
    assert sum(sizes) < 100 * 24


def test_representable_floor_and_nonnegative_scores_have_a_normalization_law():
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    n, d = g.dim("members", base_size=2), g.dim("d", base_size=2)
    scores = g.act(g.input("raw", n, encoding="dense"), "sigmoid", "scores")
    values = g.input("values", (n, d), encoding="dense")
    m, f = t.features((n, d))
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", x, t.Sel(x.labels, x, m, 2))
    den = t.co("add", t.red("sum", (m,), w), t.Const((), .5))
    out = t.ein((t.B, t.P, f), t.co("div", w, den), t.Input((*x.labels, f), 1))
    op = Op("", (scores, values), values)
    ctx = SimpleNamespace(dtype=DT, size=lambda dim: dim.base_size, notes={})
    xs = [torch.zeros(1, 1, 2, dtype=DT).sigmoid(), torch.eye(2, dtype=DT)[None, None]]
    predicted = laws.evaluate(out, op, [laws.opaque((x.square().mean().sqrt().item(), 0.)) for x in xs], ctx)
    executed = interpret(t.Defn(out), op, xs, None, ctx)
    assert predicted.rms == pytest.approx(executed.square().mean().sqrt().item())


def test_selected_denominator_uses_the_execution_dtype():
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    n, d = g.dim("members", base_size=2), g.dim("d", base_size=2)
    s = g.act(g.input("raw", n, encoding="dense"), "relu", "scores")
    v = g.input("values", (n, d), encoding="dense")
    m, f = t.features((n, d))
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", x, t.Sel(x.labels, x, m, 2))
    den = t.co("add", t.red("sum", (m,), w), t.Const((), 1e-50))
    out = t.ein((t.B, t.P, f), t.co("div", w, den), t.Input((*x.labels, f), 1))
    op = Op("", (s, v), v)
    ctx = SimpleNamespace(dtype=torch.float32, size=lambda dim: dim.base_size, notes={})
    xs = [torch.tensor([[[0., 0.]], [[1., 1.]]]), torch.ones(2, 1, 2, 2)]
    assert interpret(t.Defn(out), op, xs, None, ctx)[0].isnan().all()
    with pytest.raises(DerivationError, match="normalization"):
        laws.evaluate(out, op, [laws.opaque((1., 0.))] * 2, ctx)


def test_raw_label_dag_is_interned_before_valued_wire_hashing():
    from tensor_engine.defn import reads
    visits = []

    class Size(int):
        def __hash__(self):
            visits.append(self)
            return super().__hash__()

    op, x, _ = inputs()
    extent = ("mul", Size(1), 1)
    for _ in range(12):
        extent = ("mul", extent, extent)
    labels = (*x.labels[:-1], t.feature(x.labels[-1].dim, extent=extent))
    value = t.Input(labels, 0)
    wire, _ = reads.valued(op, t.Defn(t.co("add", value, value)))
    assert len(wire) < 500 and len(visits) < 100


def test_read_transfers_bound_the_size_of_growing_position_wires(monkeypatch):
    from tensor_engine import index_maps as im
    from tensor_engine.counts import MAX_COUNT_TERMS
    actual, sizes = im._Encoder.expr, []

    def counted(self, expr):
        result = actual(self, expr)
        sizes.append(len(result.split()))
        return result

    monkeypatch.setattr(im._Encoder, "expr", counted)
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    y = g.input("y", d, encoding="dense")
    for i in range(MAX_COUNT_TERMS + 5):
        x = g.concat([x, y], (d,), f"j{i}", along="positions")
    g.return_inputs.append(x)
    im.reads(g, frozenset())
    assert sizes and max(sizes) <= 3 * MAX_COUNT_TERMS


def test_selected_normalization_must_have_a_finite_execution_bound():
    from tensor_engine.defn import laws
    from tensor_engine.graph import Op
    g = Graph()
    n, d = g.dim("members", base_size=2), g.dim("d", base_size=1)
    scores = g.act(g.input("raw", n, encoding="dense"), "relu", "scores")
    values = g.input("values", (n, d), encoding="dense")
    m, f = t.features((n, d))
    x = t.Input((t.B, t.P, m), 0)
    w = t.co("mul", x, t.Sel(x.labels, x, m, 2))
    den = t.co("add", t.red("sum", (m,), w), t.Const((), 1.))
    out = t.ein((t.B, t.P, f), t.co("div", w, den), t.Input((*x.labels, f), 1))
    op = Op("", (scores, values), values)
    ctx = SimpleNamespace(dtype=torch.float16, size=lambda dim: dim.base_size, notes={})
    xs = [torch.full((1, 1, 2), 40000., dtype=ctx.dtype), torch.ones(1, 1, 2, 1, dtype=ctx.dtype)]
    assert interpret(t.Defn(out), op, xs, None, ctx).item() == 0.
    with pytest.raises(DerivationError, match="normalization"):
        laws.evaluate(out, op, [laws.opaque((40000., 0.)), laws.opaque((1., 0.))], ctx)


def test_separately_constructed_equal_label_extents_compare_once_per_node():
    calls = []

    class Size(int):
        __hash__ = int.__hash__

        def __eq__(self, other):
            calls.append(other)
            return super().__eq__(other)

    def label(value):
        extent = ("mul", Size(value), 1)
        for _ in range(16):
            extent = ("mul", extent, extent)
        return t.Label("key", t.KEY, extent=extent)

    a, b, c = label(1), label(1), label(2)
    assert a == b and a != c and {a: 1}[b] == 1
    assert len(calls) <= 6


def test_replacing_a_prediction_context_revalidates_the_physical_row():
    from dataclasses import replace
    from tensor_engine.primitives import of
    from tests.plants.refusals_3 import context
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    a = g.contract(q, k, d, "scores", key_count=2)
    op = g.softmax(a, "p", mask="none", key_count=2).producer
    extent = ("add", ("input", "k", 1), 0)
    ctx = context(seq_len=2, position_axis=lambda x: extent, position_extents={("k", 1): (2, g.counts.seq)})
    of(op).predict(op, [(1., 0.)], ctx)
    changed = replace(ctx, position_extents={("k", 1): (1, g.counts.seq)})
    with pytest.raises(DerivationError, match="key extent"):
        of(op).predict(op, [(1., 0.)], changed)


def _full_support_route():
    g = Graph()
    m, d = g.dim("members", base_size=3), g.dim("d", base_size=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, m, "router"), "sigmoid", "scores")
    values = g.linear(x, (m, d), "members_out")
    return g, g.route(scores, values, m, m, "all", normalize=True)


def test_unit_inputs_do_not_declare_the_score_rms_at_its_ceiling():
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.torch_model import GraphModel, Shape
    g, routed = _full_support_route()
    g.loss(g.linear(routed, g.dims["members"], "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    shape = Shape({name: dim.base_size for name, dim in g.dims.items()}, {}, {})
    model = GraphModel(g, d, parameterize(d, ADAM), shape)
    with pytest.raises(DerivationError, match="distinct score and member-value ports"):
        model.predicted_rms(1, unit_inputs=True)


def test_full_support_at_the_declared_rms_ceiling_uses_fixed_weights(monkeypatch):
    from tensor_engine.defn import laws
    from tensor_engine.primitives import of
    from tests.plants.refusals_3 import context
    _, routed = _full_support_route()
    op = routed.producer
    ctx = context(size=lambda dim: dim.base_size, dtype=DT)
    signs = torch.cartesian_prod(*[torch.tensor([-1., 1.], dtype=DT)] * 3)
    s = torch.full_like(signs, 100.).sigmoid()
    executed = of(op).run(op, [s[:, None], signs[:, None, :, None]], None, ctx)
    moments = [(1., 0.)] * 2
    with pytest.raises(DerivationError, match="distinct"):
        of(op).predict(op, moments, ctx)
    ctx.declared_moments = True
    rms, _ = of(op).predict(op, moments, ctx)
    assert rms == pytest.approx(executed.square().mean().sqrt().item())
    with pytest.raises(DerivationError, match="distinct"):
        of(op).predict(op, [(.5, 0.), (1., 0.)], ctx)
    # A propagated estimate at the ceiling isn't an exact declaration.
    ctx.moments = {t: laws.opaque((1., 0.)) for t in op.inputs}
    with pytest.raises(DerivationError, match="distinct"):
        of(op).predict(op, moments, ctx)
    ctx.moments = None
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError):
        of(op).predict(op, moments, ctx)


def test_local_attention_uses_the_mapped_positions_without_an_axis_callback():
    from tensor_engine.primitives import of
    from tests.plants.refusals_3 import context
    g = Graph()
    d = g.dim("d", base_size=2)
    q, x = (g.input(name, d, encoding="dense") for name in ("q", "x"))
    k = g.concat([x, x], (d,), "keys", along="positions")
    ctx = context(seq_len=2)
    for count in (4, 2):
        a = g.contract(q, k, d, f"pairs{count}", key_count=count)
        op = g.softmax(a, f"p{count}", mask="none", key_count=count).producer
        if count == 4:
            of(op).predict(op, [(1., 0.)], ctx)
            assert ctx.notes[op.output][1].key_counts == (4, 4)
        else:
            with pytest.raises(DerivationError, match="key extent"):
                of(op).predict(op, [(1., 0.)], ctx)


def test_raw_feature_row_binds_the_executed_axis_not_the_query_length():
    from tensor_engine.primitives import of
    from tests.plants.refusals_3 import context
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    ctx = context(size=lambda dim: dim.base_size, seq_len=2)
    op = g.softmax(x, "p", mask="none", key_count=3).producer
    probs = of(op).run(op, [torch.zeros(1, 2, 3)], None, ctx)
    torch.testing.assert_close(probs, torch.full_like(probs, 1 / 3))
    of(op).predict(op, [(1., 0.)], ctx)
    assert ctx.notes[op.output][1].key_counts == (3, 3)
    wrong = g.softmax(x, "wrong", mask="none", key_count=2).producer
    with pytest.raises(DerivationError, match="key extent"):
        of(wrong).predict(wrong, [(1., 0.)], ctx)


def test_selection_rejects_contradictory_recorded_extents():
    from tensor_engine.primitives import of
    from tests.plants.refusals_3 import context
    g = Graph()
    m, d = g.dim("members", base_size=2), g.dim("feature", base_size=1)
    scores = g.input("scores", m, encoding="dense")
    values = g.input("values", (m, d), encoding="dense")
    g.counts.position_extents.update({("scores", 1): (2, g.counts.seq), ("values", 1): (1, g.counts.seq)})
    op = g.route(scores, values, m, m, "route", normalize=False).producer
    ctx = context(size=lambda dim: dim.base_size, seq_len=2, position_extents=g.counts.position_extents)
    xs = [torch.ones(1, 2, 2), torch.ones(1, 1, 2, 1)]
    with pytest.raises(RuntimeError):
        of(op).run(op, xs, None, ctx)
    with pytest.raises(DerivationError, match="position"):
        of(op).predict(op, [(1., 0.)] * 2, ctx)
    with pytest.raises(DerivationError, match="position"):
        g.define(t.Defn(of(op).defn(op).out), [scores, values], "expanded")


def test_row_zero_requires_defined_operands():
    op, x, data = inputs()
    zero = t.Const((), 0.)
    for bad in (t.co("div", t.Const((), 1.), zero), t.co("log", t.Const((), -1.)),
                t.co("sqrt", t.Const((), -1.)), t.co("rsqrt", zero)):
        out = t.co("mul", zero, t.co("add", x, bad))
        definition = t.Defn(out)
        assert interpret(definition, op, [data], None, CTX).isnan().all()
        fact = core.row_facts(op, definition).get(out)
        assert fact is None or (fact.lo is fact.hi is None and not fact.nonnegative)


def test_interpreted_counts_share_broadcast_and_round_on_deep_dags():
    from tensor_engine.graph import count_value
    calls = []

    def runtime_size(name, axis):
        calls.append((name, axis))
        return 2

    count = ("round", ("input", "source", 1), Fraction(1, 2))
    for _ in range(12):
        count = ("broadcast", count, count)
    for _ in range(600):
        count = ("add", count, 1)
    label = t.Label("copies", t.POSITION)
    value = t.move((label,), t.Bc(label, count), t.Const((), 3.))
    ctx = SimpleNamespace(dtype=DT, runtime_size=runtime_size)
    actual = interpret(t.Defn(value), None, [], None, ctx)
    torch.testing.assert_close(actual, torch.full((601,), 3., dtype=DT))
    assert calls == [("source", 1)]
    depth = 1
    for _ in range(600):
        depth = ("add", depth, 1)
    assert count_value(depth, None) == 601


def test_real_row_facts_refuse_complex_storage():
    from tensor_engine.graph import Op, Tensor
    value = torch.tensor(1j)
    buf = t.Buf((), value=lambda ctx: value, recorded=value)
    op = Op("", (), Tensor("product", ()))
    square = t.Defn(t.co("sq", buf))
    assert interpret(square, op, [], None, CTX).item() == -1
    assert not core.row_facts(op, square)
    assert not core.row_facts(op, t.Defn(t.Const((), [1j])))


def test_current_shape_rechecks_equated_key_sources():
    from tensor_engine.primitives import of
    from tests.plants.refusals_3 import context
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    g.counts.position_extents.update({(x.name, 1): (2, g.counts.seq) for x in (q, k)})
    scores = g.contract(q, k, d, "scores", key_count=2)
    op = g.softmax(scores, "weights", mask="none", key_count=2).producer
    ctx = context(seq_len=2, position_extents=g.counts.position_extents.copy())
    of(op).predict(op, [(1., 0.)], ctx)
    ctx.position_extents["k", 1] = (4, g.counts.seq)
    with pytest.raises(DerivationError, match="key extent"):
        of(op).predict(op, [(1., 0.)], ctx)


def test_mutating_shape_invalidates_count_results():
    from tensor_engine import Mono
    from tests.plants.refusals_3 import context
    ctx = context(seq_len=2, ratios={"width": 1}, position_extents={("x", 1): (3, Mono.of(width=1))})
    expr = ("add", None, ("input", "x", 1))
    assert ctx.position_count(expr) == 5
    ctx.seq_len = 7
    assert ctx.position_count(expr) == 10
    ctx.ratios["width"] = 2
    assert ctx.position_count(expr) == 13
    ctx.position_extents["x", 1] = (4, Mono.of(width=1))
    assert ctx.position_count(expr) == 15


def test_remapping_deep_and_oversized_counts():
    from tensor_engine.graph import count_value, physical_count, exact_count
    from tensor_engine.primitives.base import key_position_count
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    deep = 1
    for _ in range(300):
        deep = ("add", deep, 1)
    g.contract(q, k, d, "scores", key_count=deep)
    mapped = g.along({})
    assert count_value(key_position_count(mapped.tensors["scores"].producer), None) == 301
    big = 2
    for _ in range(20):
        big = ("mul", big, big)
    expr = physical_count(g, ("mod", big, 3))
    assert exact_count(expr[1]) is None and exact_count(expr) is None


@pytest.mark.parametrize("biased", [False, True])
def test_normalized_selection_keeps_obligations_with_an_external_ranking(monkeypatch, biased):
    from tensor_engine import Assumptions
    from tensor_engine.primitives import of
    g = Graph()
    m, k = (g.dim(name, base_size=base, width=1) for name, base in (("members", 4), ("k", 1)))
    s = g.input("s", m, encoding="dense")
    v = g.input("v", (m, g.dim("d", base_size=1)), encoding="dense")
    op = g.route(s, v, m, k, "out", selection_bias=biased).producer
    assert any("no gradient" in issue for issue in of(op).issues(op, Assumptions()))
    with monkeypatch.context() as refused:
        refused.setattr(core, "row_facts", lambda *args: {})
        with pytest.raises(DerivationError, match="selection"):
            of(op).issues(op, Assumptions())
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match="selection"):
        of(op).issues(op, Assumptions())
    with pytest.raises(DerivationError, match="selection"):
        of(op).upstream_stated(op, None, None)
