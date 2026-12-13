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


def _repeated():
    graph = Graph()
    d = graph.dim("d", base_size=2)
    i, j = t.features((d, d))
    x, y = [graph.input(name, (d, d), encoding="dense") for name in ("x", "y")]
    return graph, (x, y), t.Input((t.B, t.P, i, j), 0)


def test_a_scalar_contraction_has_one_output_but_must_read_the_entire_input_side():
    graph, inputs, a = _repeated()
    w = t.Param(a.labels[2:], (("in_dims", 0), ("in_dims", 1)))
    score = graph.define(t.Defn(t.ein((t.B, t.P), a, w)), inputs, "score")
    assert score.dims == () and score.producer.param.in_dims == inputs[0].dims
    with pytest.raises(DerivationError, match="matrix action"):
        graph.define(t.Defn(t.ein(a.labels[:-1], a, w)), inputs, "partial")


def test_one_scalar_projection_per_member():
    from tensor_engine.primitives import of
    graph, inputs, a = _repeated()
    member = t.feature(graph.dim("members", base_size=3))
    w = t.Param((member, *a.labels[2:]), (("group_dims", 0), ("in_dims", 0), ("in_dims", 1)))
    scores = graph.define(t.Defn(t.ein((t.B, t.P, member), a, w)), inputs, "scores")
    assert scores.dims == (member.dim,) and scores.producer.param.out_dims == ()
    op = scores.producer
    fans = {c.input: c.base for c in of(op).base_counts(op, graph) if c.input.startswith("fan_")}
    assert fans == {"fan_in": 4, "fan_out": 1}


def test_a_row_cannot_swap_two_equal_input_slots(monkeypatch):
    from dataclasses import replace
    from tensor_engine.primitives import of
    graph, (x, _), _ = _repeated()
    op = graph.linear(x, (), "score").producer
    primitive = of(op)
    assert primitive._rules(op) is primitive.rule_set
    out = primitive.defn(op).out
    dot, factor = out.args
    source, w = dot.args
    wrong = replace(dot, args=(source, replace(w, labels=w.labels[::-1])))
    monkeypatch.setattr(primitive, "defn", lambda op: t.Defn(replace(out, args=(wrong, factor))))
    with pytest.raises(DerivationError, match="matrix action"):
        primitive._rules(op)


@pytest.mark.parametrize("op", ["gain", "bias", "lerp", "norm"])
def test_a_repeated_parameter_axis_cannot_move_to_the_last_occurrence(op, monkeypatch):
    from tensor_engine.primitives import of
    graph, inputs, a = _repeated()

    def expression(axis, slots=()):
        w = t.Param((a.labels[axis],), slots)
        if op == "lerp":
            b = t.Input(a.labels, 1)
            return t.co("add", a, t.co("mul", w, t.co("sub", b, a)))
        if op == "norm":
            square = t.red("mean", a.labels[2:], t.co("sq", a))
            return t.co("mul", t.co("mul", a, t.co("rsqrt", t.co("add", square, t.Const((), 1e-5)))), w)
        return t.co("mul" if op == "gain" else "add", a, w)

    with pytest.raises(DerivationError, match="axis occurrences"):
        graph.define(t.Defn(expression(2)), inputs, "wrong")
    assert not graph.params and not graph.ops
    valid = graph.define(t.Defn(expression(3)), inputs, "right").producer
    primitive = of(valid)
    assert primitive._rules(valid) is primitive.rule_set
    wrong = t.Defn(expression(2, (("out_dims", 0),)))
    monkeypatch.setattr(primitive, "defn", lambda _: wrong)
    with pytest.raises(DerivationError, match="theorem's actual labelled arguments"):
        primitive._rules(valid)


def test_the_noise_ratio_must_belong_to_the_executed_draw(monkeypatch):
    from tensor_engine.primitives import of
    graph, (x, _), _ = _repeated()
    fixed = graph.dropout(x, 0.5, "fixed").producer
    scaled = graph.dropout(x, 0.5, "scaled", ratio=Mono.of(width=-1)).producer
    primitive = of(scaled)
    assert primitive._rules(scaled) is primitive.rule_set
    wrong = primitive.defn(fixed)
    monkeypatch.setattr(primitive, "defn", lambda _: wrong)
    with pytest.raises(DerivationError, match="theorem's actual labelled arguments"):
        primitive._rules(scaled)


def test_a_shift_preserves_the_slice_and_the_stored_axis():
    from fractions import Fraction
    g = Graph()
    part, full = g.dim("part", base_size=3), g.dim("full", base_size=6)
    x = g.input("x", part, encoding="dense")
    i, j = t.feature(part), t.feature(full)
    cut = t.Aff(j, i, lo=("round", j, Fraction(-1, 2)), hi=("round", j, 0))
    out = t.co("add", t.Input((t.B, t.P, i), 0), t.move((i,), cut, t.Param((j,))))
    op = g.define(t.Defn(out), [x], "shift").producer
    assert op.param.out_dims == (full,) and op.attrs["param_slice"] == (Fraction(1, 2), 1)


def test_a_shift_binds_the_table_to_the_ordered_query_and_key(monkeypatch):
    g = Graph()
    d, rows = g.dim("d"), g.dim("rows", base_size=2)
    q, k = (g.input(name, d, encoding="dense") for name in ("q", "k"))
    scores = g.contract(q, k, d, "scores")
    key, row = t.Label("key", t.KEY), t.feature(rows)
    table = ((0, -1), (1, 0))
    read = t.pred(("=", row, ("table", table, t.P, key)))
    b = t.ein((t.P, key), read, t.Param((row,)))
    definition = t.Defn(t.co("add", t.Input((t.B, t.P, key), 0), b))
    op = g.define(definition, [scores], "shift").producer
    assert op.param.out_dims == (rows,) and op.attrs["index_table"] == table
    build = g.score_bias
    monkeypatch.setattr(g, "score_bias", lambda x, n, r, index, dims: build(x, n, r, tuple(zip(*index)), dims))
    with pytest.raises(DerivationError, match="labelled axes"):
        g.define(definition, [scores], "transposed")


@pytest.mark.parametrize("root", ["sqrt", "sqrt0"])
def test_clamping_a_shifted_root_cannot_drop_the_shift(root):
    graph, inputs, a = _repeated()
    square = t.red("sum", a.labels[2:], t.co("sq", a))
    length = t.co(root, t.co("add", square, t.Const((), 9.)))
    out = t.co("div", a, t.co("clamp", length, attr=1.))
    with pytest.raises(DerivationError, match="div"):
        graph.define(t.Defn(out), inputs, "shifted")


def test_lowering_preserves_the_physical_axes_not_just_output_dims():
    graph, inputs, a = _repeated()
    i, j = a.labels[2:]
    k = t.feature(graph.dim("k", base_size=3))
    for out in (t.Co((t.B, t.P, j, i), "relu", (a,)),
                t.move((t.B, k, t.P, i, j), t.Bc(k, 3), a)):
        with pytest.raises(DerivationError, match="labelled axes"):
            graph.define(t.Defn(out), inputs, "permuted")
    inputs[0].layout = ("batch", 2, 3, i.dim, j.dim)
    with pytest.raises(DerivationError, match="physical input axis"):
        graph.define(t.Defn(t.red("sum", (t.P,), a)), inputs, "collapsed")


def test_fold_count_is_checked_against_the_stream():
    graph, (x, y), a = _repeated()
    depth = Mono.of(depth=1)
    stream = graph.stream(x, "stream", depth)
    step = t.co("add", a, t.co("mul", t.Input(a.labels, 1), t.Fac()))
    with pytest.raises(DerivationError, match="Fold"):
        graph.define(t.Defn(t.Fold(a.labels, step, a, Mono())), (stream, y), "update")
    result = graph.define(t.Defn(t.Fold(a.labels, step, a, depth)), (stream, y), "update")
    assert result.producer.attrs["depth"] == depth


def test_reverse_scan_is_not_a_forward_prefix():
    from dataclasses import replace
    from tensor_engine.primitives.delta_rule import _expression
    graph = Graph()
    dk, dv = [graph.dim(key, base_size=1) for key in ("dk", "dv")]
    inputs = [graph.input(key, d, encoding="dense") for key, d in zip("qkv", (dk, dk, dv))]
    rec = _expression(("q", "k", "v"), False, False, dk=t.feature(dk), dv=t.feature(dv), memory=Mono())
    with pytest.raises(DerivationError, match="transition"):
        graph.define(t.Defn(replace(rec, reverse=True)), inputs, "backwards")
    assert graph.define(t.Defn(rec), inputs, "forward").dims == (dv,)


def test_an_erased_transfer_cannot_be_bound():
    from dataclasses import replace
    from tensor_engine.defn.rules import read
    graph, inputs, a = _repeated()
    circuit = read(t.co("relu", t.co("add", a, t.Const((), 1.))))
    with pytest.raises(DerivationError, match="transfer"):
        replace(circuit, transfer=None).bind(graph, inputs, "out")
    assert not graph.ops and "y_0" not in graph.tensors


def test_builtin_rule_is_instantiated_on_the_actual_expression(monkeypatch):
    from tensor_engine.primitives import of
    graph, (x, y), a = _repeated()
    op = graph.add(x, y, "sum").producer
    primitive = of(op)
    assert primitive._rules(op) is primitive.rule_set
    changed = t.Defn(t.co("mul", a, t.Input(a.labels, 1)))
    monkeypatch.setattr(primitive, "defn", lambda op: changed)
    with pytest.raises(DerivationError, match="registered instruction"):
        primitive._rules(op)


def test_a_scan_cannot_borrow_a_different_transition_in_the_same_family(monkeypatch):
    from tensor_engine.primitives import of
    graph, (q, v), _ = _repeated()
    erased = graph.delta_rule(q, q, v, None, None, "erase").producer
    kept = graph.delta_rule(q, q, v, None, None, "keep", erase=False).producer
    primitive = of(erased)
    assert primitive._rules(erased) is primitive.rule_set
    changed = primitive.defn(kept)
    monkeypatch.setattr(primitive, "defn", lambda op: changed)
    with pytest.raises(DerivationError, match="theorem's actual labelled arguments"):
        primitive._rules(erased)


def test_reductions_bind_occurrences_even_when_their_dims_are_identical():
    graph, inputs, a = _repeated()
    for axis in (2, 3):
        over = (a.labels[axis],)
        good = t.red("sum", over, a, axes=(axis,))
        bad = t.red("sum", over, a, axes=(5 - axis,))
        with pytest.raises(DerivationError, match="labelled axes"):
            graph.define(t.Defn(bad), inputs, "wrong")
        y = graph.define(t.Defn(good), inputs, f"sum{axis}")
        assert y.producer.attrs["reduce_axes"] == (axis,)


def test_a_flat_tap_keeps_the_storage_order_of_its_spatial_axes():
    from dataclasses import replace
    graph = Graph()
    d, k = graph.dim("d", base_size=2), graph.dim("taps", base_size=9)
    i, j, tap = t.feature(d), t.feature(d, "/out"), t.feature(k)
    x = graph.input("image", d, encoding="dense")
    x.layout = ("batch", d, 4, 5)
    a = t.Input((t.B, i, *t.positions(2)), 0)
    patch = t.patches(a, tap, dict(kernel_size=(3, 3), padding=(1, 1)))
    w = t.Param((j, i, tap))

    def apply(p):
        return graph.define(t.Defn(t.ein((t.B, j, *a.labels[2:]), p, w)), [x], "convolved")

    with pytest.raises(DerivationError):
        apply(replace(patch, ix=replace(patch.ix, axes=patch.ix.axes[::-1])))
    assert apply(patch).physical_layout == x.layout


def test_a_selection_contracts_the_executed_member_axis(monkeypatch):
    from tensor_engine.primitives import of
    graph, (values, _), v = _repeated()
    i, j = v.labels[2:]
    scores = graph.input("scores", i.dim, encoding="dense")

    def selection(member, other):
        s = t.Input((t.B, t.P, member), 0)
        chosen = t.co("mul", s, t.Sel(s.labels, s, member, t.ScaledCount(Mono(), 1)))
        total = t.ein((t.B, t.P, other), chosen, t.Input(v.labels, 1))
        return t.Defn(t.co("mul", total, t.co("mul", t.Const((), 1.), t.Fac())))

    op = graph.define(selection(i, j), (scores, values), "routed").producer
    primitive = of(op)
    monkeypatch.setattr(primitive, "defn", lambda op: selection(j, i))
    with pytest.raises(DerivationError):
        primitive._rules(op)


@pytest.mark.parametrize("operation,c,base", [("mul", -1., -1.), ("div", 4., .25)])
def test_a_fixed_factor_is_checked_before_it_can_replace_a_literal(monkeypatch, operation, c, base):
    graph, inputs, a = _repeated()
    out = t.Defn(t.co(operation, a, t.Const((), c)))
    y = graph.define(out, inputs, "scaled")
    assert y.producer.factor == Mono() and y.producer.attrs["base_factor"] == base
    scale = graph.scale

    def different(x, factor, name, base_factor):
        return scale(x, factor, name, base_factor=2 * base_factor)

    monkeypatch.setattr(graph, "scale", different)
    with pytest.raises(DerivationError, match="labelled axes"):
        graph.define(out, inputs, "doubled")


def test_a_mean_keeps_its_count_divisor(monkeypatch):
    graph = Graph()
    d = graph.dim("n", width=1, base_size=3)
    x = graph.input("x", d, encoding="dense")
    i = t.feature(d)
    out = t.Defn(t.red("mean", (i,), t.Input((t.B, t.P, i), 0)))
    y = graph.define(out, [x], "mean")
    assert y.producer.factor == -d.size
    reduce = graph.feature_reduce

    def unscaled(*args, **kwargs):
        y = reduce(*args, **kwargs)
        y.producer.attrs["factor"] = Mono()
        return y

    monkeypatch.setattr(graph, "feature_reduce", unscaled)
    with pytest.raises(DerivationError, match="labelled axes"):
        graph.define(out, [x], "wrong")


def test_a_softmax_row_must_have_its_own_denominator():
    from dataclasses import replace
    graph, inputs, a = _repeated()
    axis = a.labels[-1]
    row = t.softmax(a, axis)
    other = t.softmax(t.Input(a.labels, 1), axis)
    wrong = replace(row, args=(row.args[0], other.args[1]))
    with pytest.raises(DerivationError, match="div"):
        graph.define(t.Defn(wrong), inputs, "wrong")
    assert graph.define(t.Defn(row), inputs, "weights").dims == inputs[0].dims


def test_a_reduction_factor_is_not_an_arbitrary_count_callback(monkeypatch):
    from dataclasses import replace
    from tensor_engine.primitives import of
    graph, (x, _), a = _repeated()
    y = graph.define(t.Defn(t.red("mean", a.labels[-1:], a)), (x,), "mean")
    primitive, op = of(y.producer), y.producer
    assert primitive._rules(op) is primitive.rule_set
    out = primitive.defn(op).out
    changed = replace(out, args=(out.args[0], t.Const((), lambda ctx: 1.)))
    monkeypatch.setattr(primitive, "defn", lambda op: t.Defn(changed))
    with pytest.raises(DerivationError):
        primitive._rules(op)


def test_a_scaled_reduction_binds_the_requested_factor(monkeypatch):
    graph = Graph()
    d = graph.dim("n", width=1, base_size=3)
    x = graph.input("x", d, encoding="dense")
    i = t.feature(d)
    a = t.Input((t.B, t.P, i), 0)
    total = t.red("sum", (i,), t.co("relu", a))
    ratio = t.Const((), t.CountRatio(d.size, (d,)))
    out = t.Defn(t.co("mul", t.co("mul", total, t.Fac()), ratio))
    assert graph.define(out, [x], "mean", factor=-d.size).producer.factor == -d.size

    scale = graph.scale
    monkeypatch.setattr(graph, "scale", lambda x, k, name: scale(x, Mono(), name))
    with pytest.raises(DerivationError, match="labelled axes"):
        graph.define(t.Defn(t.co("mul", a, t.Fac())), [x], "fixed", factor=-d.size)


def test_premises_are_instantiated_on_the_same_checked_axes_as_the_rule(monkeypatch):
    from dataclasses import replace
    from tensor_engine.primitives import of
    graph, (x, y), _ = _repeated()
    z = graph.mix(x, y, x.dims[0], "mix")
    p, op = of(z.producer), z.producer
    assert p.own_stated(op)
    out = p.defn(op).out
    contraction, factor = out.args
    w, v = contraction.args
    swapped = replace(v, labels=(*v.labels[:-2], v.labels[-1], v.labels[-2]))
    wrong = replace(out, args=(replace(contraction, args=(w, swapped)), factor))
    monkeypatch.setattr(p, "defn", lambda op: t.Defn(wrong))
    with pytest.raises(DerivationError):
        p.own_stated(op)
    with pytest.raises(DerivationError):
        p.post_solve_premises(op, None, {})


def test_an_extra_slot_must_share_the_normalizing_shift(monkeypatch):
    from dataclasses import replace
    from tensor_engine.primitives import of
    graph = Graph()
    d = graph.dim("h", base_size=3)
    x = graph.input("scores", d, encoding="dense")
    op = graph.sink_softmax(x, "weights").producer
    p = of(op)
    assert p.own_stated(op)
    out = p.defn(op).out
    numerator, total = out.args
    denominator, extra = total.args
    wrong = replace(out, args=(numerator, replace(total, args=(denominator, replace(extra, args=(numerator,))))))
    monkeypatch.setattr(p, "defn", lambda op: t.Defn(wrong))
    with pytest.raises(DerivationError):
        p.own_stated(op)


def test_a_ray_does_not_discharge_the_global_selection_boundary():
    from fractions import Fraction
    from tensor_engine.primitives import of
    graph = Graph()
    d = graph.dim("d", width=1)
    n = graph.dim("n", base_size=2, members=1)
    s = graph.input("scores", n, encoding="dense")
    v = graph.input("values", (n, d), encoding="dense")
    graph.route(s, v, n, Mono(), "mix", top_base_size=2)
    op = graph.along({"width": Fraction(1)}).tensors["mix"].producer
    assert "route margin" in {item.name for item in of(op).stated(op)}
    op = graph.tensors["mix"].producer
    op.attrs["selects_all"] = True
    with pytest.raises(DerivationError, match="theorem's actual labelled arguments"):
        of(op)._rules(op)


def test_an_id_window_must_not_erase_a_growing_fan():
    from tensor_engine.primitives import of
    graph = Graph()
    x = graph.input("tokens", graph.dim("vocab", base_size=4))
    hidden = graph.dim("hidden", width=1)
    fixed = graph.conv(x, hidden, graph.dim("k", base_size=3), "fixed").producer
    assert of(fixed)._rules(fixed) is of(fixed).rule_set
    growing = graph.conv(x, hidden, graph.dim("taps", length=1), "growing").producer
    with pytest.raises(DerivationError, match="theorem's actual labelled arguments"):
        of(growing)._rules(growing)


def test_a_join_preserves_its_new_feature_and_sums_the_peers_cotangent():
    from tensor_engine import derive
    from tensor_engine.primitives import of
    length = Mono.of(seq=1)
    g = Graph(seq=length, positions=length)
    d, both = g.dim("d", width=1), g.dim("both", width=1)
    x = g.linear(g.input("data", g.dim("in"), encoding="dense"), d, "x")
    first = g.slice(x, (d,), "first", position_index=(1, slice(0, 1)))
    joined = g.concat([x, first], (both,), "joined")
    assert joined.physical_layout == ("batch", length, both)
    g.loss(g.linear(joined, g.dim("out"), "read"), MSE)
    scales = derive(g)
    assert scales.grad["first"] == scales.grad["joined"] + length
    total, = of(joined.producer).accumulations(joined.producer, scales)
    assert not total.forward and total.length == total.gain == length


def test_transport_rechecks_the_producer_without_claiming_its_forward_bound_in_the_adjoint():
    from tensor_engine import Assumptions
    from tensor_engine.claims import COLUMN_SUBSTOCHASTIC_TRANSPORT, SINKHORN_EXECUTED
    from tensor_engine.claims.core import claims_computed, claims_used
    from tensor_engine.primitives import of
    from tensor_engine.primitives.hyper_residual import conformance_graph

    op = conformance_graph(eps=0.1).along({"depth": 1}).tensors["res"].producer
    with claims_computed() as checked, claims_used() as used:
        of(op).backward(op, [Mono()] * len(op.inputs), Mono(), None, Mono(), Assumptions())
    assert SINKHORN_EXECUTED.name in checked
    names = {claim.name for claim in used}
    assert COLUMN_SUBSTOCHASTIC_TRANSPORT.name in names and SINKHORN_EXECUTED.name not in names
    mixing = op.inputs[1].producer
    bound = of(mixing).mixing_bound(mixing, op.attrs["copy_axis"].name, op.attrs["depth"])
    assert set(bound.stated) <= set(of(op).own_stated(op))
    op.attrs["defect"] = None
    with pytest.raises(DerivationError, match="theorem's actual labelled arguments"):
        of(op)._rules(op)
