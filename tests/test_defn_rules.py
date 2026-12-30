"""A new definition composes the same certified rules and refusals as its unfused graph."""
import pytest

from tensor_engine import Graph, Mono
from tensor_engine.defn import term as t
from tensor_engine.errors import DerivationError


def _repeated():
    graph = Graph()
    d = graph.dim("d", base_size=2)
    i, j = t.features((d, d))
    x, y = [graph.input(name, (d, d), encoding="dense") for name in ("x", "y")]
    return graph, (x, y), t.Input((t.B, t.P, i, j), 0)


@pytest.mark.parametrize("op", ["gain", "bias", "lerp", "norm"])
def test_a_repeated_parameter_axis_cannot_move_to_the_last_occurrence(op):
    graph, inputs, a = _repeated()
    w = t.Param((a.labels[2],))
    if op == "lerp":
        b = t.Input(a.labels, 1)
        out = t.co("add", a, t.co("mul", w, t.co("sub", b, a)))
    elif op == "norm":
        square = t.red("mean", a.labels[2:], t.co("sq", a))
        out = t.co("mul", t.co("mul", a, t.co("rsqrt", t.co("add", square, t.Const((), 1e-5)))), w)
    else:
        out = t.co("mul" if op == "gain" else "add", a, w)
    with pytest.raises(DerivationError, match="axis occurrences"):
        graph.define(t.Defn(out), inputs, "wrong")
    assert not graph.params and not graph.ops


@pytest.mark.parametrize("root", ["sqrt", "sqrt0"])
def test_clamping_a_shifted_root_cannot_drop_the_shift(root):
    graph, inputs, a = _repeated()
    square = t.red("sum", a.labels[2:], t.co("sq", a))
    length = t.co(root, t.co("add", square, t.Const((), 9.)))
    out = t.co("div", a, t.co("clamp", length, attr=1.))
    with pytest.raises(DerivationError, match="div"):
        graph.define(t.Defn(out), inputs, "shifted")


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


def test_a_scan_cannot_borrow_a_different_transition_in_the_same_family(monkeypatch):
    from tensor_engine.primitives import of
    graph, (q, v), _ = _repeated()
    erased = graph.delta_rule(q, q, v, None, None, "erase").producer
    kept = graph.delta_rule(q, q, v, None, None, "keep", erase=False).producer
    primitive = of(erased)
    assert primitive._rules(erased) is primitive.rule_set
    changed = primitive.defn(kept)
    monkeypatch.setitem(vars(primitive), "defn", lambda op: changed)
    with pytest.raises(DerivationError, match="theorem's actual labelled arguments"):
        primitive._rules(erased)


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
    monkeypatch.setitem(vars(primitive), "defn", lambda op: selection(j, i))
    with pytest.raises(DerivationError):
        primitive._rules(op)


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
    assert not op.attrs["selects_all"]     # the flip term stays read: its route margin is derived (`rests.DERIVED`)
    op = graph.tensors["mix"].producer
    op.attrs["selects_all"] = True
    with pytest.raises(DerivationError, match="theorem's actual labelled arguments"):
        of(op)._rules(op)



def _deep_residual():
    """The zoo's deep transformer and its first residual."""
    from tests.defn_corpus import corpus, graph
    g = graph(corpus(())["deep"][0])
    return g, next(op for op in g.ops if op.kind == "residual")


def _horizon(op):
    """A fold whose step is its second input, no write on its stream."""
    labels = (t.B, t.P, *t.features(op.output.dims))
    return t.Defn(t.Fold(labels, t.Input(labels, 1), t.Input(labels, 0), op.attrs["depth"]))


def test_a_fold_that_adds_to_its_stream_counts_its_blocks_as_a_sum():
    from tensor_engine.defn import bases, contractions, counts
    from tensor_engine.graph import SUMMED, Dim
    from tensor_engine.primitives import of
    g, op = _deep_residual()
    defn, depth = of(op).defn(op), op.attrs["depth"]
    assert contractions.fold_sum(defn.out) and not contractions.stream_horizon(defn.out)
    assert of(op).count_dims(op) == (Dim(SUMMED, depth),)
    sums = counts.inventory(op, defn, of(op).count_dims(op))
    assert [(s.what, s.length, s.bounded) for _, s in sums] == [("depth", depth, False)]
    (base,) = bases.base_counts(op, g, defn)
    assert (base.input, base.what, base.size) == ("depth", "blocks of stream stream", depth)


def test_a_fold_whose_step_is_no_write_on_its_stream_is_a_stream_horizon(monkeypatch):
    from tensor_engine.defn import contractions
    from tensor_engine.primitives import PRIMITIVES, of
    from tensor_engine.primitives.base import StreamHorizon, growth_sources
    _, op = _deep_residual()
    monkeypatch.setitem(vars(PRIMITIVES["residual"]), "defn", _horizon)
    out = of(op).defn(op).out
    assert contractions.stream_horizon(out) and not contractions.fold_sum(out)
    assert (op, StreamHorizon(op.attrs["depth"])) in list(growth_sources(op.output))


def test_a_fold_of_a_write_reads_as_the_residual():
    """`rules.read` and `Graph.define` build the write's residual op (its branch the fold's second operand, the same
    depth)."""
    from tensor_engine.defn import rules
    from tensor_engine.exponents import ONE
    from tensor_engine.primitives import of
    g, op = _deep_residual()
    out = of(op).defn(op).out
    reading = rules.read(out)
    assert [x.node.index for x in reading.operands] == [0, 1]
    built = reading.build(g, "refolded", ONE, *op.inputs).producer
    assert (built.kind, built.attrs["depth"], built.inputs) == ("residual", op.attrs["depth"], op.inputs)
    defined = g.define(t.Defn(out), op.inputs, "bound").producer
    assert (defined.kind, defined.attrs["depth"], defined.inputs) == ("residual", op.attrs["depth"], op.inputs)


def test_a_feature_softmax_term_reads_as_a_feature_softmax():
    """`rules.read` recognises `term.softmax` (its max shift stopped) and rebuilds the feature softmax."""
    from tensor_engine.defn import rules
    from tensor_engine.exponents import ONE
    from tensor_engine.primitives import of
    from tests.defn_corpus import graph, per_head
    g = graph(per_head)
    op = next(op for op in g.ops if op.kind == "feature_softmax")
    built = rules.read(of(op).defn(op).out).build(g, "reread", ONE, *op.inputs).producer
    assert (built.kind, built.inputs, built.output.dims) == ("feature_softmax", op.inputs, op.output.dims)


@pytest.mark.parametrize("kind", ["sum", "history"])
def test_stream_solve_refuses_unverified_scope(monkeypatch, kind):
    from tensor_engine import ADAM, CoreUnavailableWarning, core, derive_for, rule_memo
    from tensor_engine.model_zoo.models import prenorm_mlp_stack
    if kind == "history":
        # No update: the only scope requested is the history projection itself.
        graph = Graph()
        x = graph.input("x", graph.dim("d", base_size=4), encoding="dense")
        stack = graph.depth_stack(x, "stack", depth=Mono.of(depth=1))
        graph.loss(graph.norm(graph.depth_read(stack, "read"), "norm", gain=False))
    else:
        graph = prenorm_mlp_stack()
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True), pytest.warns(CoreUnavailableWarning, match=core.UNAVAILABLE.name):
        with pytest.raises(DerivationError, match="verified core unavailable; cannot establish stream"):
            derive_for(graph, ADAM)


@pytest.mark.parametrize("fault", ["pick", "negative_eps", "wrong_axes"])
def test_unproved_interpolation_cannot_release_an_imposed_scale(monkeypatch, fault):
    """The parameter is a free step only on the certified state and projection."""
    from dataclasses import replace
    from tensor_engine.primitives import of
    g, (x, y), _ = _repeated()
    s = g.stream(x, "s", depth=Mono.of(depth=1))
    op = g.residual(s, y, "write", normalized="step").producer
    p = of(op)
    assert p.parameter_scaled_inputs(op) == (1,)
    out = p.defn(op).out
    state = out.stream
    _, increment = out.step.args[0].args
    coefficient, difference = increment.args
    if fault == "pick":
        extra = t.Label("more", t.POSITION, extent=2)
        source = replace(state, labels=(*state.labels, extra))
        state = t.move(state.labels, t.Drop(extra), source)
    h = t.co("add", state, t.co("mul", coefficient, t.co("sub", difference.args[0], state)))
    axes = h.labels[-1:] if fault == "wrong_axes" else h.labels[2:]
    square = t.red("mean", axes, t.co("sq", h))
    eps = t.Const((), -1. if fault == "negative_eps" else 1.)
    step = t.co("mul", h, t.co("rsqrt", t.co("add", square, eps)))
    malformed = t.Defn(replace(out, stream=state, step=step))
    monkeypatch.setitem(vars(p), "defn", lambda _: malformed)
    with pytest.raises(DerivationError, match="no verified stream write"):
        p.parameter_scaled_inputs(op)


def test_an_unbound_feature_contraction_cannot_defer_its_weight():
    from tensor_engine.primitives import of
    from tensor_engine.primitives.hyper_residual import conformance_graph
    op = conformance_graph().tensors["res"].producer
    p = of(op)
    assert p.deferred_inputs(op) == (1,)
    del op.attrs["mixing_bound"]
    with pytest.raises(DerivationError, match="no verified stream write"):
        p.deferred_inputs(op)


@pytest.mark.parametrize("fault", ["wrong_port", "unbounded"])
def test_transport_uses_the_bounded_operand(monkeypatch, fault):
    from dataclasses import replace
    from tensor_engine.primitives import of
    from tensor_engine.primitives.hyper_residual import conformance_graph
    graph = conformance_graph()
    op = graph.tensors["res"].producer
    p = of(op)
    assert p.deferred_inputs(op) == (1,)
    assert p.input_composition_depth(op, 1) == op.attrs["depth"]
    raw = graph.input("raw", op.inputs[1].dims, encoding="dense")
    if fault == "wrong_port":
        out = p.defn(op).out
        mix, write = out.step.args
        state, matrix = mix.args
        mix = replace(mix, args=(state, replace(matrix, index=len(op.inputs))))
        bad = replace(out, step=t.co("add", mix, write))
        monkeypatch.setitem(vars(p), "defn", lambda _: t.Defn(bad))
        op = replace(op, inputs=(*op.inputs, raw))
    else:
        op = replace(op, inputs=(op.inputs[0], raw, *op.inputs[2:]))
    with pytest.raises(DerivationError, match="no verified stream write"):
        p.deferred_inputs(op)


def test_push_checks_the_executed_entry_count(monkeypatch):
    from dataclasses import replace
    from tensor_engine.primitives import of
    g, (x, y), _ = _repeated()
    op = g.depth_push(g.depth_stack(x, "stack"), y, "push").producer
    p = of(op)
    assert p.capture_write_inputs(op, None, None) == (1,)
    out = p.defn(op).out
    stack, new = out.step.args
    repeated = replace(new, ix=replace(new.ix, extent=2))
    bad = replace(out, step=replace(out.step, args=(stack, repeated)))
    monkeypatch.setitem(vars(p), "defn", lambda _: t.Defn(bad))
    with pytest.raises(DerivationError, match="no verified stream write"):
        p.capture_write_inputs(op, None, None)


@pytest.mark.parametrize("fault", ["changed_start", "repeated_partial"])
def test_history_projection_requires_the_same_key(monkeypatch, fault):
    from dataclasses import replace
    from tensor_engine.primitives import of
    from tensor_engine.primitives import depth_read
    g, (x, y), _ = _repeated()
    stack = g.depth_stack(x, "stack")
    op = g.depth_read(stack, "read", partial=x).producer
    p = of(op)
    assert p.state_projection(op, 0)[0] == (0, 1)
    assert p.state_projection(replace(op, inputs=(stack, y)), 0)[0] == (0,)
    if fault == "changed_start":
        start = of(stack.producer)
        out = start.defn(stack.producer).out
        first = replace(out.step, args=(t.co("neg", *out.step.args),))
        bad = replace(out, step=first, stream=first)
        monkeypatch.setitem(vars(start), "defn", lambda _: t.Defn(bad))
    else:
        appended = depth_read.appended

        def repeated(reader):
            old, values = appended(reader)
            _, new = values.args
            return old, replace(values, args=(old, replace(new, ix=replace(new.ix, extent=2))))

        monkeypatch.setattr(depth_read, "appended", repeated)
    with pytest.raises(DerivationError, match="no verified stream write"):
        p.state_projection(op, 0)


def _row(x, axes, *, denominator=None):
    e = t.co("exp", t.co("sub", x, t.Stop(t.red("max", axes, x))))
    return t.Defn(t.co("div", e, t.red("sum", denominator or axes, e)))


def test_softmax_block_counts_physical_occurrences_and_mixes_positions():
    from fractions import Fraction
    import torch
    from tensor_engine import rules
    from tensor_engine.index_maps import POSITION_WISE, position_map
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import FEATURES, POSITION
    from tensor_engine.primitives.feature_softmax import COUPLED_ROWS
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1, base_size=2)
    a = g.input("x", (d, d), encoding="dense")
    a.placement = ("batch", Mono(), d, d)  # axis links only, not the executed position count
    x = t.Input((t.B, t.P, *t.features(a.dims)), 0)
    op = g.define(_row(x, (x.labels[-1], t.P)), (a,), "prob").producer
    data = torch.arange(24, dtype=torch.float64).view(2, 3, 2, 2).sin()
    y = of(op).run(op, [data], None, None)
    torch.testing.assert_close(y, data.exp() / data.exp().sum((1, 3), keepdim=True))
    assert position_map(op) != POSITION_WISE
    assert COUPLED_ROWS in of(op).stated(op)
    assert not of(op).invariance(op, frozenset(), [frozenset()])[0] & {FEATURES, POSITION}
    n = Mono.of(seq=1, width=1)
    assert of(op).normalisation(op) == (n, (0,))
    assert rules.backward(op, [Mono()], Mono(), None, None, rules.Assumptions()) == [-n]
    total, = of(op).forward_sums(op)
    assert total.length == n and total.fixed_sums_of is a
    projected = g.along({"seq": Fraction(2), "width": Fraction(1)}).ops[-1]
    assert of(projected).forward_sums(projected)[0].length == Mono.of(t=3)


def test_softmax_block_refuses_batch_and_a_different_denominator_row(monkeypatch):
    from tensor_engine import core
    g, inputs, x = _repeated()
    b, p, i, j = x.labels
    for axes, denominator in [((b, i), (b, i)), ((p, i), (i,)), ((p, i), (p, j))]:
        with pytest.raises(DerivationError):
            g.define(_row(x, axes, denominator=denominator), inputs, "wrong")
    projected = g.linear(inputs[0], i.dim, "projected")
    port = t.Input((b, p, i), 0)
    monkeypatch.setattr(core, "_LIB", None)
    e = t.co("exp", x)
    bare = t.Defn(t.co("div", e, t.red("sum", (p, i), e)))
    for row in (_row(x, (p, i)), bare):
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            g.define(row, inputs, "unverified")
    e = t.co("exp", port)
    with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
        g.define(t.Defn(t.co("div", e, t.red("sum", (p, i), e))), (projected,), "unverified")
    assert g.ops == [projected.producer]


def test_block_softmax_does_not_assign_sequence_length_to_another_position():
    import torch
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d", base_size=2)
    a = g.input("x", d, encoding="dense")
    a.layout = ("batch", Mono(), Mono(), d)
    x = t.Input(t.laid_out(a, t.features(a.dims)), 0)
    row = _row(x, x.labels[1:3])
    with pytest.raises(DerivationError, match="position count"):
        g.define(row, (a,), "unbound")
    g.counts.position_extents.update({("x", 1): (3, Mono()), ("x", 2): (5, Mono())})
    op = g.define(row, (a,), "bound").producer
    data = torch.arange(30, dtype=torch.float64).view(1, 3, 5, 2).sin()
    y = of(op).run(op, [data], None, None)
    torch.testing.assert_close(y, data.exp() / data.exp().sum((1, 2), keepdim=True))
    from tensor_engine.claims.positivity import several
    assert several(op.attrs["over"], g)
    g.counts.position_extents.update({("x", 1): (1, Mono()), ("x", 2): (1, Mono())})
    assert of(op).flat_at(op, [None], g) == ([True], False)


def test_block_softmax_binds_literal_and_dim_backed_positions():
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d", base_size=4)
    a = g.input("x", d, encoding="dense")
    a.layout = ("batch", 3, g.dim("patch", patches=1, base_size=2), d)
    x = t.Input(t.laid_out(a, t.features(a.dims)), 0)
    op = g.define(_row(x, x.labels[1:3]), (a,), "prob").producer
    assert of(op).forward_sums(op)[0].length == Mono.of(patches=1)
    from tensor_engine.graph import Dim
    a.layout = ("batch", 3, Dim("examples", Mono.of(batch=1)), d)
    x = t.Input(t.laid_out(a, t.features(a.dims)), 0)
    with pytest.raises(DerivationError, match="position count"):
        g.define(_row(x, x.labels[1:3]), (a,), "batch")


def test_block_softmax_rejects_unknown_or_inconsistent_recorded_position_scale():
    g, inputs, x = _repeated()
    for scale in (None, Mono.of(width=1)):
        g.counts.position_extents["x", 1] = (3, scale)
        with pytest.raises(DerivationError, match="position count"):
            g.define(_row(x, x.labels[1:]), inputs, "wrong")


def test_a_refused_block_cannot_leave_operand_counts_in_a_retried_definition():
    from dataclasses import replace
    g, inputs, x = _repeated()
    row = _row(t.co("tanh", x), x.labels[1:])
    wrong = replace(row, out=replace(row.out, attr=1))
    with pytest.raises(DerivationError, match="same computation"):
        g.define(wrong, inputs, "wrong")
    assert not g.ops
    assert g.define(row, inputs, "prob").dims == inputs[0].dims


def test_block_softmax_rechecks_extents_before_crediting_a_nontrivial_row():
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("one", base_size=1)
    a = g.input("x", d, encoding="dense")
    a.layout = ("batch", 2, d)
    x = t.Input((t.B, t.P, t.feature(d)), 0)
    op = g.define(_row(x, x.labels[1:]), (a,), "prob").producer
    a.layout = ("batch", 1, d)
    with pytest.raises(DerivationError, match="executed axes and counts"):
        of(op).defn(op)


def test_block_softmax_rechecks_upstream_sequence_and_recorded_support():
    from tensor_engine.primitives import of
    g, inputs, x = _repeated()
    g.counts.position_extents["x", 1] = (3, Mono())
    logits = t.co("tanh", x)
    row = _row(logits, x.labels[1:])
    op = g.define(row, inputs, "prob").producer
    g.counts.position_extents["x", 1] = (0, Mono())
    with pytest.raises(DerivationError, match="position count"):
        of(op).defn(op)
    g.counts.position_extents["x", 1] = (3, Mono())
    inputs[0].layout = ("batch", 2, *inputs[0].dims)
    with pytest.raises(DerivationError, match="position count"):
        of(op).defn(op)


def test_block_softmax_revalidates_its_shared_exponential_on_replay():
    from dataclasses import replace
    from tensor_engine.primitives import of
    g, inputs, x = _repeated()
    row = _row(x, x.labels[1:])
    op = g.define(row, inputs, "prob").producer
    e, den = row.out.args
    other = t.co("exp", t.co("neg", x))
    op.attrs["row"] = t.co("div", e, replace(den, arg=other))
    with pytest.raises(DerivationError, match="exponential row"):
        of(op).defn(op)


def test_block_softmax_projected_equal_input_counts_retain_their_cardinality():
    from fractions import Fraction
    from tensor_engine.primitives import of
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", base_size=3)
    a = g.input("x", d, encoding="dense")
    g.counts.position_extents.update({("earlier", 1): (3, Mono.of(width=1)), ("x", 1): (3, g.counts.seq)})
    x = t.Input((t.B, t.P, t.feature(d)), 0)
    g.define(_row(t.co("tanh", x), x.labels[1:]), (a,), "prob")
    projected = g.along({"seq": Fraction(1), "width": Fraction(1)}).ops[-1]
    assert of(projected).forward_sums(projected)[0].length == Mono.of(t=1)


def test_block_softmax_cannot_borrow_a_grouped_rows_invariance():
    from tensor_engine.primitives import of
    g, inputs, x = _repeated()
    op = g.define(_row(x, x.labels[1:]), inputs, "prob").producer
    op.attrs["groups"] = (0, 0)
    with pytest.raises(DerivationError, match="ungrouped"):
        of(op).invariance(op, frozenset(), [frozenset()])


@pytest.mark.parametrize("axes, frozen", [
    ((2, 3), {"W_in", "vector", "scalar"}),
    ((1,), {"vector", "scalar"}),
    ((1, 4), {"scalar"}),
])
def test_block_softmax_steps_only_parameters_that_can_change_a_row(axes, frozen):
    from tensor_engine import ADAM, derive_for
    from tensor_engine.objectives import CROSS_ENTROPY
    g = Graph()
    d, one = g.dim("d", width=1, base_size=4), g.dim("unit", base_size=1)
    h = g.linear(g.input("x", g.dim("in", base_size=3), encoding="dense"), (one, one, d), "W_in")
    scores = g.bias(g.bias(h, "scalar", ()), "vector", (d,))
    port = t.Input((t.B, t.P, *t.features(scores.dims)), 0)
    y = g.define(_row(port, tuple(port.labels[k] for k in axes)), (scores,), "prob")
    g.loss(g.linear(y, g.dim("out", base_size=3), "W_out"), CROSS_ENTROPY)
    derived = derive_for(g, ADAM)
    assert derived.unstepped.keys() == frozen
    assert derived.stepped == g.params.keys() - frozen


def test_block_softmax_declares_the_stable_row_even_for_extreme_bare_logits():
    import torch
    from tensor_engine.defn.run import interpret
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d", width=1, base_size=2)
    a = g.input("x", d, encoding="dense")
    x = t.Input((t.B, t.P, t.feature(d)), 0)
    e = t.co("exp", x)
    bare = t.Defn(t.co("div", e, t.red("sum", x.labels[1:], e)))
    op = g.define(bare, (a,), "prob").producer
    rule = of(op)
    z = torch.tensor([[[-1000., -999.], [-998., -1001.]]], requires_grad=True)
    seed = torch.arange(z.numel()).reshape_as(z).float()
    actual = rule.run(op, [z], None, None)
    model = interpret(rule.defn(op), op, [z], None, None)
    torch.testing.assert_close(model, actual)
    torch.testing.assert_close(torch.autograd.grad(model, z, seed)[0], torch.autograd.grad(actual, z, seed)[0])
    assert rule.normalisation(op) == (d.size, (0,))
    with pytest.raises(DerivationError, match="bind singleton"):
        rule.run(op, [z[:, :1]], None, None)
    # Even after subtracting the max, an equal-logit row can overflow a half sum.
    from tensor_engine.defn.run import node_value
    half = torch.zeros(1, 32768, 2, dtype=torch.float16)
    definition = rule.defn(op)
    assert node_value(definition, definition.out.args[1], op, [half], None, None).item() == half.numel()
    torch.testing.assert_close(interpret(definition, op, [half], None, None),
                               rule.run(op, [half], None, None), atol=0, rtol=0)


def test_softmax_rule_replay_rechecks_sums_in_a_replaced_score_producer():
    from tensor_engine import rules
    g = Graph()
    d = g.dim("d", width=1, base_size=4)
    a = g.input("x", d, encoding="dense")
    wide = g.linear(a, d, "wide")
    x = t.Input((t.B, t.P, t.feature(d)), 0)
    op = g.define(_row(x, x.labels[1:]), (a,), "prob").producer
    op.inputs = (wide,)
    with pytest.raises(DerivationError, match="grows along width"):
        rules.backward(op, [Mono()], Mono(), None, None, rules.Assumptions())


def test_block_softmax_rechecks_the_row_in_every_rule_direction(monkeypatch):
    from dataclasses import replace
    from tensor_engine import core, rules
    from tensor_engine.primitives import of
    g, inputs, x = _repeated()
    op = g.define(_row(x, x.labels[1:]), inputs, "prob").producer
    over = op.attrs["over"]

    def replay(reason):
        for run in (lambda: rules.forward(op, [Mono()], None, None),
                    lambda: rules.delta(op, [Mono()], [None], None, None),
                    lambda: rules.backward(op, [Mono()], Mono(), None, None, rules.Assumptions())):
            with pytest.raises(DerivationError, match=reason):
                run()

    op.attrs["over"] = replace(over, axes=(1,), extents=over.extents[:1])
    replay("executed axes and counts")
    op.attrs["over"] = over
    assert of(op).normalisation(op) == (Mono(), (0,))
    from tensor_engine.assumptions import KEY_COUNT_SCORE_RATE
    assert KEY_COUNT_SCORE_RATE in of(op).stated(op)
    monkeypatch.setattr(core, "_LIB", None)
    replay(core.UNAVAILABLE.name)


def test_a_bias_must_be_invisible_on_every_consumer_row():
    from tensor_engine import ADAM, derive_for
    from tensor_engine.objectives import CROSS_ENTROPY
    g = Graph()
    d = g.dim("d", width=1, base_size=4)
    h = g.linear(g.input("x", g.dim("in", base_size=3), encoding="dense"), (d, d), "W_in")
    shared = g.bias(g.bias(h, "scalar", ()), "first", (d,), channel_axis=2)
    scores = g.bias(shared, "vector", (d,))
    port = t.Input((t.B, t.P, *t.features(scores.dims)), 0)
    joint = g.define(_row(port, (t.P, port.labels[-1])), (scores,), "joint")
    feature = g.feature_softmax(g.bias(scores, "branch", (d,)), d, "feature")
    both = g.add(joint, feature)
    g.loss(g.linear(both, g.dim("out", base_size=3), "W_out"), CROSS_ENTROPY)
    result = derive_for(g, ADAM)
    assert result.unstepped.keys() == {"scalar", "first"}
    assert result.stepped == {"W_in", "vector", "branch", "W_out"}


def test_the_block_reader_uses_the_same_score_port_through_inverse_and_log_products():
    from tensor_engine.primitives import of
    import torch
    g = Graph()
    d = g.dim("d", base_size=2)
    a = g.input("x", d, encoding="dense")
    x = t.Input((t.B, t.P, t.feature(d)), 0)
    total = t.red("sum", x.labels[1:], t.co("exp", x))
    e = t.co("exp", x)
    z = torch.tensor([[[1000., 999.], [998., 1002.]]])
    forms = (t.co("mul", t.co("reciprocal", total), e),
             t.co("mul", e, t.co("pow", total, t.Const((), -1))),
             t.co("exp", t.co("sub", x, t.co("log", total))))
    for i, out in enumerate(forms):
        op = g.define(t.Defn(out), (a,), f"form{i}").producer
        torch.testing.assert_close(of(op).run(op, [z], None, None), z.flatten(1).softmax(-1).view_as(z))


def test_scalar_shift_survives_nested_feature_and_position_consumers():
    from tensor_engine.onset import gradient_free
    g = Graph()
    d = g.dim("d", base_size=3)
    a = g.input("x", d, encoding="dense")
    scores = g.bias(a, "scalar", ())
    x = t.Input((t.B, t.P, t.feature(d)), 0)
    joint = g.define(_row(x, x.labels[1:]), (scores,), "joint")
    branch = g.offset(scores, "offset", value=1.)
    norm = g.norm(branch, "norm", gain=False, kind="layer")
    groups = g.group_softmax(branch, 1, (0, 0), "groups")
    g.loss(g.add(g.add(norm, groups), joint))
    assert "scalar" in gradient_free(g)


def test_table_broadcast_can_preserve_a_shared_shift_but_not_across_the_row():
    from tensor_engine.onset import gradient_free
    g = Graph()
    d = g.dim("d", base_size=2)
    a = g.input("x", (d, d), encoding="dense")
    mul = g.scale(g.bias(a, "scalar", ()), Mono(), "table")
    mul.producer.attrs["table_value"] = [[1.], [2.]]
    x = t.Input((t.B, t.P, *t.features(a.dims)), 0)
    joint = g.define(_row(x, (t.P, x.labels[-1])), (mul,), "joint")
    g.loss(joint)
    assert "scalar" in gradient_free(g)
    mul.producer.attrs["table_value"] = [[1., 1.], [2., 2.]]
    assert "scalar" in gradient_free(g)
    mul.producer.attrs["table_value"] = [[1., 2.]]
    assert "scalar" not in gradient_free(g)
    mul.producer.attrs["table_value"] = [[1., 1. + 2 ** -25]]
    with pytest.raises(DerivationError, match="execution precision"):
        gradient_free(g)
    mul.producer.attrs["table_value"] = [[0.], [1.]]
    with pytest.raises(DerivationError, match="nonzero multiplier"):
        gradient_free(g)
    mul.producer.attrs["table_value"] = [[[1.]], [[2.]]]
    with pytest.raises(DerivationError, match="position incidence"):
        gradient_free(g)


@pytest.mark.parametrize("parallel", [False, True])
def test_composed_tables_can_restore_a_cancelled_bias(parallel):
    from tensor_engine.onset import gradient_free
    g, inputs, x = _repeated()
    scores = g.bias(inputs[0], "scalar", ())
    mul = g.scale(scores, Mono(), "table")
    mul.producer.attrs["table_value"] = [[1., 2.]]
    other = g.scale(scores if parallel else mul, Mono(), "other")
    other.producer.attrs["table_value"] = [[2., 1.]] if parallel else [[1., .5]]
    y = g.add(mul, other) if parallel else other
    g.loss(g.define(_row(x, (t.P, x.labels[-1])), (y,), "composed"))
    with pytest.raises(DerivationError, match="joint broadcast incidence"):
        gradient_free(g)


def test_a_nonlinear_learned_function_of_flat_weights_can_be_a_shared_shift():
    from tensor_engine.onset import gradient_free
    g = Graph()
    a = g.input("x", (g.dim("one", base_size=1), g.dim("d", base_size=3)), encoding="dense")
    x = t.Input((t.B, t.P, *t.features(a.dims)), 0)
    fixed = g.define(_row(x, (x.labels[2],)), (a,), "fixed")
    branch = g.act(g.bias(fixed, "bias", a.dims[-1:]), "tanh", "shift")
    g.loss(g.define(_row(x, (t.P,)), (g.add(a, branch),), "prob"))
    with pytest.raises(DerivationError, match="learned map of flat weights"):
        gradient_free(g)
