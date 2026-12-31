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


def test_pair_contraction_binds_only_shared_trailing_features():
    from types import SimpleNamespace
    import torch
    from tensor_engine.primitives import of
    g, inputs, q = _repeated()
    b, p, i, j = q.labels
    key = t.Label("source", t.KEY)
    k = t.Input((b, key, i, j), 1)
    pairs = b, p, key
    for bad in (
        t.ein(pairs, q, t.Input((b, key, i, t.feature(j.dim, "/other")), 1)),  # equal dims, private sums
        t.ein((*pairs, j), q, k),  # non-trailing sum
        t.ein((b, key, p), q, k),
        t.ein(pairs, t.Input((b, p, key, i, j), 0), k),
        t.ein((p, key), q, k),
    ):
        with pytest.raises(DerivationError, match="Gram law"):
            g.define(t.Defn(bad), inputs, "wrong")
    assert not g.ops
    # Reversed ports and repeated dims: retain one occurrence, or flatten both.
    xs = [torch.arange(n, n + 12, dtype=torch.float64).reshape(1, 3, 2, 2).requires_grad_() for n in (0, 7)]
    for axes, pattern in [((i,), "bpid,bkid->bpki"), ((), "bpid,bkid->bpk")]:
        y = g.define(t.Defn(t.ein(pairs + axes, k, q)), inputs, pattern)
        values = dict(zip(inputs, xs))
        op = y.producer
        result = of(op).run(op, [values[x] for x in op.inputs], None, SimpleNamespace(factor=lambda _: 1.))
        reference = torch.einsum(pattern, *xs)
        torch.testing.assert_close(result, reference)
        seed = torch.arange(reference.numel(), dtype=reference.dtype).reshape_as(reference)
        torch.testing.assert_close(torch.autograd.grad(result, xs, seed), torch.autograd.grad(reference, xs, seed))


def test_growing_pair_spellings_derive_as_the_shipped_contraction():
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.parameterization import PRODUCT_COEFFICIENTS, rule_for
    from tests.generality_probes import RESPELLINGS

    length = Mono.of(length=1)

    def coefficients(spelling):
        g = Graph(seq=length, uses=length)
        d = g.dim("d", width=1, base_size=8)
        x = g.linear(g.input("x", g.dim("feats", base_size=8), encoding="dense"), d, "lift")
        q, k, v = (g.linear(x, d, n) for n in "qkv")
        if spelling is None:
            s = g.contract(q, k, q.dims, "scores")
        else:
            ports = (t.Input((t.B, axis, t.feature(d)), i)
                     for i, axis in enumerate((t.P, t.Label("source", t.KEY))))
            s = g.define(t.Defn(RESPELLINGS[spelling].term(*ports)), [q, k], "scores")
        y = g.attend(g.softmax(s, "prob", mask="none"), v, "mix")
        g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
        result = derive_for(g, ADAM)
        assert not result.unsound and not result.violations and result.stepped == g.params.keys()
        rules = parameterize(result, ADAM)
        coefficients = {name: tuple(getattr(rule_for(rules, name, True), field) for field in PRODUCT_COEFFICIENTS)
                        for name in g.params}
        return result.grad, result.issues, result.stated, coefficients

    expected = coefficients(None)
    for spelling in ("scores_ein", "scores_reduce"):
        assert coefficients(spelling) == expected


def test_coordinatewise_key_producers_bind_the_same_sequence_axis():
    import torch
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.generality_probes import scores

    g = Graph()
    d = g.dim("d", base_size=1)
    xs = [g.input(n, d, encoding="dense") for n in "qk"]
    q, k = (t.Input((t.B, axis, t.feature(d)), slot)
            for slot, axis in enumerate((t.P, t.Label("source", t.KEY))))
    activated = g.define(t.Defn(scores(q, t.co("tanh", k))), xs, "activated")
    scaled = g.define(t.Defn(scores(q, t.co("mul", k, t.Const((), .25)))), xs, "scaled")
    model = GraphModel(g, None, {}, Shape({"d": 1}, {}, {}))
    a, b = torch.tensor([[[1.], [2.]]]), torch.tensor([[[3.], [5.]]])
    values = dict(zip(xs, (a, b)))
    for op in g.ops:
        values[op.output] = model.execute(op, [values[x] for x in op.inputs], 0)
    torch.testing.assert_close(values[activated], a @ b.tanh().mT)
    torch.testing.assert_close(values[scaled], a @ (.25 * b).mT)


def test_pair_operands_need_the_full_sequence_and_the_core(monkeypatch):
    from tensor_engine import core
    from tests.generality_probes import attention, scores

    g = Graph()
    d = g.dim("d", base_size=1)
    inputs = [g.input(n, d, encoding="dense") for n in ("q", "k", "memory")]
    key = t.Label("source", t.KEY)
    q, k, v = (t.Input((t.B, axis, t.feature(d)), slot) for slot, axis in enumerate((t.P, key, key)))
    g.counts.position_extents[("memory", 1)] = (3, Mono())
    for expr, ports in ((scores(q, k), [inputs[0], inputs[2]]), (attention(q, k, v), inputs)):
        with pytest.raises(DerivationError, match="full sequence position"):
            g.define(t.Defn(expr), ports, "short")
    monkeypatch.setattr(core, "_LIB", None)
    for expr in (scores(q, k), t.red("sum", q.labels[-1:], t.co("mul", q, k)), attention(q, k, v)):
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            g.define(t.Defn(expr), [*inputs[:2], inputs[1]], "unverified")
    assert not g.ops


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
    with pytest.raises(DerivationError, match="clamp"):
        graph.define(t.Defn(out), inputs, "shifted")


def test_only_unit_carry_and_an_inclusive_read_can_use_the_prefix_rule(monkeypatch):
    from dataclasses import replace
    from tensor_engine import core
    graph, inputs, x = _repeated()
    state = (t.B, *x.labels[2:])

    def bind(step, reverse=False):
        rec = t.recurrence((x,), state, x.labels, Mono(), step, "memory")
        return graph.define(t.Defn(replace(rec, reverse=reverse)), inputs, "prefix")

    def both(y):
        return y, y

    for step in (lambda s, a: both(t.co("add", t.co("mul", t.Const((), 2.), s), a)),
                 lambda s, a: both(t.co("mul", s, a)),
                 lambda s, a: (t.co("add", s, a), t.co("sub", s, a)),
                 lambda s, a: (t.co("add", s, a), s)):
        with pytest.raises(DerivationError, match="transition"):
            bind(step)
    with pytest.raises(DerivationError, match="transition"):
        bind(lambda s, a: both(t.co("add", a, s)), reverse=True)

    h, _ = inputs
    labels = t.laid_out(h, t.features(h.dims), counted=True)
    rec = t.recurrence((t.Input(labels, 0),), state, labels, Mono(), lambda s, a: both(t.co("add", a, s)), "memory")
    before = graph.tensors.copy()
    with pytest.raises(DerivationError, match="translation"):
        graph.scan(h, "prefix", "sum", 1, program=replace(rec, out=rec.state))
    assert not graph.ops and graph.tensors == before

    with monkeypatch.context() as no_core:
        no_core.setattr(core, "_LIB", None)
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            bind(lambda s, a: both(t.co("add", a, s)))
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            graph.scan(h, "prefix", "sum", 1, program=rec)
    assert not graph.ops and graph.tensors == before
    assert graph.scan(h, "prefix", "sum", 1, program=rec) is graph.tensors["prefix"]


def _prefix(args, write):
    def step(s, *row):
        following = t.co("add", s, write(*row))
        return following, following
    labels = args[0].labels
    return t.recurrence(args, (t.B, *labels[2:]), labels, Mono(), step, "memory")


def test_a_prefix_never_hoists_a_step_local_write():
    # Each lowering of these changed a value or gradient: rows vs a batched sigmoid at the ReLU kink, one shared
    # square pull for two loops, a broadcast second stream, and draws reordered by first use in the step.
    from dataclasses import replace
    from tensor_engine.defn.mask import Inverted
    graph, inputs, x = _repeated()
    y = t.Input(x.labels, 1)
    kink = _prefix((x, y), lambda a, b: t.co("relu", t.co("add", t.co("sigmoid", a), b)))
    square = _prefix((x,), lambda a: t.co("sq", a))
    for out in (kink, t.co("add", square, replace(square, name="second"))):
        with pytest.raises(DerivationError, match="write stream"):
            graph.define(t.Defn(out), inputs, "prefix")
    assert not graph.ops

    graph = Graph()
    d = graph.dim("d", base_size=1)
    h = graph.input("x", d, encoding="dense")
    shifted = graph.offset(h, "offset", table="rows")
    shifted.producer.attrs["table_value"] = [[1.], [2.]]
    x, y = (t.Input((t.B, t.P, t.feature(d)), i) for i in range(2))
    product = _prefix((x, y), lambda a, b: t.co("mul", a, b))
    draws = tuple(t.co("mul", x, t.Draw(x.labels, Inverted(.5))) for _ in range(2))
    gated = _prefix(draws, lambda a, b: t.co("mul", t.co("sigmoid", b), a))
    for rec, inputs in ((product, (h, shifted)), (gated, (h,))):
        with pytest.raises(DerivationError, match="write stream"):
            graph.define(t.Defn(rec), inputs, "prefix")
    assert graph.ops == [shifted.producer]


def test_a_prefix_needs_a_fixed_physical_extent_even_after_a_slice():
    graph = Graph(seq=Mono.of(seq=1))
    d = graph.dim("d", width=1)
    h = graph.input("x", d, encoding="dense")
    x = t.Input((t.B, t.P, t.feature(d)), 0)
    rec = t.recurrence((x,), (t.B, t.feature(d)), x.labels, Mono(),
                       lambda s, a: (t.co("add", a, s), t.co("add", s, a)), "memory")
    for name, part in (("tail", slice(1, None)), ("stride", slice(None, None, 2)), ("empty", slice(None, 0))):
        y = graph.slice(h, h.dims, name, position_index=(1, part))
        with pytest.raises(DerivationError, match="physical layout"):
            graph.define(t.Defn(rec), [y], "prefix")

    # A gather fixes the exact length; zero and two have the same count exponent.
    empty = graph.slice(h, h.dims, "none", position_index=(1, ()))
    pair = graph.slice(h, h.dims, "pair", position_index=(1, (0, 0)))
    for build, name in ((lambda x, n: graph.define(t.Defn(rec), [x], n), "defined"),
                        (lambda x, n: graph.scan(x, n, "sum", 1, program=rec), "direct")):
        with pytest.raises(DerivationError, match="physical layout"):
            build(empty, name)
        assert name not in graph.tensors
        assert build(pair, name).physical_layout == ("batch", 2, d)


def test_a_translation_preserves_recurrent_rounding_in_both_directions():
    import torch
    from tensor_engine.defn import rules
    from tensor_engine.defn.correspondence import agrees
    from tensor_engine.defn.run import interpret
    from tensor_engine.primitives import of

    from tensor_engine.liveness import liveness
    from tensor_engine.soundness import Site, check_index_map
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    d = graph.dim("d", width=1, base_size=2)
    h = graph.input("x", d, encoding="dense")

    def definition(labels):
        x = t.Input(labels, 0)

        def step(s, a):
            y = t.co("add", a, s)
            return y, y

        return t.Defn(t.recurrence((x,), tuple(l for l in labels if l != t.P), labels, Mono(), step, "memory"))

    f = t.feature(d)
    source = definition((t.B, t.P, f))
    op = graph.define(source, [h], "prefix").producer
    permuted = graph.reshape(h, (d,), "perm", order=(0, 2, 1))
    with pytest.raises(DerivationError, match="transition"):
        graph.define(definition((t.B, f, t.P)), [permuted], "permuted")
    with pytest.raises(DerivationError, match="transition"):
        graph.define(definition((t.B, t.P, f, f)), [h], "duplicate")
    ordinary = graph.scan(h, "ordinary", "sum", 1).producer
    assert not agrees(rules.read(source.out), of(ordinary).defn(ordinary).out, ordinary)
    graph.return_inputs.append(op.output)
    model = GraphModel(graph, None, {}, Shape({"d": 2}, {}, {})).double()
    assert check_index_map(Site(model, op, 0, (torch.ones(1, 3, 2, dtype=torch.float64),), None)) == []
    # Unit increments stop changing a bfloat16 state at 256, in the reverse sweep too.
    x = torch.ones(1, 260, 2, dtype=torch.bfloat16, requires_grad=True)
    expected = interpret(source, None, [x], None, None)
    actual = of(op).run(op, [x], None, None)
    assert torch.equal(actual, expected) and actual[0, -1, 0].item() == 256
    grad, = torch.autograd.grad(actual.sum(), x)
    assert torch.equal(grad, torch.autograd.grad(expected.sum(), x)[0]) and grad[0, 0, 0].item() == 256
    empty = x[:, :0].detach()
    with pytest.raises(DerivationError, match="nonempty"):
        interpret(source, None, [empty], None, None)
    with pytest.raises(DerivationError, match="nonempty"):
        liveness(model, inputs={"x": empty.double()})


def _ordered(graph, h, name):
    labels = t.B, t.P, *t.features(h.dims)

    def step(s, x):
        y = t.co("add", x, s)
        return y, y

    rec = t.recurrence((t.Input(labels, 0),), (t.B, *labels[2:]), labels, Mono(), step, "memory")
    return graph.define(t.Defn(rec), [h], name)


def test_ordered_prefixes_preserve_the_symmetric_exponents_of_two_coupled_arms():
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.parameterization import COEFFICIENTS
    from tests.test_generality import output_scales

    def coefficients(scan, reverse=False):
        g = Graph()
        d, k = g.dim("d", width=1), g.dim("k")
        h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, d), "A")
        u, w = [scan(g, g.linear(h, (k, d), n), "prefix" + n) for n in ("U", "W")]
        a, b = (w, u) if reverse else (u, w)
        y = g.contract(a, b, over=d, name="s")
        g.loss(g.linear(g.add(a, b, "sum"), k, "S"), CROSS_ENTROPY)
        g.loss(y, CROSS_ENTROPY)
        result = derive_for(g, ADAM)
        rules = parameterize(result, ADAM)
        values = {n: tuple(getattr(rule, field) for field in COEFFICIENTS) for n, rule in rules.items()}
        return values, [output_scales(result, x) for x in (u, w)]

    reference = coefficients(lambda g, x, n: g.scan(x, n, "sum", 1))
    values, scales = reference
    assert values["U"] == values["W"] and scales[0] == scales[1]
    assert coefficients(_ordered) == coefficients(_ordered, True) == reference


def test_ordered_prefix_slots_survive_splitting_a_reused_width():
    import torch
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.tp.program import LimitModel
    from tests.tp_checks import series_at

    g = Graph()
    d = g.dim("d", width=1, base_size=2)
    x = g.linear(g.input("x", g.dim("in", base_size=3)), d, "A")
    h = g.linear(x, d, "W")
    y = _ordered(g, h, "prefix")
    g.loss(g.linear(y, g.dim("out", base_size=3), "B"))
    result = derive_for(g, SGD)
    model = LimitModel(g, result, parameterize(result, SGD), SGD, {"in": 3, "d": 2, "out": 3}, virtual=2, sample=8)
    values = model.forward(torch.tensor([[0, 1, 2]]))
    torch.testing.assert_close(series_at(values["prefix", 0].value, 1), series_at(values["W", 0].value, 1).cumsum(1))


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
    del op.attrs["mixing_port"]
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


def _init_term(g, op):
    """The LP and numerical pass both use this coefficient of a coherent L^-2 forcing."""
    from tensor_engine import Assumptions, copies
    a = Assumptions(depth_tied=(op.output.name,))
    return copies.kept_over_depth(g, op, "n", [Mono.of(depth=-2)], [], a)


@pytest.mark.parametrize("spell", ["reversed", "labels", "ports"])
def test_transport_coefficients_follow_rebound_ports_and_labels(monkeypatch, spell):
    """Read L * L^-2 under three independent respellings. Check both sides of D's budget on the live port."""
    from dataclasses import replace
    from types import SimpleNamespace
    from tensor_engine import Assumptions, copies, rules
    from tensor_engine.defn import copy, fold
    from tensor_engine.primitives import of
    from tensor_engine.primitives.hyper_residual import conformance_graph

    g = conformance_graph(near_identity=True, streams=4)
    op = g.tensors["res"].producer
    stream, matrix, weight, branch = op.inputs
    n, d = stream.dims
    depth = Mono.of(depth=1)
    assert _init_term(g, op) == ([-depth], [])
    producer = matrix.producer
    add = of(producer).defn(producer).out
    part, eye = add.args
    if spell == "reversed":
        # Explicit leading singleton broadcasts preserve the executed output grid even with I first.
        add = t.co("add", replace(eye, labels=part.labels, value=((eye.value,),)), part)
    if spell == "ports":
        op.inputs = (weight, branch, stream, matrix)
        op.stream_input = 2
        op.attrs["mixing_port"] = replace(op.attrs["mixing_port"], index=3)
        producer.inputs = (g.tensors["W_res"], *producer.inputs)
        add = replace(add, args=(replace(part, index=1), eye))
    monkeypatch.setitem(vars(of(producer)), "defn", lambda _: t.Defn(add))

    i, j, k, v = (2, 3, 0, 1) if spell == "ports" else (0, 1, 2, 3)
    old, new = ("/old", "/new") if spell == "labels" else ("/source", "/target")
    x = t.feature(n, old, attr=("copy_axis", 0))
    y = t.feature(n, new, extent=x)
    f = t.feature(d)
    lead = t.leading(stream)
    state = t.Input((*lead, x, f), i)
    through = t.ein((*lead, y, f), state, t.Input((*lead, x, y), j))
    write = t.co("mul", t.Input((*lead, y), k), t.Input((*lead, f), v))
    step = t.co("add", through, t.co("mul", t.Fac(), write))
    out = t.Fold(step.labels, step, state, depth)
    monkeypatch.setitem(vars(of(op)), "defn", lambda _: t.Defn(out))

    assert _init_term(g, op) == ([-depth], [])
    # Even at earliest the mean can drift for L blocks: -4 + 1 - 1 + 2 - 1 = -3; training sees 2 - 3.
    earliest = Assumptions(earliest=(stream.name, op.output.name))
    assert copies.kept_over_depth(g, op, "n", [-depth], [], earliest) == ([-depth], [])
    fwd = {stream: depth, weight: -depth, branch: depth * 2, op.output: depth * 3}
    changes = {op.output: dict.fromkeys(rules.CHANGE_CHANNELS)}
    assert copies.mean_drift(op, fwd, changes, depth * -4) == (depth * -3, None)
    changes[op.output].update({rules.Channel.SHARED: depth, rules.Channel.LOCAL: depth * 2})
    assert copies.mean_drift(op, fwd, changes, depth * -4) == (depth * -3, -depth)
    solved = SimpleNamespace(graph=g, assumptions=Assumptions(), params={}, forward={"S_res": -depth})
    assert of(op).post_solve_premises(op, solved, {}) == ()
    solved.forward["S_res"] = Mono()
    decision, refusal = of(op).post_solve_premises(op, solved, {})
    assert decision.name == "near-identity mixing" and "learned part S_res" in str(refusal)
    w = fold.transport(op)
    assert (w.state, w.deferred, w.coefficients, w.subjects, w.source) == (i, (j,), (k,), (v,), x)
    assert copy.paired(op, n.name) == frozenset({j}) and not copy.paired(op, d.name)
    assert fold.kept_count(op, n.name) == depth and fold.kept_count(op, d.name) is None


@pytest.mark.parametrize("variant", ["transpose", "biased_exp", "two_axis_rms"])
def test_a_changed_transport_cannot_borrow_the_deviation_count(monkeypatch, variant):
    """The producer's product bound alone does not cover composing a different map."""
    from dataclasses import replace
    from tensor_engine import copies
    from tensor_engine.primitives import of
    from tensor_engine.primitives.hyper_residual import conformance_graph

    g = conformance_graph(near_identity=True, streams=2)
    op = g.tensors["res"].producer
    out = of(op).defn(op).out
    mixed, write = out.step.args
    state, m = mixed.args
    if variant == "transpose":
        m = replace(m, labels=(*m.labels[:-2], *reversed(m.labels[-2:])))
    elif variant == "biased_exp":
        m = t.co("exp", t.co("add", m, t.Const((), 0.3)))
    else:
        ms = t.red("mean", m.labels[-2:], t.co("sq", m))
        m = t.co("mul", m, t.co("rsqrt", t.co("add", ms, t.Const((), 0.01))))
    step = t.co("add", replace(mixed, args=(state, m)), write)
    monkeypatch.setitem(vars(of(op)), "defn", lambda _: t.Defn(replace(out, step=step)))
    with pytest.raises(DerivationError, match="no verified stream write"):
        _init_term(g, op)
    with pytest.raises(DerivationError, match="no verified stream write"):
        copies.mean_drift(op, {}, {}, Mono())


def test_a_second_unpaired_use_of_the_transport_matrix_excludes_both_results():
    from tensor_engine import copies
    from tensor_engine.primitives.hyper_residual import identity

    g = Graph()
    n = g.dim("copies", base_size=2)
    x = g.input("x", (), encoding="dense")
    state = g.stream(g.expand(x, (n, n, n), "X", new=(0, 1, 2)), "s", depth=Mono.of(depth=1))
    matrix = g.offset(g.expand(x, (n, n), "D", new=(0, 1)), "M", table="eye", table_value=identity(n))
    weight = g.input("c", (n,), encoding="dense")
    g.hyper_residual(state, matrix, weight, matrix, "out")
    flow, = copies.flows(g)
    assert "M" not in flow.derived and "out" not in flow.derived


def test_a_live_transport_uses_the_mapped_count_and_rechecks_the_entry_floor():
    from tensor_engine import copies
    from tensor_engine.defn import copy, fold, memo
    from tensor_engine.primitives import of
    from tensor_engine.primitives.hyper_residual import conformance_graph

    with memo.scope():
        g = conformance_graph(near_identity=True, streams=2)
        assert fold.kept_count(g.tensors["res"].producer, "n") == Mono.of(depth=1)
        mapped = g.along({"depth": 2})
        assert fold.kept_count(mapped.tensors["res"].producer, "n") == Mono.of(t=2)
        # A producer without a transport cannot discount a rescaling.
        assert copies.mean_drift(mapped.tensors["B"].producer, {}, {}, Mono()) == (Mono(), None)
        g = conformance_graph(eps=1e-6).along({"depth": 2})
        op = g.tensors["res"].producer
        assert copy.paired(op, "n") == frozenset({1}) and fold.kept_count(op, "n") is None
        assert any("numeric eps has scale t^-2" in s.statement for s in of(op).stated(op))
        g.tensors["B"].producer.attrs["eps"] = 0.
        with pytest.raises(DerivationError, match="product bound"):
            fold.kept_count(op, "n")


def test_no_core_cannot_grant_a_paired_input_or_a_deviation_count(monkeypatch):
    from tensor_engine import copies, core
    from tensor_engine.defn import copy, fold, memo
    from tensor_engine.primitives.hyper_residual import conformance_graph

    op = conformance_graph(near_identity=True, streams=2).tensors["res"].producer
    with memo.scope():
        assert fold.kept_count(op, "n") == Mono.of(depth=1)
        monkeypatch.setattr(core, "_LIB", None)
        for read in (copy.paired, fold.kept_count):
            with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
                read(op, "n")
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            copies.mean_drift(op, {}, {}, Mono())


def test_scoped_matrix_receipts_are_owned_but_not_part_of_the_parameter_permutation():
    import numpy as np
    from tensor_engine.defn import fold, memo
    from tensor_engine.primitives import of

    g = Graph()
    d, n = g.dim("d", base_size=2), g.dim("n", base_size=2)
    x = g.input("x", d, encoding="dense")
    state = g.stream(g.expand(x, (n, d), "copies", new=(0,)), "s", depth=Mono.of(depth=1))
    weight = g.input("c", n, encoding="dense")
    table = np.eye(2)
    for name in ("a", "b"):
        matrix = g.offset(g.linear(x, (n, n), name), "M" + name, table="I", table_value=table)
        op = g.hyper_residual(state, matrix, weight, x, "r" + name).producer
    assert g.automorphism({"a": "b", "b": "a"})["ra"] == "rb"
    with memo.scope():
        assert fold.kept_count(op, "n") == Mono.of(depth=1)
        table[0, 0] = 0.
        assert matrix.producer.attrs["table_value"][0][0] == 1.
        matrix.producer.attrs["table_value"][0][0] = 0.
        with pytest.raises(DerivationError, match="product bound"):
            fold.kept_count(op, "n")
        op.attrs["mixing_port"] = None
        with pytest.raises(DerivationError, match="no verified stream write"):
            of(op).stated(op)
