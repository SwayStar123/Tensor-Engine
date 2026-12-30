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


def test_growing_pair_positions_after_softmax_match_the_shipped_contraction():
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.counts import position_counts
    from tensor_engine.defn.layout import DENSE_SEQUENCES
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
        p = g.softmax(s, "prob", mask="none")
        y = g.attend(p, v, "mix")
        g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
        if spelling is not None:
            assert p.physical_layout == ("batch", length, length)
            assert position_counts(g)[p.name].scale == length
        result = derive_for(g, ADAM)
        assert not result.unsound and not result.violations and result.stepped == g.params.keys()
        assert (DENSE_SEQUENCES in result.stated) == (spelling is not None)
        rules = parameterize(result, ADAM)
        coefficients = {name: tuple(getattr(rule_for(rules, name, True), field) for field in PRODUCT_COEFFICIENTS)
                        for name in g.params}
        return result.grad, result.issues, coefficients

    expected = coefficients(None)
    for spelling in ("scores_ein", "scores_reduce"):
        assert coefficients(spelling) == expected


def test_a_selected_key_needs_an_adjoint_support_law_before_broadcast():
    from tests.generality_probes import scores

    g = Graph(seq=Mono.of(length=1))
    d = g.dim("d", base_size=1)
    a, b, x, z = (g.input(n, d, encoding="dense") for n in "abxz")
    q, k = (t.Input((t.B, axis, t.feature(d)), slot)
            for slot, axis in enumerate((t.P, t.Label("source", t.KEY))))
    product = t.Defn(scores(q, k))
    s = g.define(product, [a, b], "s")
    r = g.define(product, [x, z], "r")
    with pytest.raises(DerivationError, match="adjoint"):
        g.slice(r, r.dims, "first", position_index=(2, slice(0, 1)))
    # An unbound branch can already have made the selection before meeting a bound pair.
    raw = g.contract(x, z, x.dims, "raw")
    first = g.slice(raw, raw.dims, "first", position_index=(2, slice(0, 1)))
    single = g.act(first, "tanh", "single")
    before = tuple(g.ops)
    for operands in ((s, single), (single, s)):
        with pytest.raises(DerivationError, match="axes|full pair layout"):
            g.add(*operands, "sum")
        assert "sum" not in g.tensors and tuple(g.ops) == before
    assert g.add(s, r, "sum") is g.tensors["sum"]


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


def test_pair_key_bound_cannot_substitute_equal_growth_for_the_finite_count():
    import torch
    from tensor_engine.lipschitz import certify
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.generality_probes import scores

    g = Graph()
    d = g.dim("d", base_size=1)
    x, memory, v = [g.input(n, d, encoding="dense") for n in ("x", "memory", "v")]
    q, k = (t.Input((t.B, axis, t.feature(d)), slot)
            for slot, axis in enumerate((t.P, t.Label("source", t.KEY))))
    product = t.Defn(scores(q, k))
    s = g.define(product, [x, memory], "full")
    result = g.attend(s, memory, "weighted")
    model = GraphModel(g, None, {}, Shape({"d": 1}, {}, {}))
    bounds = {"x": 1., "memory": 1., "v": 1.}
    certificate = certify(model, 2, bounds)
    ones = torch.ones(1, 2, 1)
    products = model.execute(s.producer, [ones, ones], 0)
    actual = model.execute(result.producer, [products, ones], 0)
    assert actual.max().item() == certificate.tensors["weighted"].size.evaluate({}) == 2
    g.counts.position_extents[("v", 1)] = (1, Mono())
    with pytest.raises(DerivationError, match="common finite"):
        g.attend(s, v, "singleton")
    g.counts.position_extents[("memory", 1)] = (3, Mono())
    with pytest.raises(DerivationError, match="common finite"):
        certify(model, 2, bounds)
    with pytest.raises(DerivationError, match="common finite"):
        g.define(product, [x, memory], "wrong")


def test_pair_certificate_cannot_ignore_hidden_entries_made_finite(monkeypatch):
    import torch
    from tensor_engine import core
    from tensor_engine.lipschitz import certify
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.generality_probes import scores

    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding="dense")
    q, k = (t.Input((t.B, axis, t.feature(d)), slot)
            for slot, axis in enumerate((t.P, t.Label("source", t.KEY))))
    s = g.define(t.Defn(scores(q, k)), [x, x], "scores")
    with monkeypatch.context() as patch:
        patch.setattr(s.producer, "pair_slots", ())
        with pytest.raises(DerivationError, match="bound pair axes"):
            certify(GraphModel(g, None, {}, Shape({"d": 1}, {}, {})), 2, {"x": .5})
    masked = g.keymask(s, "masked", "window", count=1)
    g.stop_gradient(masked, "held")
    model = GraphModel(g, None, {}, Shape({"d": 1}, {}, {}))
    assert "held" in certify(model, 2, {"x": .5}).tensors
    with monkeypatch.context() as patch:
        patch.setattr(masked, "producer", s.producer)
        with pytest.raises(DerivationError, match="live producer"):
            certify(model, 2, {"x": .5})
    with monkeypatch.context() as patch:
        patch.setattr(core, "_LIB", None)
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            certify(model, 2, {"x": .5})
    y = g.act(masked, "tanh", "released")
    model = GraphModel(g, None, {}, Shape({"d": 1}, {}, {}))
    data = torch.full((1, 2, 1), .5)
    raw = model.execute(s.producer, [data, data], 0)
    hidden = model.execute(masked.producer, [raw], 0)
    assert model.execute(y.producer, [hidden], 0).abs().max() == 1
    with pytest.raises(DerivationError, match="masked entries"):
        certify(model, 2, {"x": .5})


def test_pair_operands_cannot_gain_positions_or_features_from_a_fixed_table():
    from tests.generality_probes import scores
    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding="dense")
    q, k = (t.Input((t.B, axis, t.feature(d)), slot)
            for slot, axis in enumerate((t.P, t.Label("source", t.KEY))))
    product = t.Defn(scores(q, k))
    for j, table in enumerate(([[[1.], [1.], [1.]]], [[[1., 1., 1.]]])):
        shifted = g.offset(x, f"shift{j}", table="offset")
        shifted.producer.attrs["table_value"] = table
        with pytest.raises(DerivationError, match="not to expand"):
            g.define(product, [x, shifted], "wrong")
    shifted = g.offset(x, "scalar", value=1.)
    assert g.define(product, [x, shifted], "full").dims == ()


def test_pair_sum_requires_the_executed_feature_extent():
    from tests.generality_probes import scores
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    resized = g.spatial_transform(x, "resize", ("interpolate", 1.5), x.layout)
    q, k = (t.Input((t.B, axis, t.feature(d)), slot)
            for slot, axis in enumerate((t.P, t.Label("source", t.KEY))))
    product = t.Defn(scores(q, k))
    for other in (x, resized):
        with pytest.raises(DerivationError, match="feature extents"):
            g.define(product, [other, resized], "wrong")
    assert g.define(product, [x, x], "full").dims == ()


def test_pair_replay_checks_the_live_projection_prefix():
    from tensor_engine.defn.layout import require_pair_layouts
    g = Graph()
    h, d = g.dim("heads", width=1, base_size=8), g.dim("d", base_size=1)
    r, f = g.dim("input", base_size=2), g.dim("output", base_size=3)
    x = g.input("x", (h, d, r), encoding="dense")
    z = g.input("z", (d, h, r), encoding="dense")
    a = g.linear(x, f, "projection", over=(r,))
    key = t.Label("source", t.KEY)
    q, k = (t.Input((t.B, axis, *t.features(a.dims)), slot) for slot, axis in enumerate((t.P, key)))
    pairs = g.define(t.Defn(t.ein((t.B, t.P, key, t.feature(h)), q, k)), [a, a], "scores")
    with pytest.raises(DerivationError, match="full pair layout"):
        g.linear(pairs, f, "project", base_uses=2)
    assert "project" not in g.params and "project" not in g.base_uses
    w = g.linear(g.input("heads_in", h, encoding="dense"), f, "project").producer
    with pytest.raises(DerivationError, match="full pair layout"):
        g.linear(pairs, f, "shared", shared="project")
    assert w.param.init_use is w and not w.param.tied
    require_pair_layouts(g)
    a.producer.inputs = (z,)
    with pytest.raises(DerivationError, match="ordered feature axes"):
        require_pair_layouts(g)


def test_only_full_key_rows_supply_the_softmax_count():
    from types import SimpleNamespace
    import torch
    from tensor_engine.defn.layout import require_pair_layouts
    from tensor_engine.primitives import of

    g = Graph(seq=Mono.of(length=1))
    h, d = g.dim("heads", base_size=2), g.dim("d", base_size=4)
    xs = [g.input(n, (h, d), encoding="dense") for n in "qk"]
    key = t.Label("source", t.KEY)
    q, k = (t.Input((t.B, axis, *t.features((h, d))), slot) for slot, axis in enumerate((t.P, key)))
    scores = t.Defn(t.ein((t.B, t.P, key, t.feature(h)), q, k))
    s = g.define(scores, xs, "s")
    mapped = g.act(s, "tanh", "mapped")
    for j, cut in enumerate((slice(0, 1), slice(-1, None), slice(0, 2), slice(-2, None))):
        with pytest.raises(DerivationError, match="full pair layout"):
            g.slice(mapped, mapped.dims, f"slice{j}", position_index=(2, cut))
    with pytest.raises(DerivationError, match="full pair layout"):
        g.reshape(s, s.dims, "permuted", order=(2, 1, 0, 3))
    weights = t.softmax(t.Input(scores.out.labels, 0), key)
    op = g.define(t.Defn(weights), [mapped], "weights").producer
    ctx = SimpleNamespace(regime=lambda *args: None, require_le=lambda *args: None)
    assert of(op).forward(op, [Mono()], None, ctx) == [-g.counts.seq]
    logits = torch.zeros(1, 4, 4, 2)
    torch.testing.assert_close(of(op).run(op, [logits], None, None), torch.full_like(logits, .25))
    require_pair_layouts(g)
    with pytest.raises(DerivationError, match="parameter-gradient multiplicity"):
        g.gain(mapped, "temperature", ())
    assert "temperature" not in g.params
    switched = g.input("switched", (d, h), encoding="dense")
    s.producer.inputs = (switched, switched)
    with pytest.raises(DerivationError, match="ordered feature axes"):
        require_pair_layouts(g)


def test_pair_sum_refuses_sparse_value_coefficients_and_needs_core(monkeypatch):
    from tensor_engine import ADAM, core, derive_for
    from tensor_engine.objectives import CROSS_ENTROPY
    from tests.generality_probes import attention, scores

    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    inputs = [g.input(n, d, encoding="dense") for n in "qkv"]
    key = t.Label("source", t.KEY)
    q, k, v = (t.Input((t.B, axis, t.feature(d)), slot) for slot, axis in enumerate((t.P, key, key)))
    gated = attention(q, k, v)
    out = t.feature(d, "/out")
    readout = t.ein((t.B, t.P, out), gated, t.Param((out, t.feature(d))))
    two = g.slice(inputs[1], inputs[1].dims, "two", position_index=(1, slice(0, 2)))
    strided = g.slice(inputs[1], inputs[1].dims, "step", position_index=(1, slice(0, 4, 2)))
    view = g.spatial_transform(inputs[1], "view", ("roll", (1,), (1,)), input_shape=inputs[1].physical_layout)
    pairs = g.define(t.Defn(scores(q, k)), [inputs[0], view], "pairs")
    weights = g.act(g.scale(pairs, Mono(), "scaled", base_factor=.25), "sigmoid", "gate")
    # Every candidate producer must precede the reader, including when rewired.
    candidates = []
    for encoding in ("one_hot", "position_index"):
        sparse = g.input(encoding, d, encoding=encoding)
        candidates.append((sparse, g.stop_gradient(sparse, f"stopped_{encoding}")))
    dense = g.attend(weights, inputs[2], "dense")
    g.loss(g.linear(dense, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    reader = dense.producer
    # Appending a second reader must not reuse a preflight check invalidated upstream.
    source = g.act(inputs[2], "tanh", "source")
    g.attend(weights, source, "first")
    source.producer.inputs = (two,)
    with pytest.raises(DerivationError, match="current producer inputs"):
        g.attend(weights, source, "second")
    source.producer.inputs = (inputs[2],)
    for shortened in (two, strided):
        view.producer.inputs = (shortened,)
        with pytest.raises(DerivationError, match="current producer inputs"):
            derive_for(g, ADAM)
    with monkeypatch.context() as patch:
        patch.setattr(view, "producer", None)
        with pytest.raises(DerivationError, match="live producer"):
            derive_for(g, ADAM)
    view.producer.inputs = (inputs[1],)
    with monkeypatch.context() as patch:
        patch.setattr(pairs.producer, "pair_slots", ())
        with pytest.raises(DerivationError, match="bound pair axes"):
            derive_for(g, ADAM)
    for sparse, stopped in candidates:
        for value in (sparse, stopped):
            with pytest.raises(DerivationError, match="sparse contraction law"):
                g.define(t.Defn(readout), [*inputs[:2], value], "readout")
            assert "readout" not in g.tensors and "readout" not in g.params
            with pytest.raises(DerivationError, match="sparse contraction law"):
                g.attend(weights, value, f"split_{value.name}")
            reader.inputs = (weights, value)
            with pytest.raises(DerivationError, match="sparse contraction law"):
                derive_for(g, ADAM)
            reader.inputs = (weights, inputs[2])
    stream = g.stream(g.zero(inputs[2], "zero"), "stream", Mono.of(depth=1))
    g.residual(stream, sparse, "write")
    with pytest.raises(DerivationError, match="late stream reads"):
        g.define(t.Defn(readout), [*inputs[:2], stream], "late")
    before = tuple(g.ops)
    monkeypatch.setattr(core, "_LIB", None)
    for expr in (scores(q, k), t.red("sum", q.labels[-1:], t.co("mul", q, k)), gated):
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            g.define(t.Defn(expr), inputs, "unverified")
    assert tuple(g.ops) == before
    with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
        derive_for(g, ADAM)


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
    from tests.defn_corpus import ZOO, graph
    g = graph(ZOO["deep"])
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
