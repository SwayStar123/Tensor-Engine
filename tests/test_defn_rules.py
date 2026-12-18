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


def test_a_fold_that_adds_to_its_stream_counts_its_blocks_as_a_sum(monkeypatch):
    from tensor_engine.defn import bases, contractions, counts
    from tensor_engine.graph import SUMMED, Dim
    from tensor_engine.primitives import PRIMITIVES, of
    from tests.defn_corpus import write_fold
    g, op = _deep_residual()
    monkeypatch.setitem(vars(PRIMITIVES["residual"]), "defn", write_fold)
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


def test_a_fold_of_a_write_reads_as_the_residual(monkeypatch):
    """`rules.read` and `Graph.define` build the write's residual op (its branch the fold's second operand, the same
    depth)."""
    from tensor_engine.defn import fold, rules
    from tensor_engine.exponents import ONE
    from tensor_engine.primitives import PRIMITIVES, of
    from tests.defn_corpus import write_fold
    g, op = _deep_residual()
    monkeypatch.setitem(vars(PRIMITIVES["residual"]), "defn", write_fold)
    term = of(op).defn(op)
    out = term.out
    assert fold.write(out) == (out.step.args[1].args[0], None)
    reading = rules.read(out)
    assert [x.node.index for x in reading.operands] == [0, 1]
    built = reading.build(g, "refolded", ONE, *op.inputs).producer
    assert (built.kind, built.attrs["depth"], built.inputs) == ("residual", op.attrs["depth"], op.inputs)
    defined = g.define(term, op.inputs, "bound").producer      # binds under residual's hand rule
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


def test_zero_sums_hold_only_where_the_centred_term_is_scaled_alike_along_the_label():
    """`Primitive.fixed_sums`' derivation: x - mean x sums to 0 over its label, kept by factors constant along it, not by
    a factor varying along it (a gain) nor by squaring."""
    from tensor_engine.defn.structure import zero_sums
    *_, a = _repeated()
    i, j = a.labels[2:]
    centred = t.co("sub", a, t.red("mean", (j,), a))
    scale = t.co("rsqrt", t.red("mean", (j,), t.co("sq", centred)))
    assert zero_sums(centred) == zero_sums(t.co("mul", centred, scale)) == zero_sums(t.co("div", centred, scale)) == {j}
    assert not zero_sums(t.co("mul", centred, t.Param((j,))))
    assert not zero_sums(t.co("mul", centred, centred))
    assert zero_sums(t.co("mul", centred, t.Param((i,)))) == {j}
