"""Boundary tests for packet D. Until Queries lands, link only the new parser to the normal C shim."""
from unittest.mock import patch

import pytest

from tensor_engine import core
from tensor_engine.defn import meet_obligations as meets, memo, term
from tensor_engine.errors import DerivationError
from tensor_engine.graph import Graph
from tensor_engine.primitives import of
from tests.defn_corpus import corpus, graph

KINDS = ("concat", "contract", "depth_push", "depth_read", "depth_stack", "expand", "feature_reduce",
         "feature_softmax", "hyper_residual", "keymask", "mix", "pool", "position_reduce", "rope", "scan",
         "shortconv", "sink_softmax", "sinkhorn", "softmax", "spatial_pool", "spatial_transform", "unfold")


@pytest.fixture(scope="module")
def query():
    from tests.plants.hooks_D import native
    return native()


def test_corpus(query):
    seen = set()
    for name, (make, _, _) in corpus(KINDS).items():
        for op in graph(make).ops:
            if op.kind not in KINDS:
                continue
            seen.add(op.kind)
            old = of(op).dependence(op)
            got = meets.read(op, query)
            sites = got.require()
            with patch.object(core, "_LIB", None):
                baseline = of(op).dependence(op)
                top = meets.read(op, query)
            for field in ("pairs", "along", "uncorrelated", "layers", "across", "means"):
                assert set(getattr(old, field)) <= set(getattr(got, field)), (name, op.kind, field)
                assert set(getattr(baseline, field)) <= set(getattr(top, field)), (name, op.kind, field)
            with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
                top.require()
            assert old.weights is None
            if old.averaged is not None:
                row = got.require_row(-1)
                assert got.row_count(-1) == old.averaged
                assert tuple(op.inputs[i] for i in sites[row.logits].ports) == (old.logits,)
    assert seen == set(KINDS)


def _pair():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    y = g.input("y", d, encoding="dense")
    return g.add(x, y, "renamed").producer


def test_unknown_before_and_after_a_warm_native_read(query):
    with memo.scope():
        with patch.object(core, "_LIB", None):
            op = _pair()
            cold = meets.read(op, query)
        warm = meets.read(op, query)
        assert warm.require()[-1].ports == (0, 1)
        with patch.object(core, "_LIB", None):
            assert cold == meets.read(op, query)
        unknown = meets.read(op, lambda _: "?")
        for report, reason in ((cold, core.UNAVAILABLE.name), (unknown, "unsupported")):
            assert report.pairs == report.across == ((0, 1),)
            assert report.along == report.uncorrelated == ((0, 0), (1, 0))
            assert report.layers == report.means == (0, 1)
            with pytest.raises(DerivationError, match=reason):
                report.require()
        with pytest.raises(core.CoreError):
            meets.read(op, lambda text: query(text + " trailing"))


def test_permuted_alias_expands_to_a_real_consumer(query):
    from tensor_engine import provenance
    from tensor_engine.primitives.base import Dependence

    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    y = g.input("y", d, encoding="dense")
    x.layout = y.layout = ("batch", 2, d)
    parts = tuple(term.feature(d, str(i)) for i in range(3))
    joined = term.feature(g.dim("joined", width=1))
    inputs = [term.Input((term.B, term.P, label), i) for label, i in zip(parts, (2, 0, 1))]
    expr = term.move((term.B, term.P, joined), term.Cat(joined, parts), *inputs)
    op = g.define(term.Defn(expr), [y, x, x], "joint").producer
    assert op.inputs == (x, y, x)
    with patch.object(of(op), "dependence", return_value=Dependence(pairs=meets.read(op, query).pairs)):
        assert any(c.op == "joint" and c.sources == ("x",) for c in provenance.correlated_operands(g)[0])


def test_depth_partial_meeting_refuses_the_independent_rms(query):
    from tensor_engine.primitives.base import Dependence
    from tests.lipschitz_harness import build

    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    op = g.depth_read(g.depth_stack(x, "stack"), "read", partial=x).producer
    g.loss(g.linear(op.output, g.dim("out"), "W_out"))
    model = build(g)
    # Master reports no dependence, although the zero-query mean of (x, x) is x.
    assert "read" not in model.correlated
    assert model.predicted_rms(2)["read"] == pytest.approx([2 ** -0.5])
    got = meets.read(op, query)
    row = got.require_row(-1)
    assert got.require()[row.value].ports == (0, 1)
    assert any(isinstance(x, term.Param) for x in got.require()[row.logits].resources)
    with patch.object(of(op), "dependence", return_value=Dependence(pairs=got.pairs)):
        model = build(g)
        assert model.correlated["read"][0].sources == ("x",)
        with pytest.raises(DerivationError, match="correlated operands"):
            model.predicted_rms(2)


@pytest.mark.parametrize("growing", [False, True])
def test_shared_values_and_logits_keep_their_own_count(query, growing):
    from tensor_engine import provenance
    from tensor_engine.primitives.base import Dependence

    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    block = g.dim("r", compression=int(growing), base_size=3)
    op = g.pool(x, x, block, "avg", bias=False).producer
    got = meets.read(op, query)
    row = got.require_row(-1)
    assert got.row_count(-1) == block.size
    assert got.require()[row.logits].ports == (1,)
    assert got.require()[row.value].ports == (0,)
    binding = Dependence(pairs=got.pairs, averaged=got.row_count(-1), across=got.across)
    with patch.object(of(op), "dependence", return_value=binding):
        record = provenance.correlated_operands(g)[0][0]
        assert record.sources == ("x",)
        assert record.growing == (("compression",) if growing else ())


@pytest.mark.parametrize("same", [False, True])
def test_recurrence_memory_is_not_a_normalised_row(query, same):
    from tests.test_recurrence import _self_query_graph
    op = _self_query_graph(same).tensors["o"].producer
    got = meets.read(op, query)
    root = got.require()[-1]
    assert root.memory == of(op).dependence(op).averaged
    assert root.mixture is None and (0, 1) in got.across
    assert (op.inputs[0] is op.inputs[1]) == same
    assert set(root.ports) == set(range(len(op.inputs)))


def _read_term(op, out, query):
    with patch.object(of(op), "defn", return_value=term.Defn(out)):
        return meets.read(op, query)


def test_inner_row_with_the_weights_second_cannot_be_borrowed_by_the_outer_sum(query):
    op = _pair()
    f = term.feature(op.inputs[0].dims[0])
    labels = (term.P, f)
    x, y = (term.Input(labels, i) for i in range(2))
    inner = term.red("sum", (f,), term.co("mul", y, term.softmax(x, f)))
    got = _read_term(op, term.red("sum", (term.P,), inner), query)
    row = got.require_row(-2)
    assert row.axis == f
    assert got.require()[row.logits].ports == (0,)
    assert got.require()[row.value].ports == (1,)
    with pytest.raises(DerivationError, match="normalising axis"):
        got.require_row(-1)


def test_selectors_auxiliary_edges_and_repeated_ports(query):
    op = _pair()
    f = term.feature(op.inputs[0].dims[0])
    labels = (term.P, f)
    x, y = (term.Input(labels, i) for i in range(2))
    one, two = (term.Sel(labels, z, f, 1) for z in (x, y))
    for mask, ports in ((one, (0,)), (term.co("mul", one, two), (0, 1))):
        arg = term.Param(labels, differential=term.Draw(labels, lambda ctx, empty: empty))
        red = term.red("max", (f,), arg, first=mask)
        got = _read_term(op, red, query)
        site = got.require()[-1]
        assert site.ports == ports and site.over == (f,)
        assert tuple(type(t) for t in site.resources) == (term.Draw, term.Param)
    buf = term.Buf(labels, moving=True)
    total = term.red("sum", (term.P,), term.co("add", term.co("sq", x), buf))
    got = _read_term(op, total, query)
    assert got.require()[-1].resources == (buf,)
    assert got.means == (0,) and got.require()[-1].mixture is None


def test_linear_wire_and_warm_scope(query):
    op = _pair()
    leaf = term.Input((term.P,), 1)
    x = leaf
    for _ in range(1200):
        x = term.co("mul", x, x)
    with patch.object(of(op), "defn", return_value=term.Defn(x)), memo.scope():
        with patch.object(meets, "encode", wraps=meets.encode) as encode:
            got = meets.read(op, query)
            assert meets.read(op, query) is got
            encode.assert_called_once()
    assert len(got.require()) == 1201
    assert all(s.children == (i, i) and s.ports == (1,) for i, s in enumerate(got.require()[1:]))
    g = Graph()
    a, b = g.dim("rows"), g.dim("cols")
    x = g.input("x", (a, b), encoding="dense")
    op = g.sinkhorn(x, a, b, "balance", iters=20).producer
    sites = meets.read(op, query).require()
    assert tuple(s.node for s in sites) == term.walk(sites[-1].node)
    assert sum(len(s.children) for s in sites) <= 2 * len(sites)
    assert sites[-1].ports == (0,)
