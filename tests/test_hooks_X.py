"""Packet X: compare the unswitched readers against the shipped hooks and actual torch reads."""
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensor_engine import Graph, core, index_maps
from tensor_engine.defn import memo, read_image, reads, term
from tensor_engine.errors import DerivationError, UnlinkedAxes
from tensor_engine.primitives import of
from tests.defn_corpus import corpus, graph, grouped_rows, moves
from tests.test_primitive_hooks import ALLOWED


def _standalone(directory):
    """First-pass Linux fixture: link lean_cache's C output to the stock shim without changing Queries."""
    from tools import build_core

    base = build_core.FORMAL
    toolchain = (base / "lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    prefix = Path(os.getenv("ELAN_HOME", Path.home() / ".elan")) / "toolchains" / toolchain
    shim = directory / "shim.c"
    shim.write_text(build_core.SHIM.read_text().replace("Core_Api", "Core_ReadImage").replace(
        "te_core_call", "lp_TensorEngine_TensorEngine_Core_ReadImage_query"))
    with patch.object(build_core, "ROOT_MODULE", "TensorEngine.Core.ReadImage"):
        sources = [base / ".lake/build/ir" / (m.replace(".", "/") + ".c") for m in build_core.modules()]
    objects = []
    for src in [*sources, shim]:
        obj = directory / (src.name + ".o")
        subprocess.run(["gcc", "-c", "-fPIC", f"-I{prefix}/include", src, "-o", obj], check=True)
        objects.append(obj)
    library = directory / "image.so"
    subprocess.run(["g++", "-shared", "-o", library, *objects, *build_core._unix_link(prefix)], check=True)
    return library


@pytest.fixture(scope="module", autouse=True)
def _packet_core(tmp_path_factory):
    """Only until Queries dispatches read.image. Use the real Lean module, never a Python recogniser."""
    library = os.getenv("TE_READ_IMAGE") or _standalone(tmp_path_factory.mktemp("image"))
    with patch.object(core, "LIBRARY", Path(library)):
        packet = core._load()
    assert packet is not None
    request = core.request

    def dispatch(text):
        if text.startswith("read.image ") and core.available():
            with patch.object(core, "_LIB", packet):
                return request(text)
        return request(text)

    with patch.object(core, "request", dispatch):
        yield


def _equivalence(groups):
    # Master can give [out, in], [out, attr] separately instead of one class.
    classes = []
    for group in groups:
        merged = set(group)
        for old in classes.copy():
            if old & merged:
                classes.remove(old)
                merged |= old
        classes.append(merged)
    return set(map(frozenset, classes))


def _compare(op):
    old = of(op)
    image = read_image.read(op)
    before, after = old.index_map(op), image.index_map
    # Compare every field: widen may to top or preserve identity. Dropping detached
    # widens the VJP may. Only a verified direct permutation can add a row fact.
    for a, b in zip(before.inputs, after.inputs, strict=True):
        assert not b.detached or a.detached
        assert b.kind == "top" or (a.positions, a.keys) == ("identity", "identity")
        assert b in (index_maps.Map("top", "top"), index_maps.Map("top", "top", unsure=True, detached=a.detached),
                     index_maps.Map(unsure=True, detached=a.detached), index_maps.Map("top", "top", unsure=True),
                     index_maps.Map())
        if b == index_maps.Map():
            assert not a.unsure and not a.detached and after.uniform
    assert not before.indexed or after.indexed
    if after.uniform:
        assert after == index_maps.IndexMap((index_maps.Map(),), rows=1, uniform=True, origins=(0,))
        assert before.uniform and before.origins == after.origins
        if before.rows != after.rows:
            # Master sets rows before changing singleton-frame regroup to identity.
            # Execute every (channel,tap,position) of the real graph's order.
            assert before.rows is None and op.attrs["order"] == (0, 3, 1, 2)
            source = op.inputs[0].producer
            h, w = source.inputs[0].physical_layout[-2:]
            data = torch.arange(3 * h * w, dtype=torch.float).reshape(1, 3, h, w)
            x = of(source).run(source, [data], None, None).requires_grad_()
            sizes = dict(zip(op.output.dims, x.shape[1:3], strict=True))
            y = old.run(op, [x], None, SimpleNamespace(size=sizes.__getitem__))
            assert torch.equal(y, x.movedim(3, 1))
            (grad,) = torch.autograd.grad(y[:, 1].sum(), x)
            assert grad[..., 1].eq(1).all() and grad.sum() == grad[..., 1].numel()
    else:
        assert after == index_maps.IndexMap(after.inputs, rows=None, indexed=op.param is not None)
    hooks = ALLOWED["hooks"]
    if op.kind in hooks["local_along"]:
        for i, x in enumerate(op.inputs):
            for d in x.dims:
                previous = old.local_along(op, d, i)
                assert image.local_along(d, i) in (None, previous)
    if op.kind in hooks["keeps_entries"]:
        assert image.keeps_entries in (None, old.keeps_entries(op))
    if op.kind in ("reshape", "feature_reduce", "unfold"):
        try:
            expected = old.axis_links(op)
        except UnlinkedAxes:
            assert image.groups is None
        else:
            if image.groups is not None:
                assert _equivalence(image.groups) == _equivalence(expected)
            else:
                with pytest.raises(UnlinkedAxes):
                    read_image.axis_links(op)


def _unknown(op):
    im = read_image.read(op)
    assert im.index_map == replace(index_maps.unknown(op), indexed=op.param is not None)
    assert im.inputs == (read_image.Port(),) * len(op.inputs)
    assert im.product is im.keeps_entries is im.groups is None


def test_corpus():
    kinds = set(ALLOWED["hooks"]["index_map"])
    observed = set()
    for name, (make, _, _) in corpus(kinds).items():
        g = graph(make)
        with memo.scope():
            for op in g.ops:
                if op.kind not in kinds:
                    continue
                try:
                    _compare(op)
                    with patch.object(core, "_LIB", None):
                        _unknown(op)
                        baseline = of(op).index_map(op)
                        fallback = read_image.read(op).index_map
                        assert not baseline.indexed or fallback.indexed
                        for _, edge in zip(baseline.inputs, fallback.inputs, strict=True):
                            assert edge.kind == edge.keys == "top" and not edge.detached
                except Exception as error:
                    error.add_note(f"{name} / {op.kind} / {op.output.name}")
                    raise
                observed.add(op.kind)
    assert observed == kinds


def _product(g):
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    y = g.input("y", d, encoding="dense")
    return g.mul(x, y, "product").producer


def test_no_core_before_construction_and_after_read_and_present_unknown():
    with patch.object(core, "_LIB", None):
        op = _product(Graph())
        _unknown(op)
        with pytest.raises(UnlinkedAxes, match=core.UNAVAILABLE.name):
            read_image.axis_links(op)
    with memo.scope():
        assert read_image.read(op).product == (0, 1)
        with patch.object(core, "_LIB", None):
            _unknown(op)
    with patch.object(core, "ask", return_value="_"):
        _unknown(op)
        with pytest.raises(UnlinkedAxes, match="incomplete"):
            read_image.axis_links(op)
    with patch.object(core, "ask", side_effect=core.CoreError("protocol")):
        with pytest.raises(core.CoreError, match="protocol"):
            read_image.read(op)


def test_partial_zero_and_live_gates_do_not_infer_activity_from_missing_zero():
    op = _product(Graph())
    result = read_image.read(op)
    assert result.product == (0, 1)
    assert all(m.unsure for m in result.index_map.inputs)
    for gate in ([1., 0., 1.], [1., 1., 1.]):
        x = torch.ones(3, requires_grad=True)
        xs = [x, torch.tensor(gate)]
        y = of(op).run(op, xs, None, None)
        assert torch.equal(torch.autograd.grad(y.sum(), x)[0], xs[result.product[1]])
    reads, _ = index_maps.transfer(
        [index_maps.Input(m, 3, 3, x.dims) for m, x in zip(result.index_map.inputs, op.inputs)],
        3, op.output.dims, index_maps.ALL, 1)
    assert all(not r.some and not r.must and r.may is None for r in reads)


def test_placed_packed_channel_and_missing_layout():
    op = next(o for o in moves().ops if o.output.name == "packed")
    assert read_image.axis_links(op) == ((("out", 0), ("in", 0, 0)),)
    g = Graph()
    d, taps = g.dim("d"), g.dim("taps", base_size=4)
    x = g.input("x", d, encoding="dense")
    x.layout = None
    op = g.unfold(x, (d, taps), "unplaced", {"kind": "spatial", "kernel_size": 2}).producer
    assert x.physical_layout is None
    with pytest.raises(UnlinkedAxes):
        read_image.axis_links(op)


def test_repeated_axes_permuted_and_sliced():
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding="dense")
    x.layout = ("batch", 3, d, d)
    y = g.reshape(x, (d, d), "transpose", order=(0, 1, 3, 2))
    y.layout = x.layout
    with memo.scope():
        op = y.producer
        im = read_image.read(op)
        assert im.keeps_entries and im.local_along(d, 0) is None
        assert im.groups == ((("out", 0), ("in", 0, 1)), (("out", 1), ("in", 0, 0)))
        node = memo.term_for(of(op), op).out
        shape = dict(zip(node.labels, (1, 3, 2, 2)))
        q = dict(zip(node.labels, (0, 2, 0, 1)))
        port, point = read_image.pull(op, shape, q)
        assert port == 0
        data = torch.arange(12.).reshape(1, 3, 2, 2).requires_grad_()
        out = of(op).run(op, [data], None, SimpleNamespace(size=lambda d: d.base_size))
        cell = out[tuple(q.values())]
        idx = tuple(point[l] for l in node.args[0].labels)
        assert cell == data[idx] and cell != data[tuple(q.values())]
        assert torch.autograd.grad(cell, data)[0].nonzero().tolist() == [list(idx)]
    cut = g.slice(x, (d, d), "cut", position_index=(1, slice(1, 2))).producer
    assert read_image.read(cut).keeps_entries is None
    from tensor_engine.frontend import _Builder
    with patch.object(of(cut), "keeps_entries", lambda op: read_image.read(op).keeps_entries):
        assert "undeclared" in _Builder.added_table(cut.output)


def test_grouped_softmax_off_axis():
    for axis in (0, 1):
        op = grouped_rows(axis).ops[-1]
        image = read_image.read(op)
        assert image.local_along(op.inputs[0].dims[0], 0) is None
        xs = torch.zeros((6, 6, 1), requires_grad=True)
        grad, = torch.autograd.grad(of(op).run(op, [xs], None, None)[0, 0, 0], xs)
        assert grad.select(axis, 2).any()


def test_mask_rows_are_not_an_op_wide_visibility_claim():
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    keys = g.input("keys", d, encoding="dense")
    x.layout, keys.layout = ("batch", 3, d), ("batch", 2, d)
    scores = g.contract(x, keys, d, "scores", key_count=2)
    with memo.scope():
        for width, want in [(1, [(0,), (1,), ()]), (2, [(0,), (0, 1), (1,)])]:
            op = g.keymask(scores, f"w{width}", "window", count=width).producer
            mask = memo.term_for(of(op), op).out
            q, k = mask.args[0].labels
            sizes = {l: 1 for l in mask.labels} | {k: 2, q: 3}
            data = torch.ones(*(sizes[l] for l in mask.labels))
            values = of(op).run(op, [data], None, None)
            for i, support in enumerate(want):
                row = dict.fromkeys(mask.labels, 0) | {q: i}
                assert read_image.visible(op, k, sizes, row) == (0, support)
                assert torch.isfinite(values[0, i]).flatten().nonzero().flatten().tolist() == list(support)


def test_aliased_reordered_ports_and_detach(monkeypatch):
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    labels = (term.B, term.P, term.feature(d, ":renamed"))
    a, b = (term.Input(labels, i) for i in (1, 0))
    defn = term.Defn(term.co("mul", a, b))
    with pytest.raises(DerivationError, match="sharing a source"):
        g.define(defn, (x, x), "aliases")
    y = g.input("y", d, encoding="dense")
    op = g.define(defn, (x, y), "permuted").producer
    assert op.inputs == (y, x)
    # Graph.define expands into ordinary graph nodes. Also probe the incoming,
    # pre-expansion slot order at the same public reader.
    assert read_image.read(op).product == (0, 1)
    op = g.mul(x, x, "aliases").producer
    monkeypatch.setattr(of(op), "defn", lambda _: defn)
    assert read_image.read(op).product == (1, 0)
    defn = term.Defn(term.co("mul", term.Stop(a), b))
    image = read_image.read(op)
    assert image.product is None
    assert [m.detached for m in image.index_map.inputs] == [False, True]
    assert image.inputs[1].fixed == labels


def test_routed_selection_survives_only_at_its_own_digit(monkeypatch):
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine import Mono
    from tests.test_routing import _op_of, _reshaped_values
    monkeypatch.setattr(PRIMITIVES["reshape"], "local_along", lambda op, d, i: read_image.read(op).local_along(d, i))
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    e = g.dim("experts", base_size=8, experts=1, top=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, e, "router"), "sigmoid", "scores")
    projection = g.linear(x, (d, e), "proj")
    projection.layout = ("batch", g.counts.seq, d, e)
    values = g.reshape(projection, (e, d), "values", order=(0, 1, 3, 2))
    g.route(scores, values, e, g.dim("top", base_size=2, top=1), "routed")
    assert _op_of(g, "proj").attrs["support_over"] == e
    with pytest.raises(DerivationError, match="does not determine whether its input 0 keeps route"):
        _reshaped_values(None)


def test_shared_diamond_and_sinkhorn(monkeypatch):
    op = _product(Graph())
    src = of(op).defn(op).out
    for _ in range(512):
        src = term.co("add", src, src)
    definition = term.Defn(src)
    monkeypatch.setattr(of(op), "defn", lambda _: definition)
    g = Graph()
    d = g.dim("n", base_size=4)
    sk = g.sinkhorn(g.input("s", (d, d), encoding="dense"), d, d, "sink", iters=20).producer
    encode = reads.valued
    sizes = []

    def spy(op, defn, query):
        wire, labels = encode(op, defn, query)
        count = len(term.walk(defn.out))
        assert len(wire.split()) < 50 * count
        sizes.append(count)
        return wire, labels

    monkeypatch.setattr(reads, "valued", spy)
    with memo.scope():
        for o in (op, sk):
            cold = read_image.read(o)
            assert cold.index_map.inputs[0].positions == "identity"
            assert read_image.read(o) is cold
        assert sizes == [515, len(term.walk(of(sk).defn(sk).out))]
