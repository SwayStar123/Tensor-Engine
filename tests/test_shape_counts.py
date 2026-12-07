"""Executed shape counts, scatter bounds and whole-tensor RMS guards."""
import itertools
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import SGD, Graph, derive_for, parameterize, rules
from tensor_engine.assumptions import (Assumptions, CONCAT_SCATTER_COUNTS, NONEMPTY_SELECTION, REPEATED_SELECTION,
                                       SELECTION_ENERGY)
from tensor_engine.claims import attainment, coefficient_certificates as cert, positivity
from tensor_engine.claims.attainment import InitStructure, attains_table
from tensor_engine.claims.core import claims_used, regimes_read
from tensor_engine.claims.positivity import READINGS, SELECTION_KEYS
from tensor_engine.counts import Positions, position_counts
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.primitives import of
from tensor_engine.primitives.reshape import _empty_below, effective_selection
from tensor_engine.primitives.base import visible_keys
from tensor_engine.rulelang.lean import dispatch
from tensor_engine.torch_ops import indexed_bias
from tensor_engine.torch_model import GraphModel, Shape


@pytest.mark.parametrize("shared_keys", [False, True], ids=["self_attention", "broadcast_keys"])
def test_attention_position_counts_follow_queries(shared_keys):
    seq = Mono.of(seq=1)
    graph = Graph(seq=seq)
    heads, channels = graph.dim("heads", base_size=2), graph.dim("channels", base_size=1)
    q, k = [graph.input(name, (heads, channels), encoding="dense") for name in ("q", "k")]
    if shared_keys:
        k.layout = (1, 3, heads, channels)
    scores = graph.contract(q, k, over=channels, name="scores")
    probs = graph.softmax(scores, "probs", mask="none")
    graph.loss(probs)
    assert probs.physical_layout == ("batch", seq, 3 if shared_keys else seq, heads)
    assert position_counts(graph)[probs.name] == Positions(None, seq)
    model = GraphModel(graph, None, {}, Shape({"heads": 2, "channels": 1}, {}, {}))
    queries = torch.arange(16, dtype=torch.float64).reshape(2, 4, 2, 1) / 8
    keys = torch.arange(6, dtype=torch.float64).reshape(1, 3, 2, 1) / 4 if shared_keys else queries
    (out,), _ = model(None, inputs={"q": queries, "k": keys})
    expected = (queries.squeeze(-1).unsqueeze(2) * keys.squeeze(-1).unsqueeze(1)).softmax(dim=2)
    torch.testing.assert_close(out, expected)


def test_per_head_score_bias_accepts_canonical_recorded_scores():
    graph = Graph()
    heads, channels, rows = [graph.dim(name, base_size=n) for name, n in (("heads", 2), ("channels", 1), ("rows", 2))]
    q, k = [graph.input(name, (heads, channels), encoding="dense") for name in ("q", "k")]
    q.layout, k.layout = ("batch", 2, heads, channels), ("batch", 3, heads, channels)
    scores = graph.contract(q, k, over=channels, name="scores")
    table = ((0, -1, 1), (1, 0, -1))
    biased = graph.score_bias(scores, "biased", rows, table, (heads,))
    graph.freeze(biased.producer.param.name)
    masked = graph.keymask(biased, "window", "window", count=1)
    probs = graph.softmax(masked, "probs", mask="none")
    permuted = graph.reshape(scores, (heads,), "permuted", order=(0, 3, 1, 2))
    model = GraphModel(graph, None, {}, Shape({"heads": 2, "channels": 1, "rows": 2}, {}, {}))
    offset = torch.tensor([[1.0, 2.0], [-3.0, 4.0]])
    with torch.no_grad():
        model.params["biased__0"].copy_(offset)
    raw = model.execute(scores.producer, [torch.ones(3, 2, 2, 1), torch.ones(3, 3, 2, 1)], 0)
    out = model.execute(biased.producer, [raw], 0)
    expected = torch.stack((offset[0], torch.zeros(2), offset[1], offset[1], offset[0], torch.zeros(2)))
    torch.testing.assert_close(out - raw, expected.reshape(1, 2, 3, 2).expand_as(raw))
    assert not visible_keys(masked).empty and not probs.may_be_nonfinite
    weights = model.execute(probs.producer, [model.execute(masked.producer, [out], 0)], 0)
    torch.testing.assert_close(weights, torch.eye(2, 3).reshape(1, 2, 3, 1).expand_as(weights))
    with pytest.raises(DerivationError, match="scores in the physical layout"):
        graph.score_bias(permuted, "bad", rows, table, (heads,))
    with pytest.raises(ValueError, match="index table of shape"):
        indexed_bias(model.execute(permuted.producer, [raw], 0), offset, table)


def test_head_expansion_checks_the_executed_repeat_ratio():
    graph = Graph()
    groups, heads = graph.dim("groups", base_size=2), graph.dim("heads", base_size=4)
    keys = graph.input("keys", groups, encoding="dense")
    op = graph.expand(keys, (heads,), "heads", new=()).producer
    model = GraphModel(graph, None, {}, Shape({"groups": 2, "heads": 4}, {}, {}))
    value = torch.arange(6.0).reshape(1, 3, 2).requires_grad_()
    repeated = model.execute(op, [value], 0)
    torch.testing.assert_close(repeated, value.repeat_interleave(2, dim=-1))
    (grad,) = torch.autograd.grad(repeated.sum(), value)
    torch.testing.assert_close(grad, torch.full_like(value, 2))
    with pytest.raises(ValueError, match="expand feature extents differ from the build"):
        model.execute(op, [value[..., :1]], 0)


@pytest.mark.parametrize("index", [[0, 2, 1], [0, 2, 0], [-1, 1, 2]], ids=["distinct", "repeated", "may coincide"])
def test_a_repeated_position_selection_states_that_its_scatter_accumulates(index, monkeypatch):
    """`RESHAPE_BACKWARD_SCATTER` is the identity of an injective selection; a table naming a position twice
    accumulates the copies' gradients there (as executed, checked on `GraphModel`): the backward reads that bound
    (`RESHAPE_BACKWARD_REPEATED`) and the derivation states its attainment (`REPEATED_SELECTION`), read off the
    table."""
    graph = Graph()
    width, out = graph.dim("width", width=1), graph.dim("out")
    h = graph.linear(graph.input("x", graph.dim("feats"), encoding="dense"), width, "W_in")
    picked = graph.slice(h, (width,), "picked", position_index=(1, index))
    graph.loss(graph.linear(picked, out, "W_out"))
    d = derive_for(graph, SGD)
    distinct = len({i % 3 for i in index}) == len(index)
    assert (REPEATED_SELECTION in d.stated) == (not distinct)
    # its backward reads the repeated table's bound (claims.RESHAPE_BACKWARD_REPEATED), never the injective identity
    scatters = {"reshape_backward_scatter", "reshape_backward_repeated"} & set(d.claims_read)
    assert scatters == {"reshape_backward_scatter" if distinct else "reshape_backward_repeated"}
    shape = Shape({"feats": 2, "width": 4, "out": 3}, {"width": 1.0}, {}, base_seq=3)
    model = GraphModel(graph, d, parameterize(d, SGD), shape)
    x = torch.randn(2, 3, 4, requires_grad=True)
    gate = torch.randn(2, 3, 4)
    (model.execute(picked.producer, [x], 0) * gate).sum().backward()
    expected = torch.zeros_like(x).index_add_(1, torch.tensor(index) % 3, gate)
    torch.testing.assert_close(x.grad, expected)
    # the claim read, on the executed gradient: n ms(scatter) = m ms(dy) injective, <= r m ms(dy) for r repeats
    r = max(np.bincount(np.asarray(index) % 3))
    energy, bound = (x.grad ** 2).sum().item(), (gate ** 2).sum().item()
    if distinct:
        assert energy == pytest.approx(bound)
    else:
        assert energy <= r * bound
    if not distinct:
        monkeypatch.delitem(attainment.READINGS, positivity.REPEATED_KEY)
        without_reading = derive_for(graph, SGD)
        assert "reshape_backward_repeated" in without_reading.claims_read
        assert REPEATED_SELECTION not in without_reading.stated


@pytest.mark.parametrize("axis, growth", [(1, "width"), (0, "batch")], ids=["position", "batch"])
@pytest.mark.parametrize("index", [[0, 0], [0, 1], [0]], ids=["repeated", "injective", "singleton"])
def test_scatter_backward_reads_executed_cardinality(axis, growth, index):
    """Aligned gates distinguish scattering and summing copies, and the rule reads the build count."""
    graph = Graph(seq=Mono.of(width=1) if axis == 1 else ONE)
    d = graph.dim("d", base_size=3)
    x = graph.input("x", d, encoding="dense")
    op = graph.slice(x, (d,), "picked", position_index=(axis, index)).producer
    read, = rules.backward(op, [ONE], ONE, None, None, Assumptions())
    base = max(index) + 1
    reference = base if base > 1 else None
    aligned = math.sqrt(sum(index.count(i)**2 for i in set(index)))
    for n in (base, 8, 32):
        ratios = {growth: n / base}
        model = GraphModel(graph, None, {}, Shape({"d": 3}, ratios, {}, base_seq=reference, base_batch=reference))
        shape = [1, 1, 3]
        shape[axis] = n
        value = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
        selected = model.execute(op, [value], 0)
        gate = torch.ones_like(selected)
        grad, = torch.autograd.grad(selected, value, gate)
        ratio = (grad.square().mean() / gate.square().mean()).sqrt().item()
        assert ratio == pytest.approx(aligned / math.sqrt(n))
        assert ratio / (aligned / math.sqrt(base)) == pytest.approx(read.value(ratios))
        if n > base:
            with pytest.raises(ValueError, match=rf"selected axis {axis} has extent {base}, expected {n}$"):
                model.execute(op, [value.narrow(axis, 0, base)], 0)


@pytest.mark.parametrize("axis", [0, 1], ids=["batch", "position"])
@pytest.mark.parametrize("n", [4, 16])
def test_concat_and_scatter_require_fixed_reference_counts(axis, n):
    graph = Graph(seq=ONE)
    graph.batch = ONE
    d = graph.dim("width", width=1, base_size=1)
    long, short = [graph.input(name, d, encoding="dense") for name in ("long", "short")]
    layout = list(short.layout)
    layout[axis] = 1
    short.layout = tuple(layout)
    cat = graph.concat([long, short], (d,), "cat", along="positions", physical_axis=axis).producer
    picked = graph.slice(long, (d,), "picked", position_index=(axis, [0])).producer
    joined_dim = graph.dim("features", width=1, base_size=2)
    broadcast = graph.concat([short, long], (joined_dim,), "broadcast").producer
    a = Assumptions()
    assert rules.forward(cat, [ONE, ONE], None, SimpleNamespace(assumptions=a)) == [ONE, ONE]
    assert rules.backward(picked, [ONE], ONE, None, None, a) == [ONE]

    shape = [1, 1, n]
    shape[axis] = n
    value = torch.full(shape, 1 / n, dtype=torch.float64, requires_grad=True)
    singleton = torch.ones((1, 1, n), dtype=value.dtype)
    model = GraphModel(graph, None, {}, Shape({"width": 1, "features": 2}, {"width": n}, {}))
    for op, xs, label in ((cat, [value, singleton], f"concat axis {axis}"),
                          (picked, [value], f"selected axis {axis}"),
                          (broadcast, [singleton, value], "concat broadcast axis")):
        with pytest.raises(ValueError, match=rf"{label} has no declared reference extent"):
            model.execute(op, xs, 0)

    model._guard_shape_counts = False  # The frontend's unscaled path exposes the count mismatch.
    joined = model.execute(cat, [value, singleton], 0)
    selected = model.execute(picked, [value], 0)
    grad, = torch.autograd.grad(selected.sum(), value)
    assert joined.square().mean().sqrt().item() == pytest.approx(n**-0.5)
    assert grad.square().mean().sqrt().item() == pytest.approx(n**-0.5)


def test_shape_rms_requires_positive_reference_and_whole_counts():
    graph = Graph(seq=ONE)
    d, copies = graph.dim("d", base_size=1), graph.dim("copies", base_size=2)
    x = graph.input("x", d, encoding="dense")
    selected = graph.slice(x, (d,), "selected", position_index=(1, slice(None, 1))).producer
    regrouped = graph.reshape(x, (d,), "regrouped").producer
    expanded = graph.expand(x, (copies, d), "expanded", new=(0,)).producer
    base = {"d": 1, "copies": 2}
    with pytest.raises(ValueError, match="nonpositive reference extent 0"):     # refused as the model is built
        GraphModel(graph, None, {}, Shape(base, {}, {}, base_seq=0))
    model = GraphModel(graph, None, {}, Shape(base, {}, {}, base_seq=1))
    for shape in ((1, 0, 1), (0, 1, 1)):
        model._guard_shape_counts = True
        empty = torch.empty(shape, requires_grad=True)
        for op in (selected, regrouped, expanded):
            with pytest.raises(ValueError, match="RMS requires a nonempty input"):
                model.execute(op, [empty], 0)
        model._guard_shape_counts = False
        output = model.execute(selected, [empty], 0)
        grad, = torch.autograd.grad(output.sum(), empty)
        assert output.square().mean().isnan() and grad.square().mean().isnan()


def test_scatter_backward_refuses_unrecorded_axis_cardinality():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    x.layout = None
    op = graph.slice(x, (d,), "picked", position_index=(1, [0, 0])).producer
    with pytest.raises(DerivationError, match="executed scatter cardinality ratio is undetermined"):
        rules.backward(op, [ONE], ONE, None, None, Assumptions())


def test_signed_table_aliases_after_a_feature_crop():
    graph = Graph()
    width, six, two = graph.dim("n", width=1, base_size=2), graph.dim("six", base_size=6), graph.dim("two", base_size=2)
    x = graph.input("x", (width, six), encoding="dense")
    op = graph.slice(x, (width, two), "picked", select={1: (0, 0.5)}, position_index=(3, [-1, 2])).producer
    with claims_used() as used:
        read, = rules.backward(op, [ONE], ONE, None, None, Assumptions())
    assert {c.name for c in used} == {"reshape_backward_repeated"}
    assert REPEATED_SELECTION in InitStructure(graph, frozenset(), {}).charged()

    retained = []
    for n in (2, 8, 32):
        model = GraphModel(graph, None, {}, Shape({"n": 2, "six": 6, "two": 2}, {"width": n / 2}, {}))
        value = torch.zeros((1, 1, n, 6), dtype=torch.float64, requires_grad=True)
        selected = model.execute(op, [value], 0)
        gate = torch.tensor([1, -1 + 1 / n], dtype=value.dtype).expand_as(selected)
        grad, = torch.autograd.grad(selected, value, gate)
        expected = torch.zeros_like(value)
        expected[..., 2] = 1 / n
        torch.testing.assert_close(grad, expected)
        retained.append((grad.square().sum() / gate.square().sum()).item())
        assert retained[-1] == pytest.approx((1 / n**2) / (1 + (1 - 1 / n)**2))
        assert read.value({"width": n / 2}) == 1
    assert retained[-1] < retained[0] / 100


@pytest.mark.parametrize("table", [[0, 1], [0, 0]], ids=["injective", "repeated"])
def test_selection_forward_and_delta_read_whole_tensor_energy(table):
    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=1)
    x = graph.input("x", d, encoding="dense")
    op = graph.slice(x, (d,), "picked", position_index=(1, table)).producer
    ctx = SimpleNamespace(assumptions=Assumptions())
    assert SELECTION_ENERGY in InitStructure(graph, frozenset(), {}).charged()
    readings = []
    for key, call in zip(SELECTION_KEYS, (lambda: rules.forward(op, [ONE], None, ctx),
                                         lambda: rules.delta(op, [ONE], [ONE], None, ctx))):
        with claims_used() as used:
            read, = call()
        assert {c.name for c in used} == {key[2]}
        assert attains_table()[key][0] == "conditional"
        assert READINGS[key] is SELECTION_ENERGY
        readings.append(read)
    base_gain = math.sqrt(4 * table.count(0) / len(table))
    for n in (4, 16):
        model = GraphModel(graph, None, {}, Shape({"d": 1}, {"width": n}, {}))
        value = torch.zeros((1, n, 1), dtype=torch.float64)
        value[:, 0] = math.sqrt(n)
        selected = model.execute(op, [value], 0)
        missed = model.execute(op, [value.roll(2, dims=1)], 0)
        assert missed.count_nonzero() == 0
        for output, read in zip((selected, selected - missed), readings):
            gain = (output.square().mean() / value.square().mean()).sqrt().item()
            assert gain == pytest.approx(math.sqrt(n * table.count(0) / len(table)))
            assert gain / base_gain == pytest.approx(read.value({"width": n / 4}))


def test_a_selection_reading_reaches_a_branch_joined_after_it():
    """W_b's gradient reads the selection's value through the product it joins: the reading's premise is on W_b's
    rule as on W_in's and W_out's, though W_b is neither upstream of the selection nor a reader of it."""
    g = Graph(seq=Mono.of(width=1))
    d, h = g.dim("d", base_size=4), g.dim("h", width=1)
    x, z = (g.input(name, d, encoding="dense") for name in ("x", "z"))
    z.layout = ("batch", 2, d)
    picked = g.slice(g.linear(x, h, "W_in"), (h,), "picked", position_index=(1, [0, 1]))
    g.loss(g.linear(g.mul(picked, g.linear(z, h, "W_b"), "joined"), g.dim("out", base_size=4), "W_out"))
    derived = derive_for(g, SGD)
    assert SELECTION_ENERGY in derived.stated
    rendered = parameterize(derived, SGD)
    assert {name for name in rendered if SELECTION_ENERGY in rendered[name].assumes} == {"W_in", "W_b", "W_out"}


def _assert_selection_rms_undetermined(graph, op):
    a = Assumptions()
    ctx = SimpleNamespace(assumptions=a)
    for call in (lambda: rules.forward(op, [ONE], None, ctx),
                 lambda: rules.delta(op, [ONE], [ONE], None, ctx),
                 lambda: rules.backward(op, [ONE], ONE, None, None, a)):
        with pytest.raises(DerivationError, match="executed (selection|scatter) cardinality ratio is undetermined"):
            call()
    assert SELECTION_ENERGY not in InitStructure(graph, frozenset(), {}).charged()


def test_a_slice_that_can_become_empty_has_no_rms_rule():
    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=3)
    x = graph.input("x", d, encoding="dense")
    op = graph.slice(x, (d,), "picked", position_index=(1, slice(-1, 2))).producer
    model = GraphModel(graph, None, {}, Shape({"d": 3}, {}, {}))
    assert model.execute(op, [torch.ones(1, 2, 3)], 0).shape == (1, 1, 3)
    with pytest.raises(ValueError, match="reshape RMS requires a nonempty output"):
        model.execute(op, [torch.ones(1, 8, 3)], 0)
    model._guard_shape_counts = False
    empty = model.execute(op, [torch.ones(1, 8, 3)], 0)
    assert empty.shape == (1, 0, 3) and empty.square().mean().isnan()
    _assert_selection_rms_undetermined(graph, op)


@pytest.mark.parametrize("index,small", [(slice(2, None), 2), (slice(2, -1), 3)], ids=["tail", "inner"])
def test_a_position_slice_empty_only_at_small_extents_derives_and_the_executor_refuses_them(index, small):
    """slice(2, None) and slice(2, -1) keep n - 2 and n - 3 of n positions: their rule reads the extent's growth under
    `NONEMPTY_SELECTION` where the base extent is not declared, carried by the parameters on both sides; a build at an
    extent they empty is refused, and so is a graph declaring such a base; a slice empty at every extent has no
    rule."""
    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=3)
    x = graph.input("x", d, encoding="dense")
    op = graph.slice(x, (d,), "tail", position_index=(1, index)).producer
    for n in (8, small):
        shape = Shape({"d": 3}, {}, {}, base_seq=n)
        if n > small:
            model = GraphModel(graph, None, {}, shape)
            assert model.execute(op, [torch.ones(1, n, 3)], 0).shape == (1, len(range(n)[index]), 3)
            continue
        with pytest.raises(ValueError, match=f"keeps no entries at the reference's extent {n}"):
            GraphModel(graph, None, {}, shape)
        scaled = Shape({"d": 3}, {"width": 4}, {}, base_seq=n)     # its build's extent 4n keeps entries
        with pytest.raises(ValueError, match=f"keeps no entries at the reference's extent {n}"):
            GraphModel(graph, None, {}, scaled)
    with pytest.raises(ValueError, match="keeps no entries at the reference's extent 1"):   # none given: the unit one
        GraphModel(graph, None, {}, Shape({"d": 3}, {}, {}))
    selection = effective_selection(op)
    assert selection is not None and selection.input == selection.output == Mono.of(width=1) + d.size
    assert selection.may_empty
    kept = derive_for(_trained_slice(index, small + 1), SGD, init_independent_of=("depth",))
    assert NONEMPTY_SELECTION not in kept.stated            # a declared base it keeps entries at
    with pytest.raises(DerivationError, match="keeps no entries at the base build"):
        _trained_slice(index, small)                        # refused as the graph is built
    derived = derive_for(_trained_slice(index, None), SGD, init_independent_of=("depth",))
    rendered = parameterize(derived, SGD)
    assert all(NONEMPTY_SELECTION in rendered[name].assumes for name in ("W_in", "W_out"))
    empty = Graph(seq=Mono.of(width=1))
    e = empty.dim("d", base_size=3)
    never = empty.slice(empty.input("x", e, encoding="dense"), (e,), "never", position_index=(1, slice(3, 2))).producer
    _assert_selection_rms_undetermined(empty, never)


def test_slice_emptiness_below_its_settled_extent_matches_every_extent():
    """`_empty_below` reads only the breaks where n passes |start| or |stop|: it agrees with every extent below the
    settled one, and a far stop (`[:10**9]`, an entry kept at every extent) costs no scan."""
    values = [None, *range(-6, 7)]
    for start, stop, step in itertools.product(values, values, (None, 1, 2, 3, -1, -2)):
        index = slice(start, stop, step)
        settled = 1 + abs(start or 0) + abs(stop or 0)
        assert _empty_below(index, settled) == any(not range(n)[index] for n in range(1, settled)), index
    for stop in (10**9, np.int64(2**63 - 1)):      # an np.int64 bound read as a Python int: no overflow
        graph = Graph(seq=Mono.of(width=1))
        d = graph.dim("d", base_size=3)
        far = graph.slice(graph.input("x", d, encoding="dense"), (d,), "far", position_index=(1, slice(None, stop)))
        assert not effective_selection(far.producer).may_empty


def _trained_slice(index, base) -> Graph:
    """W_out(slice(W_in x)) over a growing length, its base ``base`` declared (None: undeclared)."""
    g = Graph(seq=Mono.of(width=1))
    x = g.input("x", g.dim("in"), encoding="dense")
    if base is not None:
        x.layout = ("batch", g.dim("length", width=1, base_size=base), *x.dims)
    h = g.linear(x, g.dim("h", width=1), "W_in")
    g.loss(g.linear(g.slice(h, h.dims, "tail", position_index=(1, index)), g.dim("out"), "W_out"))
    return g


def test_selection_uses_its_fixed_traced_reference_extent():
    graph = Graph()
    d = graph.dim("d", base_size=1)
    x = graph.input("x", d, encoding="dense", positions=(4, ONE))
    op = graph.slice(x, (d,), "picked", position_index=(1, slice(1, 3))).producer
    with claims_used() as used:
        assert rules.backward(op, [ONE], ONE, None, None, Assumptions()) == [ONE]
    assert {c.name for c in used} == {"reshape_backward_scatter"}
    model = GraphModel(graph, None, {}, Shape({"d": 1}, {}, {}))
    value = torch.arange(4.0).reshape(1, 4, 1).requires_grad_()
    selected = model.execute(op, [value], 0)
    torch.testing.assert_close(selected, value[:, 1:3])
    (grad,) = torch.autograd.grad(selected.sum(), value)
    torch.testing.assert_close(grad.flatten(), torch.tensor([0.0, 1.0, 1.0, 0.0]))
    with pytest.raises(ValueError, match="selected axis 1 has extent 3, expected 4"):
        model.execute(op, [value[:, :3]], 0)


@pytest.mark.parametrize("own", [True, False], ids=["own_positions", "extent_only"])
def test_an_input_of_its_own_positions_is_selected_at_their_extent(own):
    """An input declared on its own positions (`Graph.input`'s ``positions``: an encoder's memory) is laid out on them,
    so a selection reads its extent (6), not the sequence's (4). Negative control: its extent recorded in
    `position_extents` alone leaves it laid out on the sequence's positions, which the selection then reads."""
    graph = Graph()
    d = graph.dim("d", base_size=1)
    x = graph.input("x", d, encoding="dense", positions=(6, ONE) if own else None)
    if not own:
        graph.position_extents[("x", 1)] = (6, ONE)
    assert x.layout[1] == (("input", "x", 1) if own else graph.seq)
    op = graph.slice(x, (d,), "picked", position_index=(1, slice(0, 1))).producer
    model = GraphModel(graph, None, {}, Shape({"d": 1}, {}, {}, base_seq=4))
    value = torch.randn(1, 6, 1)
    if own:
        torch.testing.assert_close(model.execute(op, [value], 0), value[:, :1])
    else:
        with pytest.raises(ValueError, match="selected axis 1 has extent 6, expected 4"):
            model.execute(op, [value], 0)


def test_rounded_feature_crop_at_the_reference_build_has_no_rms_rule():
    graph = Graph()
    source = graph.dim("source", width=1, base_size=1)
    target = graph.dim("target", width=1, base_size=1)
    x = graph.input("x", source, encoding="dense")
    op = graph.slice(x, (target,), "cropped", select={0: (0, 0.5)}).producer
    shape = Shape({"source": 1, "target": 1}, {"width": 1}, {})
    for ratio in (2, 1):         # ratio 2 keeps an entry, but the reference build's crop is empty
        with pytest.raises(ValueError, match="feature crop selects no entries at the reference's extent 1"):
            GraphModel(graph, None, {}, Shape(shape.base, {"width": ratio}, {}))
    model = GraphModel(graph, None, {}, Shape({"source": 2, "target": 1}, {"width": 2}, {}))
    with pytest.raises(ValueError, match="cropped feature extents differ from the build"):
        model.execute(op, [torch.ones(1, 1, 2)], 0)
    _assert_selection_rms_undetermined(graph, op)


def test_a_feature_crop_empty_only_at_the_reference_build_is_refused_at_every_ratio():
    """[1/3, 2/3) of a width-scaled dim whose bases (2, then 1) only the Shape gives: ratio 2 keeps two entries, the
    target's extent, but at ratio 1 both ends round to 1; the build is refused at either ratio."""
    graph = Graph()
    x = graph.input("x", graph.dim("source", width=1), encoding="dense")
    graph.slice(x, (graph.dim("target", width=1),), "cropped", select={0: (Fraction(1, 3), Fraction(2, 3))})
    for ratio in (2, 1):
        with pytest.raises(ValueError, match="feature crop selects no entries at the reference's extent 2"):
            GraphModel(graph, None, {}, Shape({"source": 2, "target": 1}, {"width": ratio}, {}))


@pytest.mark.parametrize("stop", [1, 2])
def test_crop_preserves_the_extent_for_a_second_selection(stop):
    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=2)
    x = graph.input("x", d, encoding="dense")
    cropped = graph.slice(x, (d,), "crop", position_index=(1, slice(0, stop)))
    index = [-1, 0]
    op = graph.slice(cropped, (d,), "picked", position_index=(1, index)).producer
    extent = 1 if stop == 1 else ("slice", x.physical_layout[1], None, stop, None)
    assert cropped.physical_layout == ("batch", extent, d)
    with claims_used() as used:
        assert rules.backward(op, [ONE], ONE, None, None, Assumptions()) == [ONE]
    assert {c.name for c in used} == {"reshape_backward_repeated"}
    for n in (1, 8):
        model = GraphModel(graph, None, {}, Shape({"d": 2}, {"width": n}, {}))
        value = torch.randn(1, n, 2, requires_grad=True)
        picked = model.execute(op, [model.execute(cropped.producer, [value], 0)], 0)
        torch.testing.assert_close(picked, value[:, :stop][:, index])
        grad, = torch.autograd.grad(picked.sum(), value)
        expected = torch.zeros_like(value).index_add_(1, torch.tensor(index) % min(n, stop), torch.ones_like(picked))
        torch.testing.assert_close(grad, expected)


def test_selection_cannot_copy_coefficient_certificate_moments_or_readout_source():
    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=1)
    x = graph.input("x", d, encoding="dense")
    source = graph.bias(x, "bias")
    graph.freeze("bias")
    plain = graph.reshape(source, (d,), "plain")
    op = graph.slice(source, (d,), "picked", position_index=(1, [0, 1])).producer
    for n in (4, 16):
        model = GraphModel(graph, None, {}, Shape({"d": 1}, {"width": n}, {}))
        value = torch.zeros(1, n, 1, dtype=torch.float64)
        value[:, 0] = math.sqrt(n)
        selected = model.execute(op, [value.requires_grad_()], 0)
        assert value.square().mean().item() == pytest.approx(1)
        assert selected.square().sum().item() == pytest.approx(value.square().sum().item())
        assert selected.square().mean().sqrt().item() == pytest.approx(math.sqrt(n / 2))
        gate = torch.ones_like(selected)
        grad, = torch.autograd.grad(selected, value, gate)
        assert gate.square().mean().item() == 1
        assert grad.square().mean().sqrt().item() == pytest.approx(math.sqrt(2 / n))
        assert grad.count_nonzero().item() == 2
    unit = cert.C(1)
    reading = cert.Reading(unit, unit, unit, "deterministic")
    assert cert._readout_source(SimpleNamespace(inputs=(plain,))) == (source.producer, [])
    readout = SimpleNamespace(inputs=(op.output,))
    for result in (cert._forward(op, [reading], None), cert._backward(op, 0, reading, {}, None),
                   cert._readout_source(readout)):
        assert isinstance(result, cert.Unavailable)
        assert "reshape selection" in result.reason


def concat_count_graph(mode):
    """Matching, unequal, broadcast and position counts for executed and Lean rule controls."""
    width = Mono.of(width=1)
    graph = Graph(seq=width if mode in ("broadcast", "positions") else ONE)
    one = graph.dim("one", base_size=1)
    if mode == "positions":
        long, short = [graph.input(name, one, encoding="dense") for name in ("long", "short")]
        short.layout = ("batch", 1, one)
        graph.loss(graph.concat([long, short], (one,), "cat", along="positions", physical_axis=1))
        return graph
    second = graph.dim("wide", width=1, base_size=1) if mode == "unequal" else one
    joined = graph.dim("joined", base_size=2, width=int(mode == "unequal"))
    first = graph.input("first", one, encoding="dense")
    other = graph.input("other", second, encoding="dense")
    if mode == "broadcast":
        first.layout = ("batch", 1, one)
    graph.loss(graph.concat([first, other], (joined,), "cat"))
    return graph


@pytest.mark.parametrize("mode", ["unequal", "broadcast"])
def test_concat_backward_bounds_the_executed_slice_and_copy_sum(mode):
    broadcast = mode == "broadcast"
    graph = concat_count_graph(mode)
    op = graph.loss_inputs[0].producer
    a = Assumptions(gradient_scale="init")
    with claims_used() as used, regimes_read(2) as log:
        first_scale, _ = rules.backward(op, [ONE, ONE], ONE, None, None, a)
    assert {c.name for c in used} == {"concat_backward_scatter"}
    assert set(log) == {(0, CONCAT_SCATTER_COUNTS), (1, CONCAT_SCATTER_COUNTS)}
    if not broadcast:
        model = GraphModel(graph, None, {}, Shape({"one": 1, "wide": 0, "joined": 2}, {"width": 1}, {}))
        with pytest.raises(ValueError, match="wide has nonpositive reference extent 0"):
            model.execute(op, [torch.ones(1, 1, 1)] * 2, 0)
    for n in (2, 9, 32):
        sizes = {"one": 1, "joined": 2} if broadcast else {"one": 1, "wide": n, "joined": n + 1}
        model = GraphModel(graph, None, {}, Shape(sizes, {"width": n if broadcast else 1}, {}))
        x = torch.ones(1, 1, 1, dtype=torch.float64, requires_grad=True)
        y = torch.zeros((1, n, 1) if broadcast else (1, 1, n), dtype=x.dtype)
        output = model.execute(op, [x, y], 0)
        assert output.square().mean().sqrt().item() == pytest.approx(1 / math.sqrt(2 if broadcast else n + 1))
        gate = torch.ones_like(output) if broadcast else torch.zeros_like(output)
        if not broadcast:
            gate[..., 0] = math.sqrt(n + 1)
        grad, = torch.autograd.grad(output, x, gate)
        assert gate.square().mean().item() == pytest.approx(1)
        assert grad.item() == pytest.approx(n if broadcast else math.sqrt(n + 1))
        ratio = grad.item() if broadcast else grad.item() * math.sqrt(n / (n + 1))
        assert ratio == pytest.approx(first_scale.value({"width": n}))
        if broadcast:
            enlarged = y.repeat(1, n, 1)
            with pytest.raises(ValueError, match=rf"concat broadcast axis has extent {n ** 2}, expected {n}$"):
                model.execute(op, [x, enlarged], 0)


def test_feature_concat_counts_implicit_batch_copies():
    graph = Graph()
    feature, joined = graph.dim("feature", base_size=1), graph.dim("joined", base_size=2)
    x, y = [graph.input(name, feature, encoding="dense") for name in ("x", "y")]
    x.layout = (2, feature)
    y.layout = ("batch", 2, feature)
    op = graph.concat([x, y], (joined,), "concat").producer
    first, second = rules.backward(op, [ONE, ONE], ONE, None, None, Assumptions())
    assert first == graph.batch and second == ONE
    model = GraphModel(graph, None, {}, Shape({"feature": 1, "joined": 2}, {"batch": 4}, {}, base_batch=1))
    shared = torch.ones(2, 1, requires_grad=True)
    per_batch = torch.zeros(4, 2, 1)
    result = model.execute(op, [shared, per_batch], 0)
    torch.testing.assert_close(result[..., 0], torch.ones(4, 2))
    (grad,) = torch.autograd.grad(result.sum(), shared)
    torch.testing.assert_close(grad, torch.full_like(shared, 4))
    with pytest.raises(ValueError, match="concat broadcast axis has extent 3, expected 4"):
        model.execute(op, [shared, per_batch[:3]], 0)


def test_position_concat_forward_delta_and_training_read_whole_tensor_shares():
    width = Mono.of(width=1)
    graph = concat_count_graph("positions")
    op = graph.loss_inputs[0].producer
    a = Assumptions()
    ctx = SimpleNamespace(assumptions=a)
    scales = [-width, ONE]
    with claims_used() as used:
        forward = rules.forward(op, scales, None, ctx)
        delta = rules.delta(op, scales, scales, None, ctx)
    assert {c.name for c in used} == {"concat_forward"}
    with claims_used() as used:
        grads = rules.backward(op, scales, ONE, None, None, a)
    assert {c.name for c in used} == {"concat_backward_scatter"}
    assert grads == rules.backward(op, scales, ONE, None, None, Assumptions(gradient_scale="init"))
    for n in (4, 16):
        model = GraphModel(graph, None, {}, Shape({"one": 1}, {"width": n}, {}))
        parts = [torch.full((1, n, 1), 1 / n, dtype=torch.float64),
                 torch.ones(1, 1, 1, dtype=torch.float64, requires_grad=True)]
        with pytest.raises(ValueError, match=rf"concat axis 1 has extent {n ** 2}, expected {n}$"):
            model.execute(op, [parts[0].repeat(1, n, 1), parts[1]], 0)
        changed = model.execute(op, parts, 0)
        change = changed - model.execute(op, [torch.zeros_like(part) for part in parts], 0)
        for value, exponents in ((changed, forward), (change, delta)):
            rms = value.square().mean().sqrt().item()
            assert rms == pytest.approx(1 / math.sqrt(n))
            assert rms == pytest.approx(max(e.value({"width": n}) for e in exponents))
        gate = torch.zeros_like(changed)
        gate[:, -1] = math.sqrt(n + 1)
        grad, = torch.autograd.grad(changed, parts[1], gate)
        assert gate.square().mean().item() == pytest.approx(1)
        assert grad.item() == pytest.approx(math.sqrt(n + 1))
        assert grad.item() * math.sqrt(n / (n + 1)) == pytest.approx(grads[1].value({"width": n}))


def _rms_reads(op, scales):
    ctx = SimpleNamespace(assumptions=Assumptions())
    return (lambda: rules.forward(op, scales, None, ctx), lambda: rules.delta(op, scales, scales, None, ctx))


@pytest.mark.parametrize("reader", ["reshape", "expand", "concat"])
@pytest.mark.parametrize("n", [4, 16])
def test_shape_rules_read_masked_logits_over_visible_entries_or_refuse(reader, n):
    width = Mono.of(width=1)
    graph = Graph(seq=width)
    d = graph.dim("d", base_size=1)
    q, k = [graph.input(name, d, encoding="dense") for name in ("q", "k")]
    masked = graph.keymask(graph.contract(q, k, over=d, name="scores"), "masked", "window", count=1)
    ones = torch.ones(1, n, 1, dtype=torch.float64)
    before_inputs = {"q": ones, "k": torch.zeros_like(ones)}
    after_inputs = {"q": ones, "k": ones}
    base, scales = {"d": 1}, [ONE]
    if reader == "concat":
        small = graph.input("small", d, encoding="dense")
        plain = graph.contract(q, small, over=d, name="plain")
        output = graph.concat([masked, plain], (), "joined", along="positions")
        before_inputs["small"], after_inputs["small"] = torch.zeros_like(ones), ones / n
        scales.append(-width)
    else:
        output = graph.reshape(masked, (), "copied")
        if reader == "expand":
            output = graph.expand(output, (graph.dim("copies", base_size=2),), "expanded", new=(0,))
            base["copies"] = 2
        assert rules.delta(output.producer, [ONE], [None], None, SimpleNamespace(assumptions=Assumptions())) == []
    graph.loss(output)
    model = GraphModel(graph, None, {}, Shape(base, {"width": n}, {}))
    (before,), _ = model(None, inputs=before_inputs)
    (after,), _ = model(None, inputs=after_inputs)
    hidden = torch.isneginf(after)
    assert hidden.sum().item() == n * (n - 1) * (2 if reader == "expand" else 1)
    assert after.square().mean().isinf()
    change = after - before
    assert change.isnan().equal(hidden)
    if reader == "concat":      # joined along keys: read over the visible entries, as measured
        assert (~hidden).sum().item() == n + n**2
        registered = dispatch()
        assert all("concat" in registered[direction] for direction in ("forward", "delta", "backward"))
        _, recorded = model(None, inputs=after_inputs, record=True)
        parts = [recorded[name][0].detach().requires_grad_() for name in ("masked", "plain")]
        cotangent = (~hidden).double()                     # a unit gradient on the visible entries
        grads = torch.autograd.grad(torch.cat(parts, dim=2), parts, cotangent)
        bounds = rules.backward(output.producer, scales, ONE, None, None, Assumptions())
        for grad, part, bound in zip(grads, parts, bounds):
            shown = part.isfinite()
            assert grad[shown].square().mean().sqrt().item() <= bound.value({"width": n}) + 1e-12
        for value, call in zip((after, change), _rms_reads(output.producer, scales)):
            with claims_used() as used:
                read = max(e.value({"width": n}) for e in call())
            assert {claim.name for claim in used} == {"concat_forward"}
            assert value[~hidden].square().mean().sqrt().item() == pytest.approx(n**-0.5)
            assert read == pytest.approx(n**-0.5)
        return
    if reader == "reshape":     # a regroup keeps every entry: its visible entries' reading is the input's
        for value, call in zip((after, change), _rms_reads(output.producer, scales)):
            with claims_used() as used:
                read = max(e.value({"width": n}) for e in call())
            assert {claim.name for claim in used} == {"reshape_forward"}
            assert value[~hidden].square().mean().sqrt().item() == pytest.approx(read) == 1
        picked = graph.slice(masked, (), "picked", position_index=(1, 0)).producer   # a selection may not keep them
        refusals = [(picked, [ONE])]
    else:
        refusals = [(output.producer, scales)]
    for op, inputs in refusals:
        for call in _rms_reads(op, inputs):
            with claims_used() as used, pytest.raises(DerivationError, match="no finite whole-tensor RMS"):
                call()
            assert not used


@pytest.mark.parametrize("reader", ["reshape", "key_join"])
def test_visible_entry_reading_refuses_hidden_logits_moved_off_minus_inf(reader):
    """A negation turns masked logits into +inf, which a regroup or a key join after it would read as visible entries:
    no visible-entries reading is certified (`KeyRestriction.held`)."""
    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=1)
    q = graph.input("q", d, encoding="dense")
    masked = graph.keymask(graph.contract(q, q, over=d, name="scores"), "masked", "window", count=1)
    negated = graph.scale(masked, ONE, "negated", base_factor=-1.0)
    scales = [ONE]
    if reader == "reshape":
        output = graph.reshape(negated, (), "copied")
    else:
        output = graph.concat([negated, masked], (), "joined", along="positions")
        scales.append(ONE)
    graph.loss(output)
    (value,), _ = GraphModel(graph, None, {}, Shape({"d": 1}, {"width": 4}, {}))(
        None, inputs={"q": torch.ones(1, 4, 1, dtype=torch.float64)})
    assert value.isposinf().any()           # what a visible-entries reading would measure
    assert value[~value.isneginf()].square().mean().isinf()
    for call in _rms_reads(output.producer, scales):
        with claims_used() as used, pytest.raises(DerivationError, match="no finite whole-tensor RMS"):
            call()
        assert not used


@pytest.mark.parametrize("join", ["batch", "queries", "nan_keys"])
def test_concat_refuses_masked_logits_off_the_key_axis_or_with_nan(join):
    """Only a key join reads masked logits over their visible entries; a batch or query join, or a part that may
    hold NaN (an empty-row softmax), still has no finite whole-tensor reading."""
    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=1)
    x = graph.input("x", d, encoding="dense")
    scores = graph.contract(x, x, over=d, name="scores")
    masked = graph.keymask(scores, "masked", "blocks", block=graph.dim("block", base_size=2))
    if join == "nan_keys":
        masked = graph.softmax(masked, "probs", mask="none")
    axis = {"batch": 0, "queries": 1, "nan_keys": 2}[join]
    output = graph.concat([masked, scores], (), "joined", along="positions", physical_axis=axis)
    assert of(output.producer).reads_visible_entries(output.producer) is (join == "nan_keys")
    for call in _rms_reads(output.producer, [ONE, ONE]):
        with claims_used() as used, pytest.raises(DerivationError, match="no finite whole-tensor RMS"):
            call()
        assert not used


@pytest.mark.parametrize(("mode", "empty_rows"), [
    ("blocks", (0, 1)), ("sink", (0, 1)), ("zero_window", (0, 1, 2, 3)), ("remasked", (0, 1)),
    ("batch_join", (0, 1)), ("key_join", ()), ("rectangle", (2, 3)), ("window", ()),
])
def test_reshape_rms_after_masked_softmax(mode, empty_rows):
    graph = Graph(seq=ONE)
    d = graph.dim("d", base_size=1)
    x = graph.input("x", d, encoding="dense")
    k = graph.slice(x, (d,), "k", position_index=(1, slice(None, 2))) if mode == "rectangle" else x
    scores = graph.contract(x, k, over=d, name="scores")
    base = {"d": 1}
    if mode in ("window", "zero_window", "rectangle"):
        masked = graph.keymask(scores, "masked", "window", count=int(mode != "zero_window"))
    else:
        block = graph.dim("block", base_size=2)
        base["block"] = 2
        masked = graph.keymask(scores, "masked", "blocks", block=block)
    if mode == "remasked":
        masked = graph.keymask(masked, "windowed", "window", count=4)
    if mode in ("batch_join", "key_join"):
        axis = 0 if mode == "batch_join" else 2
        masked = graph.concat([masked, scores], (), "joined", along="positions", physical_axis=axis)
    sink = mode == "sink"
    softmax = graph.sink_softmax if sink else graph.softmax
    probs = softmax(masked, "probs", mask="none")
    if sink:
        graph.freeze(probs.producer.param.name)
    copied = graph.reshape(probs, (), "copied")
    graph.loss(copied)
    model = GraphModel(graph, None, {}, Shape(base, {}, {}, base_seq=4, base_batch=1))
    (output,), recorded = model(None, record=True, inputs={"x": torch.ones(1, 4, 1)})
    if mode == "rectangle":
        assert recorded["scores"][0].shape == (1, 4, 2)
    if mode == "window":
        with pytest.raises(ValueError, match="visible diagonal requires at least as many keys as queries"):
            model.execute(masked.producer, [recorded["scores"][0][:, :, :2]], 0)
    empty = torch.zeros(output.shape[:2], dtype=torch.bool)
    if empty_rows:
        empty[0, list(empty_rows)] = True
    assert recorded[masked.name][0].isneginf().all(dim=2).equal(empty)
    assert visible_keys(masked).empty is bool(empty_rows)
    expect_nan = bool(empty_rows) and not sink
    expected_nan = torch.zeros_like(empty) if sink else empty
    assert output.isnan().equal(expected_nan.unsqueeze(-1).expand_as(output))
    assert not output.isinf().any()
    for read in _rms_reads(copied.producer, [ONE]):
        with claims_used() as used:
            if expect_nan:
                with pytest.raises(DerivationError, match="no finite whole-tensor RMS"):
                    read()
            else:
                assert read() == [ONE]
        assert {claim.name for claim in used} == (set() if expect_nan else {"reshape_forward"})
    if sink:
        assert output[empty].eq(0).all()
    if expect_nan:
        zeros = graph.zero(probs, "zero_probs")
        clean = graph.reshape(zeros, (), "finite_copy")
        assert not zeros.may_be_nonfinite
        value = model.execute(zeros.producer, [output], 0)
        torch.testing.assert_close(model.execute(clean.producer, [value], 0), torch.zeros_like(output))
        for read in _rms_reads(clean.producer, [ONE]):
            assert read() == [ONE]
