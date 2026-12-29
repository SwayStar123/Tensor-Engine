"""The read analysis never certifies a gradient the executed program does not have (`tests/read_levels_grid.py`).

Each program is traced and its two projections' verdicts (`solve.position_reads`: certified where `Reads.some`) are
compared with the executed gradient of the loss, at two lengths, and with the program's single-entry supports: for one
output entry, which projection's weights its gradient reaches (an entry fixes a position, a feature coordinate, a batch
row, a key coordinate and a stack slot at once). A certified projection with a zero gradient anywhere is a failure."""
from __future__ import annotations

import contextlib
import functools
from dataclasses import replace
from unittest import mock

import pytest
import torch

from tensor_engine import core, frozen_reads, index_maps, liveness, soundness, solve
from tensor_engine.assumptions import DROPOUT_EVAL_SUPPORT
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.solve import position_reads
from tests.read_levels_grid import FEATURES, GRID, Programs

pytestmark = pytest.mark.skipif(not core.available(), reason="the verified core is not built")

LENGTHS = (4, 6)        # the positions of the executed inputs (rows and columns of an image)
GRAPH_CHECK = "graph check parameter gradient differs"      # the frontend's graph-equals-model check refuses the trace
SELECTION = "selection on multiple or nonstandard position axes"
LAYOUT = "position selection requires a canonical token layout"
REFUSED = {**dict.fromkeys(("cat features, first part", "cat features, second part", "cat features, chunked, first",
                            "cat features, chunked, second", "image cat features, first part",
                            "image cat features, second part"), GRAPH_CHECK),
           "stack slots, first": SELECTION, "stack slots, second": SELECTION,
           "stack positions, first": LAYOUT, "stack positions, second": LAYOUT}
# the true certificates (the executed support reaches the projection) the analysis keeps, of 19 master had
KEPT = (("cat features, one position, first part", "p"), ("cat features, half of the first part", "p"),
        ("cat features, across the join", "p"), ("cat features, across the join", "q"),
        ("cat positions, one position of the first", "p"), ("cat features, cropped from the start", "p"),
        ("cat features, rolled along positions", "p"),
        ("cat features, cropped by a negative pad", "p"), ("image adaptive pool to two, first part", "p"),
        ("image adaptive pool to one, first part", "p"), ("image negative pad along rows, first part", "p"),
        ("image roll along rows, first part", "p"))


def _shape(shape: tuple, length: int) -> tuple:
    """``shape`` with every axis between its batch and features ``length`` long."""
    return (shape[0], *(length,) * (len(shape) - 2), shape[-1])


@functools.cache
def verdicts(name: str) -> dict[str, bool]:
    """Per projection, whether the engine certifies a gradient reaches it."""
    layout, program, shape = GRID[name]
    graph = trace(lambda width: Programs(width, program), lambda m: (torch.randn(*shape),), (8, 16),
                  {"x": layout}).graph
    reads, _ = position_reads(graph)
    return {k: (r := reads[graph.tensors[f"{k}.weight"]]).some and not r.unread for k in "pq"}


@functools.cache
def executed(name: str) -> dict[str, tuple[bool, bool]]:
    """Per projection, (its loss gradient is nonzero at every length, some single output entry's gradient reaches it)."""
    layout, program, shape = GRID[name]
    reached = {k: [] for k in "pq"}
    supported = {k: False for k in "pq"}
    for length in LENGTHS:
        torch.manual_seed(length)
        model = Programs(8, program)
        x = torch.randn(*_shape(shape, length))
        model(x).backward()
        for k in "pq":
            reached[k].append(bool(getattr(model, k).weight.grad.abs().sum() > 0))
        out = program(model, x).flatten()
        for entry in range(out.numel()):
            grads = torch.autograd.grad(out[entry], [model.p.weight, model.q.weight], retain_graph=True,
                                        allow_unused=True)
            for k, grad in zip("pq", grads):
                supported[k] |= grad is not None and bool(grad.abs().sum() > 0)
    return {k: (all(reached[k]), supported[k]) for k in "pq"}


@pytest.mark.parametrize("name", GRID)
def test_a_certified_projection_has_an_executed_gradient(name):
    if name in REFUSED:
        with pytest.raises(FrontendError, match=REFUSED[name]):
            verdicts(name)
        return
    found, truth = verdicts(name), executed(name)
    false = [k for k in "pq" if found[k] and not all(truth[k])]
    assert not false, f"{name}: certified {false} with executed (gradient, support) {truth}"


# ----- the facts the read analysis trusts, each a declaration the executed backward refutes when planted wrong ----------
@functools.cache
def sites_of(name: str) -> list:
    """The executed sites of grid program ``name`` (float64, batch 2, four positions)."""
    layout, program, shape = GRID[name]
    traced = trace(lambda width: Programs(width, program), lambda m: (torch.randn(*shape),), (8, 16), {"x": layout})
    model, xs = liveness.executed(traced.graph, traced.base_sizes, seq=4, buffers=traced.buffers,
                                  layouts=traced.executed_layouts)
    model.tape = []
    model(None, inputs=xs)
    return soundness.sites(model, model.tape)


def _refutations(name: str, kind: str) -> list[str]:
    return [found for site in sites_of(name) if site.op.kind == kind
            for found in soundness.check_index_map(site) or ()]


def _declared(kind: str, edit):
    """Patch of ``kind``'s `index_map`: each input's map as ``edit(op, i, map)`` has it."""
    owner = type(PRIMITIVES[kind])
    own = owner.index_map
    return mock.patch.object(owner, "index_map", lambda self, op: replace(own(self, op), inputs=tuple(
        edit(op, i, m) for i, m in enumerate(own(self, op).inputs))))


# (the program, the op kind whose declaration is planted, the patch): each fault is refuted on execution
PLANTS = {
    "a key part read certain": ("stack slots, first kept as a slice", "concat",
                                lambda: mock.patch.object(index_maps, "keyed", lambda m, demanded=False: m)),
    "a batch concat read certain": ("cat batch, first part", "concat",
                                    lambda: mock.patch.object(index_maps, "keyed", lambda m, demanded=False: m)),
    "a position fold that does not move": ("position means joined, folded, first", "reshape",
                                           lambda: _declared("reshape", lambda op, i, m: replace(m, moves=False))),
    "a dim read whole that is read at one coordinate": (
        "cat positions, one position of the first", "reshape",
        lambda: _declared("reshape", lambda op, i, m: replace(m, passes=False, whole=tuple(op.inputs[i].dims)))),
}


@pytest.mark.parametrize("name, projection", KEPT)
def test_a_true_certificate_is_kept(name, projection):
    assert all(executed(name)[projection]) and verdicts(name)[projection]


@pytest.mark.parametrize("fault", PLANTS)
def test_a_planted_wrong_declaration_is_refuted_on_execution(fault):
    name, kind, patch = PLANTS[fault]
    assert sites_of(name) and not _refutations(name, kind)
    with patch():
        assert _refutations(name, kind), f"{fault}: not refuted"


@pytest.mark.parametrize("name", [name for name in GRID if name not in REFUSED])
def test_every_declaration_of_a_grid_program_holds_on_execution(name):
    found = [r for site in sites_of(name) for r in soundness.check_index_map(site) or ()]
    assert not found, found


class Dropped(torch.nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.p = torch.nn.Linear(FEATURES, int(width), bias=False)
        self.drop = torch.nn.Dropout(0.1)

    def forward(self, x):
        return self.drop(self.p(x)).sum()


def _cited(plant: bool):
    graph = trace(Dropped, lambda m: (torch.randn(2, 4, FEATURES),), (8, 16), {"x": "BTF"}).graph
    with _declared("dropout", lambda op, i, m: replace(m, assumes=())) if plant else contextlib.nullcontext():
        return DROPOUT_EVAL_SUPPORT in solve._conditional_read_edges(graph)


def test_a_certain_read_through_dropout_cites_its_eval_mode_premise():
    assert _cited(plant=False) and not _cited(plant=True)


def _masked_read(consumer: str, mode: str = "blocks") -> bool:
    """Whether the engine certifies a read of the scores' projection under a blocks mask, read by ``consumer``: a
    softmax over each row (every shown slot may be touched) or a pick of one key column (it may touch only masked ones)."""
    from tensor_engine import Graph
    g = Graph()
    d, heads, hd, block = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim"), g.dim("block")
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W_in")
    q, kv = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_kv")
    scores = g.contract(q, kv, over=hd, name="scores")
    masked = g.keymask(scores, "masked", "blocks", block=block) if mode == "blocks" else g.keymask(
        scores, "masked", "window", count=2)
    read = g.attend(g.softmax(masked, "probs", mask="none"), kv, "attended") if consumer == "softmax" else g.slice(
        masked, masked.dims, "column", position_index=(2, 0))
    g.loss(g.linear(read, g.dim("out"), "head"))
    reads, _ = position_reads(g)
    return bool(reads[g.tensors["scores"]].some)


def test_a_consumer_touching_only_masked_slots_certifies_no_shown_read():
    assert not _masked_read("column")


def _roll_sites() -> list:
    """The executed sites of a roll of a projection's features by one."""
    from tensor_engine import Graph
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")
    h.layout = ("batch", 4, d)
    g.loss(g.linear(g.spatial_transform(h, "rolled", ("roll", (1,), (2,)), input_shape=("batch", 4, d)),
                    g.dim("out"), "head"))
    model, xs = liveness.executed(g, seq=4)
    model.tape = []
    model(None, inputs=xs)
    return [site for site in soundness.sites(model, model.tape) if site.op.kind == "spatial_transform"]


def test_a_roll_of_features_declared_to_pass_each_coordinate_is_refuted():
    from tensor_engine.index_maps import IndexMap, Map
    sites = _roll_sites()
    assert sites and not [r for site in sites for r in soundness.check_index_map(site) or ()]
    owner = type(PRIMITIVES["spatial_transform"])
    with mock.patch.object(owner, "index_map", lambda self, op: IndexMap((Map(passes=True),), None)):
        assert [r for site in sites for r in soundness.check_index_map(site) or ()]


class Merged(torch.nn.Module):
    """Heads of a fixed size merged into one feature dim: (width, 2) into 2 * width."""

    def __init__(self, width: int):
        super().__init__()
        self.width = int(width)
        self.p = torch.nn.Linear(FEATURES, 2 * self.width, bias=False)

    def forward(self, x):
        return self.p(x).reshape(x.shape[0], x.shape[1], self.width, 2).flatten(2).sum()


def test_a_growing_major_is_regrouped_in_cells_dividing_every_build():
    from math import gcd
    traced = trace(Merged, lambda m: (torch.randn(2, 4, FEATURES),), (8, 16), {"x": "BTF"})
    regroups = [g for op in traced.graph.ops if op.kind == "reshape"
                for g in PRIMITIVES["reshape"].index_map(op).inputs[0].regroups]
    assert regroups and all(g.scaled and g.cells == gcd(8, 16) and 8 % g.cells == 0 and 16 % g.cells == 0
                            for g in regroups)


def test_a_consumer_of_a_whole_row_certifies_the_scores_where_a_window_shows_keys():
    """The clean side of `_demand`'s premise on the downstream reader: a softmax over each row reads every shown slot,
    so a window mask (the first rows show a key) certifies the scores; a pick of one key column does not."""
    assert _masked_read("softmax", "window") and not _masked_read("column", "window")


def test_every_declaration_of_a_growing_major_regroup_holds_on_execution():
    traced = trace(Merged, lambda m: (torch.randn(2, 4, FEATURES),), (8, 16), {"x": "BTF"})
    model, xs = liveness.executed(traced.graph, traced.base_sizes, seq=4, buffers=traced.buffers,
                                  layouts=traced.executed_layouts)
    model.tape = []
    model(None, inputs=xs)
    merges = [site for site in soundness.sites(model, model.tape) if site.op.kind == "reshape"]
    assert any(m.regroups for site in merges for m in PRIMITIVES["reshape"].index_map(site.op).inputs)
    assert not [r for site in merges for r in soundness.check_index_map(site) or ()]


def _map_of(op):
    return PRIMITIVES[op.kind].index_map(op).inputs[0]


def test_a_regroup_that_changes_a_shared_dims_stride_does_not_pass_its_coordinate():
    from tensor_engine import Graph
    g = Graph()
    a, d, e = g.dim("a", base_size=2), g.dim("d", base_size=4), g.dim("e", base_size=2)
    x = g.input("x", (a, d), encoding="dense")
    assert not _map_of(g.reshape(x, (d, e), "regrouped").producer).passes     # (2, 4) -> (4, 2): d moves
    assert _map_of(g.reshape(x, (d, a), "swapped", order=(1, 0)).producer).passes    # a permute keeps coordinates


def test_an_expand_ties_only_the_dim_it_copies():
    from tensor_engine import Graph
    g = Graph()
    d, e = g.dim("d", base_size=4), g.dim("e", base_size=8)
    x = g.input("x", d, encoding="dense")
    assert not _map_of(g.expand(x, (d, e), "copies", new=(0,)).producer).passes    # the old d is copied into e
    assert _map_of(g.expand(x, (e, d), "kept", new=(0,)).producer).passes


def test_a_product_gated_by_a_zero_part_certifies_no_read_of_its_factors():
    from tensor_engine import Graph
    g = Graph()
    d, joint, half = g.dim("d", width=1, base_size=4), g.dim("joint", width=1, base_size=8), g.dim("half", width=1, base_size=4)
    h = g.input("x", g.dim("feats"), encoding="dense")
    p, q, r = (g.linear(h, d, name) for name in ("p", "q", "r"))
    gate = g.concat([r, g.zero(r, "zeros")], (joint,), "gate")
    gated = g.mul(g.concat([p, q], (joint,), "both"), gate, "gated")
    g.loss(g.linear(g.slice(gated, (half,), "last", select={0: (0.5, 1)}), g.dim("out"), "head"))
    reads, _ = position_reads(g)
    assert not any(reads[g.tensors[k]].some and not reads[g.tensors[k]].unread for k in "pq")
    model, xs = liveness.executed(g, {n: dim.base_size for n, dim in g.dims.items() if dim.base_size}, seq=4)
    ys, _ = model(None, inputs=xs)
    sum((y * torch.randn_like(y)).sum() for y in ys).backward()
    assert not any(model.params[model.key(k, 0)].grad.abs().sum() > 0 for k in "pq")      # executed: no gradient
    plain = g.mul(g.tensors["both"], g.tensors["both"], "plain")
    assert _map_of(plain.producer).passes


def _corpus_sites(kind: str, keep=lambda site: True) -> list:
    from tests.test_soundness import _all_sites
    assert frozen_reads      # imported: the derive cache's entries name its module
    return [site for site in _all_sites() if site.op.kind == kind and keep(site)]


def _oracle(sites) -> list[str]:
    return [r for site in sites for r in soundness.check_index_map(site) or ()]


# (the op kind, which of its corpus sites, the wrong declaration): a dim read whole or passed that is neither
WRONG_DIMS = {
    "a grouped op reading every group": ("grouped", lambda s: "kernel" not in s.op.attrs, lambda op, i, m: replace(
        m, passes=False, whole=tuple(op.inputs[i].dims))),
    "a contraction reading a free dim whole": ("contract", lambda s: True, lambda op, i, m: replace(
        m, passes=False, whole=tuple(op.inputs[i].dims))),
}


@pytest.mark.parametrize("fault", WRONG_DIMS)
def test_a_dim_declared_whole_that_is_not_summed_is_refuted_on_joint_coordinates(fault):
    kind, keep, edit = WRONG_DIMS[fault]
    sites = _corpus_sites(kind, keep)
    assert sites and not _oracle(sites)
    with _declared(kind, edit):
        assert _oracle(sites), f"{fault}: not refuted"


# ----- programs built through the graph (the frontend refuses some of them traced) ---------------------------------
def _projections(g):
    """Two projections p, q of one input, of a growing width d."""
    d = g.dim("d", width=1, base_size=4)
    h = g.input("x", g.dim("feats"), encoding="dense")
    return g.linear(h, d, "p"), g.linear(h, d, "q"), d


def _cat_features(g):
    p, q, d = _projections(g)
    joint = g.dim("joint", width=1, base_size=8)
    return g.concat([p, q], (joint,), "cat"), joint, d


def _positions(g):
    p, q, d = _projections(g)
    return g.concat([p, q], (d,), "stacked", along="positions"), d


def _attention_beside(g, out):
    """An unrelated causal attention branch (a third projection) added to ``out``'s loss."""
    h = g.tensors["x"]
    heads, hd = g.dim("heads", width=1, base_size=2), g.dim("head_dim", base_size=2)
    q, k = g.linear(h, (heads, hd), "aq"), g.linear(h, (heads, hd), "ak")
    probs = g.softmax(g.contract(q, k, over=hd, name="scores"), "probs", mask="causal")
    g.loss(g.linear(g.attend(probs, k, "attended"), g.dim("aout"), "ahead"))
    return out


def _pick(g, index):
    stacked, d = _positions(g)
    return g.slice(stacked, (d,), "pick", position_index=(1, index))


def _chunk(g, lo, hi):
    cat, joint, d = _cat_features(g)
    return g.slice(cat, (g.dim("half", width=1, base_size=4),), "half", select={0: (lo, hi)})


GRAPH_GRID = {
    "a feature chunk of a cat, first": lambda g: _chunk(g, 0, 0.5),
    "a feature chunk of a cat, second": lambda g: _chunk(g, 0.5, 1),
    "a position of stacked positions, first": lambda g: _pick(g, 0),
    "a position beside an unrelated causal attention": lambda g: _attention_beside(g, _pick(g, 0)),
}


def _graph_verdicts(build):
    """Per projection, (certified by the engine, its executed gradient is nonzero): the graph's loss is the sum of the
    program's output through a head."""
    from tensor_engine import Graph
    g = Graph()
    out = build(g)
    g.loss(g.linear(out, g.dim("out"), "head"))
    reads, _ = position_reads(g)
    certified = {k: bool(reads[g.tensors[k]].some and not reads[g.tensors[k]].unread) for k in "pq"}
    sizes = {name: d.base_size for name, d in g.dims.items() if d.base_size}
    model, xs = liveness.executed(g, sizes, seq=4)
    ys, _ = model(None, inputs=xs)
    sum((y * torch.randn_like(y)).sum() for y in ys).backward()
    reached = {k: bool(model.params[model.key(k, 0)].grad.abs().sum() > 0) for k in "pq"}
    return certified, reached


@pytest.mark.parametrize("name", GRAPH_GRID)
def test_a_graph_built_program_certifies_no_unreached_projection(name):
    certified, reached = _graph_verdicts(GRAPH_GRID[name])
    assert not [k for k in "pq" if certified[k] and not reached[k]], (certified, reached)


def _shifted_run(kind: str):
    """Patch of ``kind``'s `run`: its output's last feature dim rolled by one, so no coordinate of it is the input's."""
    owner = type(PRIMITIVES[kind])
    run = owner.run

    def rolled(self, op, xs, w, ctx):
        y = run(self, op, xs, w, ctx)
        return y if not op.output.dims else y.roll(1, soundness.feature_axis(op.output, y, len(op.output.dims) - 1))
    return mock.patch.object(owner, "run", rolled)


# spatial_pool is laid out channels-first: the oracle probes feature parts only where the features come last
PASSING = ("contract", "softmax", "sink_softmax", "position_reduce")


@pytest.mark.parametrize("kind", PASSING)
def test_a_passed_coordinate_that_the_op_shifts_is_refuted(kind):
    """The clean case: the declared passes hold on the corpus' sites of the kind; the fault: its run shifts a feature
    dim the declaration passes."""
    sites = [site for site in _corpus_sites(kind) if site.op.output.dims
             and any(m.passes for m in PRIMITIVES[kind].index_map(site.op).inputs)]
    assert sites and not _oracle(sites)
    with _shifted_run(kind):
        assert _oracle(sites), f"{kind}: not refuted"


def test_a_fold_declared_to_cover_its_input_is_checked_against_the_executed_entries():
    """Clean: the position fold reads every entry of its input. Fault: a crop (it drops positions) declared the same."""
    fold = [site for site in sites_of("position means joined, folded, first") if site.op.kind == "reshape"]
    assert any(m.covers for site in fold for m in PRIMITIVES["reshape"].index_map(site.op).inputs)
    assert not _oracle(fold)
    crop = [site for site in sites_of("cat positions, one position of the first") if site.op.kind == "reshape"]
    assert crop and not _oracle(crop)
    with _declared("reshape", lambda op, i, m: replace(m, covers=True)):
        assert _oracle(crop)


def _batch_fold_sites() -> list:
    """The executed sites of a fold of (batch, 2, 4, d) into (2 * batch, 4, d): a position hidden in the batch."""
    from tensor_engine import Graph
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", g.dim("feats"), encoding="dense")
    x.layout = ("batch", 2, 4, *x.dims)
    h = g.linear(x, d, "W")
    h.layout = ("batch", 2, 4, d)
    folded = g.reshape(h, (d,), "folded")
    folded.producer.attrs.update(physical_shape=("infer", 4, d), source_batch_axis=0)
    g.loss(g.linear(folded, g.dim("out"), "head"))
    sizes = {n: dim.base_size for n, dim in g.dims.items() if dim.base_size}
    model, xs = liveness.executed(g, sizes, seq=4)
    model.tape = []
    model(None, inputs=xs)
    return [site for site in soundness.sites(model, model.tape) if site.op.output.name == "folded"]


def test_a_fold_hiding_a_position_in_the_batch_does_not_declare_covers_and_the_oracle_refutes_it_if_it_did():
    sites = _batch_fold_sites()
    assert sites and not any(m.covers for m in PRIMITIVES["reshape"].index_map(sites[0].op).inputs)
    assert not _oracle(sites)
    with _declared("reshape", lambda op, i, m: replace(m, covers=True)):
        assert _oracle(sites)


def _key_fold_sites() -> list:
    """The executed sites of a fold of (batch, 4, d) into (batch, 2, 2, d): the new axis a key or slot."""
    from tensor_engine import Graph
    g = Graph()
    d = g.dim("d", base_size=3)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W")
    h.layout = ("batch", 4, d)
    folded = g.reshape(h, (d,), "folded")
    folded.producer.attrs.update(physical_shape=("batch", 2, 2, d), source_batch_axis=0)
    g.loss(g.linear(folded, g.dim("out"), "head"))
    sizes = {n: dim.base_size for n, dim in g.dims.items() if dim.base_size}
    model, xs = liveness.executed(g, sizes, seq=4, layouts={"x": (2, 4, 5)})
    model.tape = []
    model(None, inputs=xs)
    return [site for site in soundness.sites(model, model.tape) if site.op.output.name == "folded"]


def test_a_bijective_fold_that_makes_a_key_axis_does_not_cover_and_the_oracle_refutes_it_if_it_did():
    sites = _key_fold_sites()
    assert sites and not any(m.covers for m in PRIMITIVES["reshape"].index_map(sites[0].op).inputs)
    with _declared("reshape", lambda op, i, m: replace(m, covers=True)):
        assert _oracle(sites)


def _merge_sites() -> list:
    traced = trace(Merged, lambda m: (torch.randn(2, 4, FEATURES),), (8, 16), {"x": "BTF"})
    model, xs = liveness.executed(traced.graph, traced.base_sizes, seq=4, buffers=traced.buffers,
                                  layouts=traced.executed_layouts)
    model.tape = []
    model(None, inputs=xs)
    return [site for site in soundness.sites(model, model.tape) if any(
        m.regroups for m in PRIMITIVES["reshape"].index_map(site.op).inputs if site.op.kind == "reshape")]


WRONG_REGROUPS = {
    "major and minor swapped": lambda g: g._replace(major=g.minor, minor=g.major),
    "cells off by a factor": lambda g: g._replace(cells=g.cells * 2, scaled=False),
}


@pytest.mark.parametrize("fault", WRONG_REGROUPS)
def test_a_wrongly_declared_regroup_is_refuted_on_execution(fault):
    sites = _merge_sites()
    assert sites and not _oracle(sites)
    with _declared("reshape", lambda op, i, m: replace(m, regroups=tuple(map(WRONG_REGROUPS[fault], m.regroups)))):
        try:
            refuted = bool(_oracle(sites))
        except ValueError:      # the encoder refuses a regroup whose cells are not its major's
            refuted = True
        assert refuted, f"{fault}: not refuted"


def test_a_broadcast_inside_a_partition_does_not_read_the_other_part():
    """Selecting one part of two broadcast singletons reaches only that source."""
    from tensor_engine.defn import reads, run, term
    from tensor_engine.graph import Op, Tensor

    p, q, r, s = (term.Label(k, term.POSITION, extent=n) for k, n in zip("pqrs", (1, 2, 2, 4)))

    def repeat(i, axis):
        x = term.Input((term.B, p), i)
        one = term.move((term.B,), term.Drop(p), x)
        return term.move((term.B, axis), term.Bc(axis, axis.extent), one)

    xs = tuple(Tensor(k, (), layout=("batch", 1)) for k in ("x", "y"))
    op = Op("probe", xs, Tensor("joined", (), layout=("batch", 4)))
    inputs = [torch.tensor([[v]], requires_grad=True) for v in (2., 3.)]

    def pull(body, k):
        d = term.Defn(body)
        maps = index_maps._grid_reads(op, d, reads.reads(op, d).index_map.inputs)
        ins = [index_maps.Input(index_maps.keyed(m), 1, 1, ()) for m in maps]
        out = run.interpret(d, op, inputs, None, None)
        at = index_maps.exactly(frozenset({k}))
        predicted, _ = index_maps.transfer(ins, 4, (), at, 1)
        actual = torch.autograd.grad(out[0, k], inputs)
        return [read.some for read in predicted], [grad.item() for grad in actual]

    joined = term.move((term.B, s), term.Cat(s, (q, r)), repeat(0, q), repeat(1, r))
    for k in (0, 3):
        certain, gradients = pull(joined, k)
        assert gradients == ([1., 0.] if k == 0 else [0., 1.])
        assert all(not proved or hit != 0 for proved, hit in zip(certain, gradients))
    product = term.co("mul", repeat(0, s), repeat(1, s))
    assert pull(product, 3) == ([True, True], [3., 2.])
    with mock.patch.object(core, "_LIB", None):
        assert pull(product, 3) == ([False, False], [3., 2.])


def test_full_physical_seed_crosses_regroups_but_not_a_crop():
    """The last position is reached through two inverse views, even with a zero-angle rotation, unless sliced off."""
    from tensor_engine import Graph

    for identity, crop in ((False, False), (True, False), (True, True)):
        g = Graph()
        d = g.dim("d", base_size=4)
        x = g.input("x", d, encoding="dense")
        x.layout = ("batch", 4, d)
        split = g.reshape(x, (d,), "split")
        split.producer.attrs.update(physical_shape=("batch", 2, 2, d), source_batch_axis=0)
        flat = g.reshape(split, (d,), "flat")
        flat.producer.attrs.update(physical_shape=("batch", 4, d), source_batch_axis=0)
        y = g.rope(flat, "rotation", d, position_scale=0) if identity else flat
        g.loss(g.slice(y, (d,), "crop", position_index=(1, slice(0, 3))) if crop else y)
        model, inputs = liveness.executed(g, seq=4)
        value = inputs["x"].requires_grad_()
        (out,), _ = model(None, inputs=inputs)
        grad, = torch.autograd.grad(out.sum(), value)
        assert bool(grad.all()) == (not crop)
        assert (position_reads(g)[0][x] == index_maps.ALL) == bool(grad.all())
        with mock.patch.object(core, "_LIB", None):
            assert position_reads(g)[0][x].unknown


def test_crossed_singleton_grids_keep_the_peers_extent_in_both_orders():
    """Neither operand is a single position. Reading one output row need not reach the other row."""
    from tensor_engine import Graph
    from tensor_engine.defn import run
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import term_for

    for reverse in (False, True):
        for crossed in (False, True):
            g = Graph()
            n = g.dim("n", width=1, base_size=8)
            one = g.dim("one", base_size=1)
            x, y = (g.input(k, n, encoding="dense") for k in ("x", "y"))
            x.layout = ("batch", one, 4, n) if crossed else ("batch", 2, one, n)
            y.layout = ("batch", 2, 1 if crossed else 4, n)
            z = g.mul(y, x, "z") if reverse else g.mul(x, y, "z")
            z.layout = ("batch", 2, 4, n)
            g.loss(z)
            xs = {x: torch.ones(1, 1, 4, 8) if crossed else torch.ones(1, 2, 1, 8),
                  y: torch.ones(1, 2, 1 if crossed else 4, 8, requires_grad=True)}
            xs[x].requires_grad_()
            op = z.producer
            definition = term_for(of(op), op)
            operands = [xs[t] for t in op.inputs]
            out = run.interpret(definition, op, operands, None, None)
            assert out.shape == (1, 2, 4, 8)
            grads = torch.autograd.grad(out[0, 0, 0, 0], operands)
            maps = index_maps._grid_reads(op, definition, of(op).index_map(op).inputs)
            inputs = [index_maps.Input(index_maps.keyed(m), count, count, t.dims)
                      for t, m, count in zip(op.inputs, maps, [v.numel() // 8 for v in operands])]
            predicted, _ = index_maps.transfer(inputs, 8, z.dims, index_maps.exactly(frozenset({0})), 1)
            for grad, read in zip(grads, predicted):
                flat = grad.flatten()
                assert flat[0] == 1 and not flat[1:].any()
                assert read.must is not None and read.must <= {0, -(flat.numel() // 8)}


def test_a_growing_broadcast_does_not_size_eps_from_one_summand():
    """The T copies cancel the mean's 1/T exactly. A position witness alone cannot size this update."""
    from tensor_engine import ADAM, Graph, Mono, derive
    from tensor_engine.objectives import Objective

    for reverse in (False, True):
        for growing in (True, False):
            g = Graph(seq=Mono.of(seq=1))
            f, h = g.dim("in", base_size=3), g.dim("n", base_size=5)
            x, y = g.input("x", f, encoding="dense"), g.input("y", h, encoding="dense")
            x.layout = ("batch", 1, f)
            if not growing:
                y.layout = ("batch", 2, h)
            a = g.linear(x, h, "W")
            z = g.add(y, a, "z") if reverse else g.add(a, y, "z")
            g.loss(z, Objective(None, "sum", "mean", "mean"))
            r = derive(g, optimizer=ADAM).params["W"]
            if growing:
                assert r.unproven and r.eps_gradient is None
            else:
                assert not r.unproven and r.eps_gradient == Mono()
            for length in (2, 8):
                model, inputs = liveness.executed(g, seq=length, batch=1)
                (out,), _ = model(None, inputs=inputs)
                assert out.shape[1] == (length if growing else 2)
                grad, = torch.autograd.grad(out.sum(-1).mean(), model.params[model.key("W", 0)])
                torch.testing.assert_close(grad, inputs["x"][0, 0].expand_as(grad))


def test_opposing_position_parts_require_a_generic_cotangent():
    """Both parts read the shared projection, but they can cancel in the adjoint."""
    from tensor_engine import Graph, Mono
    from tensor_engine.objectives import Objective

    from itertools import product

    for reverse, form in product((False, True), ("direct", "regroup", "features")):
        for sign in (-1, 1):
            g = Graph()
            f, n = g.dim("f", base_size=3), g.dim("n", base_size=5, width=1)
            x, y = g.input("x", f, encoding="dense"), g.input("y", n, encoding="dense")
            x.layout, y.layout = ("batch", 1, f), ("batch", 2, n)
            a = g.linear(x, n, "W")
            other = g.scale(y, Mono(), "other", base_factor=sign)
            if form == "features":
                joined = g.dim("joined", base_size=10, width=1)
                gate = g.concat([y, other], (joined,), "gate")
                gate = g.reshape(gate, (n,), "unfold")
                gate.producer.attrs.update(physical_shape=("batch", 4, n), source_batch_axis=0)
            else:
                gate = g.concat([y, other], (n,), "gate", along="positions")
            if form == "regroup":
                for key, shape in (("split", ("batch", 2, 2, n)), ("merge", ("batch", 4, n))):
                    gate = g.reshape(gate, (n,), key)
                    gate.producer.attrs.update(physical_shape=shape, source_batch_axis=0)
                    gate.layout = shape
            z = g.mul(gate, a, "z") if reverse else g.mul(a, gate, "z")
            g.loss(z, Objective(None, "sum", "mean", "mean"))
            model, inputs = liveness.executed(g, {"n": 5, "f": 3, "joined": 10}, seq=2, batch=1)
            (out,), _ = model(None, inputs={k: torch.ones_like(v) for k, v in inputs.items()})
            weight = model.params[model.key("W", 0)]
            grad, = torch.autograd.grad(out.sum(-1).mean(), weight, retain_graph=True)
            assert torch.equal(grad, torch.full_like(grad, (1 + sign) / 2))
            seed = torch.arange(1, 5, dtype=out.dtype)
            generic, = torch.autograd.grad((out.sum(-1) * seed).mean(), weight)
            assert generic.all() and solve._sweep_reads(g)[0][a].some
            assert position_reads(g)[0][a].unknown


def test_a_zero_extent_anywhere_in_the_grid_withholds_a_broadcast_read():
    from tensor_engine import Graph

    for reverse in (False, True):
        for sliced in (False, True):
            g = Graph()
            f = g.dim("f", base_size=3)
            x, y = (g.input(k, f, encoding="dense") for k in ("x", "y"))
            x.layout, y.layout = ("batch", 1, 1, f), ("batch", 2, int(sliced), f)
            a = g.slice(x, (f,), "empty", position_index=(2, slice(1, 2))) if sliced else x
            z = g.add(y, a, "z") if reverse else g.add(a, y, "z")
            g.loss(z)
            model, inputs = liveness.executed(g, seq=1)
            inputs["x"].requires_grad_()
            (out,), _ = model(None, inputs=inputs)
            grad, = torch.autograd.grad(out.sum(), inputs["x"])
            assert not out.numel() and not grad.any()
            assert not position_reads(g)[0][a].some and not solve._sweep_reads(g)[0][a].some


def test_fixed_grid_sums_are_conditional_and_local_to_their_loss():
    """A signed reduction cancels even with positive pointwise derivatives. A separate loss cannot do that."""
    from tensor_engine import ADAM, SGD, Graph, Mono, derive
    from tensor_engine.objectives import Objective

    for form, sign in (("table", -1), ("table", 1), ("slice", -1), ("slice", 1),
                       ("declared", 1), ("plain", 1), ("independent", 1)):
        g = Graph()
        f, n = g.dim("f", base_size=3), g.dim("n", base_size=5, width=1)
        x, y = g.input("x", f, encoding="dense"), g.input("y", n, encoding="dense")
        x.layout, y.layout = ("batch", 1, f), ("batch", 2, n)
        a = g.linear(x, n, "W")
        z = g.add(y, a, "z")
        if form == "table":
            z = g.scale(z, Mono(), "weighted")
            z.producer.attrs["table_value"] = [[[1.], [float(sign)]]]
        if form == "slice":
            u, v = [g.slice(z, (n,), k, position_index=(1, slice(i, i + 1))) for i, k in enumerate(("u", "v"))]
            z = g.add(u, g.scale(v, Mono(), "other", base_factor=sign), "sum")
        objective = Objective("value", "sum", "mean", "mean")
        free = form in ("plain", "independent") or (form == "table" and sign > 0)
        # A free seed at a signed difference does not free the two input rows.
        g.loss(z, objective if form == "declared" else Objective(None, "sum", "mean", "mean"))
        if form == "independent":
            w = g.input("independent", n, encoding="dense")
            w.layout = ("batch", 1, n)
            g.loss(g.concat([w, w], (n,), "parts", along="positions"), objective)
        model, inputs = liveness.executed(g, {"n": 5, "f": 3}, seq=1, batch=1)
        outputs, _ = model(None, inputs={k: torch.ones_like(v) for k, v in inputs.items()})
        grad, = torch.autograd.grad(sum(y.sum(-1).mean() for y in outputs), model.params[model.key("W", 0)])
        expected = 1 + sign if form == "slice" else (1 + sign) / 2
        assert torch.equal(grad, torch.full_like(grad, expected))
        assert position_reads(g)[0][a].unknown
        assert solve._sweep_reads(g)[0][a].some == free
        if form not in ("plain", "declared") and (form, sign) != ("slice", -1):
            continue  # the two sums and the impossible difference exercise the three solver cases
        for optimizer in (ADAM, SGD):
            d = derive(g, optimizer=optimizer)
            r = d.params["W"]
            if not free:
                assert r.unproven and r.eps_gradient is None
                assert not any(s.name == "fixed-grid adjoint noncancellation" for s in d.stated)
            else:
                assert not r.unproven and r.grad == Mono()
                if optimizer == ADAM:
                    assert r.eps_gradient == Mono()
                premise, = (s for s in d.stated if s.name == "fixed-grid adjoint noncancellation")
                assert premise.at == ("z → W",) and premise in d.param_stated["W"]


def test_a_full_loss_seed_does_not_hide_the_other_loss_partition():
    from tensor_engine import Graph, Mono, Objective

    from itertools import product

    for view, gather in product(("none", "reshape", "permute"), (False, True)):
        g = Graph()
        f, n = g.dim("f", base_size=3), g.dim("n", base_size=5, width=1)
        x, y = g.input("x", f, encoding="dense"), g.input("y", n, encoding="dense")
        x.layout, y.layout = ("batch", 1, f), ("batch", 2, n)
        a = g.linear(x, n, "W")
        z = g.add(y, a, "z")
        if view != "none":
            z = g.reshape(z, (n,), "view", order=(0, 1, 2) if view == "permute" else None)
        obj = Objective(None, "sum", "mean", "mean")
        g.loss(z, obj)
        u, v = [g.slice(z, (n,), k, position_index=(1, [i] if gather else slice(i, i + 1)))
                for i, k in enumerate(("u", "v"))]
        g.loss(g.add(u, g.scale(v, Mono(), "other", base_factor=-2), "sum"), obj)
        model, inputs = liveness.executed(g, {"n": 5, "f": 3}, seq=2, batch=1)
        outputs, _ = model(None, inputs={k: torch.ones_like(v) for k, v in inputs.items()})
        grad, = torch.autograd.grad(sum(y.sum(-1).mean() for y in outputs), model.params[model.key("W", 0)])
        assert not grad.any() and position_reads(g)[0][a].unknown and solve._sweep_reads(g)[0][a].unknown


def test_a_contracted_key_does_not_identify_query_cotangents():
    """Each key is consumed, but opposing queries still admit distinct cotangents."""
    from tensor_engine import Graph, Mono, Objective

    g = Graph()
    f, n = g.dim("f", base_size=3), g.dim("n", base_size=5, width=1)
    x, y, k = (g.input(t, f, encoding="dense") for t in ("x", "y", "k"))
    v = g.input("v", n, encoding="dense")
    x.layout, y.layout = ("batch", 1, f), ("batch", 2, f)
    k.layout, v.layout = ("batch", 3, f), ("batch", 3, n)
    a = g.linear(x, n, "W")
    q = g.concat([y, g.scale(y, Mono(), "opp", base_factor=-1)], (f,), "joined", along="positions", physical_axis=1)
    gate = g.attend(g.contract(q, k, f, "weights"), v, "gate")
    gate.layout = ("batch", 4, n)
    g.loss(g.mul(gate, a, "z"), Objective(None, "sum", "mean", "mean"))
    model, inputs = liveness.executed(g, {"n": 5, "f": 3}, seq=2, batch=1)
    (out,), _ = model(None, inputs={k: torch.ones_like(v) for k, v in inputs.items()})
    weight = model.params[model.key("W", 0)]
    grad, = torch.autograd.grad(out.sum(-1).mean(), weight, retain_graph=True)
    seed = torch.arange(1, 5, dtype=out.dtype)
    generic, = torch.autograd.grad((out.sum(-1) * seed).mean(), weight)
    assert not grad.any() and position_reads(g)[0][a].unknown
    assert generic.all() and solve._sweep_reads(g)[0][a].some


def test_conditional_grid_threshold_includes_the_second_spatial_axis():
    """The first entry of the slice exists iff T >= 5, regardless of the other axis."""
    from tensor_engine import Graph, Mono, Objective

    g = Graph(seq=Mono.of(seq=1))
    f = g.dim("f", base_size=3)
    x, y = (g.input(k, f, encoding="dense") for k in ("x", "y"))
    x.layout = ("batch", 1, 1, f)
    y.layout = ("batch", ("add", 1, 1), Mono.of(seq=1), f)
    a = g.linear(x, f, "W")
    b = g.slice(y, (f,), "b", position_index=(2, slice(4, 6)))
    g.loss(g.add(a, b, "z"), Objective(None, "sum", "mean", "mean"))
    assert index_maps.certified_from(g) == 1 and index_maps.certified_from(g, grid=True) == 5
    for length in (4, 5):
        model, inputs = liveness.executed(g, seq=length, batch=1)
        inputs["y"] = torch.ones(1, 2, length, 3)
        (out,), _ = model(None, inputs=inputs)
        grad, = torch.autograd.grad(out.sum(), model.params[model.key("W", 0)])
        assert bool(grad.any()) == index_maps._reads_at(g, frozenset(), length, True)[0][a].some == (length == 5)


def test_a_kernel_window_with_its_own_labels_uses_the_ordinary_transfer():
    from tensor_engine import Graph

    g = Graph()
    f, t, k = (g.dim(name, base_size=n) for name, n in (("f", 8), ("t", 4), ("k", 3)))
    x = g.input("x", f, encoding="dense")
    x.layout = ("batch", t, f)
    z = g.shortconv(x, k, "z")
    g.loss(z)
    ordinary, = index_maps.pulled(g, z.producer, index_maps.ALL)
    assert ordinary.some and position_reads(g)[0][x] == solve._sweep_reads(g)[0][x] == ordinary


def test_a_position_cut_can_be_hidden_by_a_feature_regroup():
    """Neither an unrecorded cut nor a fold followed by a cut transfers a generic seed."""
    from fractions import Fraction
    from tensor_engine import Graph, Objective, Mono

    for form in ("fold", "unrecorded", "feature"):
        g = Graph()
        f, n, j = (g.dim(k, base_size=b) for k, b in (("f", 3), ("n", 5), ("j", 10)))
        x, y = g.input("x", f, encoding="dense"), g.input("y", n, encoding="dense")
        x.layout, y.layout = ("batch", 1, f), ("batch", 2, n)
        a = g.linear(x, n, "W")
        z = g.add(y, a, "z")
        if form == "fold":
            h = g.reshape(z, (j,), "h")
            h.producer.attrs.update(physical_shape=("batch", 1, j), source_batch_axis=0)
            h.layout = ("batch", 1, j)
            u, v = [g.slice(h, (n,), key, select={0: (Fraction(i, 2), Fraction(i + 1, 2))})
                    for i, key in enumerate(("u", "v"))]
            out = g.add(u, g.scale(v, Mono(), "neg", base_factor=-1), "diff")
        else:
            out = g.slice(z, (g.dim("small", base_size=2),), "cut")
            if form == "feature":
                out.producer.attrs["feature_select"] = {0: (Fraction(0), Fraction(2, 5))}
        g.loss(out, Objective(None, "sum", "mean", "mean"))
        assert solve._sweep_reads(g)[0][a].some == (form == "feature")
        if form == "fold":
            model, inputs = liveness.executed(g, {"n": 5, "f": 3, "j": 10}, seq=2, batch=1)
            (result,), _ = model(None, inputs=inputs)
            grad, = torch.autograd.grad(result, model.params[model.key("W", 0)], torch.randn_like(result))
            assert not grad.any()


def test_an_affine_window_in_an_incompatible_frame_keeps_its_ordinary_read():
    from tensor_engine import Graph

    g = Graph()
    f, t, k = (g.dim(name, base_size=n) for name, n in (("f", 8), ("t", 4), ("k", 3)))
    x = g.input("x", f, encoding="dense")
    x.layout = ("batch", t, 8, f)
    g.loss(g.unfold(x, (f, k), "u", {"kind": "tensor", "dimension": 2, "size": 3, "step": 1}))
    assert solve._sweep_reads(g)[0][x] == position_reads(g)[0][x]


def test_bijective_position_packing_can_kill_a_broadcast_inside_a_feature_row():
    """Softmax erases a common shift on the packed pair for every cotangent."""
    from tensor_engine import Graph, Objective, primitives

    g = Graph()
    f, n, j = (g.dim(k, base_size=b, width=int(k == "n")) for k, b in (("f", 3), ("n", 5), ("j", 2)))
    x, y = g.input("x", f, encoding="dense"), g.input("y", n, encoding="dense")
    x.layout, y.layout = ("batch", 1, f), ("batch", 2, n)
    a = g.linear(x, n, "W")
    z = g.add(y, a, "z")
    h = g.reshape(z, (j, n), "fold")
    h.producer.attrs.update(physical_shape=("batch", 1, j, n), source_batch_axis=0)
    h.layout = ("batch", 1, j, n)
    fold = h.producer
    h = g.reshape(h, (n, j), "perm", order=(0, 1, 3, 2))
    h.layout = ("batch", 1, n, j)
    g.loss(g.feature_softmax(h, j, "sm"), Objective(None, "sum", "mean", "mean"))
    decl = primitives.of(fold).index_map(fold)
    assert index_maps._pull_seed(fold, 0, True, False)
    assert not index_maps._separate_rows(fold, decl, decl.inputs[0])
    assert solve._sweep_reads(g)[0][a].unknown
    # Equal inputs give exactly representable probabilities of 1/2. Independent
    # integer cotangents on the two features give opposite derivatives.
    model, inputs = liveness.executed(g, {"n": 5, "f": 3, "j": 2}, seq=2, batch=1)
    (out,), _ = model(None, inputs={k: torch.ones_like(v) for k, v in inputs.items()})
    seed = torch.arange(out.numel(), dtype=out.dtype).reshape_as(out)
    grad, = torch.autograd.grad(out, model.params[model.key("W", 0)], seed)
    assert not grad.any()
