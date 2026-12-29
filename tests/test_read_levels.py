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


def test_a_reconverging_transpose_can_cancel_the_entire_broadcast_adjoint():
    """Even a free cotangent contracts to zero: d(z-zᵀ)/dW vanishes entry by entry."""
    from tensor_engine import ADAM, Graph, Mono, Objective, derive
    from tensor_engine.errors import DerivationError

    for reverse, view in ((False, "direct"), (True, "direct"), (False, "reshape"), (False, "repeated")):
        g = Graph()
        f, n = g.dim("f", base_size=3), g.dim("n", base_size=5, width=1)
        x, y = g.input("x", f, encoding="dense"), g.input("y", n, encoding="dense")
        x.layout, y.layout = ("batch", 1, 1, f), ("batch", 2, 2, n)
        a = g.linear(x, n, "W")
        z = g.add(a, y, "z") if reverse else g.add(y, a, "z")
        other = g.add(y, a, "repeat") if view == "repeated" else z
        t = g.reshape(other, (n,), "transpose", order=(0, 2, 1, 3))
        if view == "reshape":
            t = g.reshape(t, (n,), "another_view")
        neg = g.scale(t, Mono(), "neg", base_factor=-1)
        g.loss(g.add(neg, z, "out") if reverse else g.add(z, neg, "out"), Objective(None, "sum", "mean", "mean"))
        model, inputs = liveness.executed(g, {"f": 3, "n": 5}, seq=2, batch=1)
        (out,), _ = model(None, inputs=inputs)
        seed = torch.arange(out.numel(), dtype=out.dtype).view_as(out)
        grad, = torch.autograd.grad(out, model.params[model.key("W", 0)], seed)
        assert not grad.any() and position_reads(g)[0][a].unknown
        with pytest.raises(DerivationError, match="fixed-grid adjoint"):
            derive(g, optimizer=ADAM)


def test_a_recorded_feature_cut_never_updates_the_other_projection():
    """A multi-position chunk is a cut in exactly the same interval as a canonical feature slice."""
    from fractions import Fraction
    from tensor_engine import ADAM, CoreUnavailableWarning, Graph, Mono, Objective, derive, primitives
    from tensor_engine.defn import run
    from tensor_engine.errors import DerivationError
    from tensor_engine.primitives.base import SUBGAUSSIAN, Tail, term_for

    for k in (0, 1):
        g = Graph()
        f, n, j = (g.dim(key, base_size=b) for key, b in (("f", 3), ("n", 5), ("j", 10)))
        x = g.input("x", f, encoding="dense")
        x.layout = ("batch", 2, 3, f)
        outputs = [g.linear(x, n, w) for w in ("W", "V")]
        both = g.concat(outputs, (j,), "cat")
        both.layout = ("batch", 2, 3, j)
        part = g.slice(both, (n,), "part")
        part.producer.attrs["feature_select"] = {0: (Fraction(k, 2), Fraction(k + 1, 2))}
        part.layout = ("batch", 2, 3, n)
        g.loss(part, Objective(None, "sum", "mean", "mean"))
        model, inputs = liveness.executed(g, {"f": 3, "n": 5, "j": 10}, seq=2, batch=1)
        (out,), _ = model(None, inputs={"x": torch.ones_like(inputs["x"])})
        weights = [model.params[model.key(t.name, 0)] for t in outputs]
        gradients = torch.autograd.grad(out.sum(), weights)
        assert not gradients[1 - k].any()
        torch.testing.assert_close(gradients[k], torch.full_like(gradients[k], 6))
        op = part.producer
        values = torch.arange(60.).reshape(1, 2, 3, 10)
        actual = run.interpret(term_for(primitives.of(op), op), op, [values], None, None)
        torch.testing.assert_close(actual, values.chunk(2, -1)[k])
        reads, _ = position_reads(g)
        assert reads[outputs[1 - k]].unread and reads[outputs[k]].some
        params = derive(g, optimizer=ADAM).params
        assert set(params) == {outputs[k].name} and params[outputs[k].name].grad == Mono()
        with mock.patch.object(core, "_LIB", None):
            unknown, _ = position_reads(g)
            assert all(unknown[x].unknown for x in outputs)
            assert index_maps.position_map(op) == index_maps.PositionMap()
            assert primitives.of(op).entry_tail(op, [Tail(SUBGAUSSIAN, frozenset({j}))]) is None
            with pytest.warns(CoreUnavailableWarning), pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
                derive(g, optimizer=ADAM)


def test_a_singleton_grid_has_a_conditional_step_in_both_operand_orders():
    """A transpose after the product is harmless without a second path."""
    from tensor_engine import ADAM, Graph, Mono, Objective, derive

    for reverse, operation in ((True, "transpose"), (False, "transpose"), (False, "views")):
        g = Graph()
        f, n = g.dim("f", base_size=3), g.dim("n", base_size=5, width=1)
        x, y = g.input("x", f, encoding="dense"), g.input("y", n, encoding="dense")
        x.layout, y.layout = ("batch", 1, 1, f), ("batch", 2, 3, n)
        a = g.linear(x, n, "W")
        z = g.mul(a, y, "z") if reverse else g.mul(y, a, "z")
        out = g.reshape(z, (n,), "transpose", order=(0, 2, 1, 3))
        if operation == "views":
            out = g.reshape(out, (n,), "another_view")
        g.loss(out, Objective(None, "sum", "mean", "mean"))
        model, inputs = liveness.executed(g, {"f": 3, "n": 5}, seq=2, batch=1)
        (value,), _ = model(None, inputs={k: torch.ones_like(v) for k, v in inputs.items()})
        grad, = torch.autograd.grad(value.sum(-1).mean(), model.params[model.key("W", 0)])
        torch.testing.assert_close(grad, torch.ones_like(grad))
        d = derive(g, optimizer=ADAM)
        r = d.params["W"]
        assert not r.unproven and r.eps_gradient == r.grad == Mono()
        premise, = (p for p in d.param_stated["W"] if p.name == "fixed-grid adjoint noncancellation")
        assert premise in d.stated and premise.at == ("z → W",)
        assert position_reads(g)[0][a].unknown
        with mock.patch.object(core, "_LIB", None):
            assert solve._sweep_reads(g)[0][a].unknown
        g.objectives[out] = Objective("value", "sum", "mean", "mean")
        assert solve._sweep_reads(g)[0][a].unknown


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


def test_conditional_grid_threshold_includes_the_second_spatial_axis():
    """The first entry of the slice exists iff T >= 5, regardless of the other axis."""
    from tensor_engine import Graph, Mono, Objective
    from tensor_engine.defn.run import UnboundLayout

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
    # At the certified size five, an empty tensor supplied *instead* of
    # a declared singleton must not bypass Drop on the other operand.
    inputs["x"] = inputs["x"].new_empty((1, 1, 0, 3))
    with pytest.raises(UnboundLayout, match="non-singleton"):
        model(None, inputs=inputs)


def test_bijective_position_packing_can_kill_a_broadcast_inside_a_feature_row():
    """Softmax erases a common shift on the packed pair for every cotangent."""
    from tensor_engine import ADAM, Graph, Objective, derive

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
    assert index_maps._pull_seed(fold, 0, True, False)
    assert solve._sweep_reads(g)[0][a].unknown
    # Equal inputs give exactly representable probabilities of 1/2. Independent
    # integer cotangents on the two features give opposite derivatives.
    model, inputs = liveness.executed(g, {"n": 5, "f": 3, "j": 2}, seq=2, batch=1)
    (out,), _ = model(None, inputs={k: torch.ones_like(v) for k, v in inputs.items()})
    seed = torch.arange(out.numel(), dtype=out.dtype).reshape_as(out)
    grad, = torch.autograd.grad(out, model.params[model.key("W", 0)], seed)
    assert not grad.any()
    r = derive(g, optimizer=ADAM).params["W"]
    assert r.unproven and r.proven_grad is r.eps_gradient is None


def test_disjoint_feature_pulls_do_not_depend_on_slice_creation_order():
    """Both halves add with coefficient one; the position mean cancels the two copies."""
    from fractions import Fraction
    from tensor_engine import ADAM, Graph, Mono, Objective, derive
    from tensor_engine.errors import DerivationError

    for order in ((0, 1), (1, 0), (0, 0)):
        g = Graph()
        f, n, j = (g.dim(key, base_size=b) for key, b in (("f", 3), ("n", 5), ("j", 10)))
        x, y = g.input("x", f, encoding="dense"), g.input("y", j, encoding="dense")
        x.layout, y.layout = ("batch", 1, f), ("batch", 2, j)
        a = g.linear(x, j, "W")
        z = g.add(a, y, "z")
        a, b = [g.slice(z, (n,), str(i), select={0: (Fraction(k, 2), Fraction(k + 1, 2))})
                for i, k in enumerate(order)]
        # Repeated cut minus itself cancels at every entry.
        if order[0] == order[1]:
            b = g.scale(b, Mono(), "neg", base_factor=-1)
        g.loss(g.add(a, b, "out"), Objective(None, "sum", "mean", "mean"))
        if order[0] == order[1]:
            with pytest.raises(DerivationError, match="fixed-grid adjoint"):
                derive(g, optimizer=ADAM)
        else:
            r = derive(g, optimizer=ADAM).params["W"]
            assert not r.unproven and r.eps_gradient == r.grad == Mono()


def test_a_bias_does_not_hide_competing_feeds_of_a_broadcast():
    """The difference is b - c when W is shared; otherwise the two projections receive opposite unit pulls."""
    from tensor_engine import ADAM, Graph, Mono, Objective, derive
    from tensor_engine.errors import DerivationError

    for shared in (True, False):
        g = Graph()
        f, n = g.dim("f", base_size=3), g.dim("n", base_size=5, width=1)
        x, y = g.input("x", f, encoding="dense"), g.input("y", n, encoding="dense")
        x.layout, y.layout = ("batch", 1, f), ("batch", 2, n)
        u = g.linear(x, n, "W")
        v = u if shared else g.linear(x, n, "V")
        left = g.add(y, g.bias(u, "b"), "left")
        right = g.add(y, g.bias(v, "c"), "right")
        out = g.add(left, g.scale(right, Mono(), "neg", base_factor=-1), "out")
        g.loss(out, Objective(None, "sum", "mean", "mean"))
        model, inputs = liveness.executed(g, {"f": 3, "n": 5}, seq=2, batch=1)
        (value,), _ = model(None, inputs={k: torch.ones_like(v) for k, v in inputs.items()})
        names = ["W"] if shared else ["W", "V"]
        grads = torch.autograd.grad(value.sum(-1).mean(), [model.params[model.key(k, 0)] for k in names])
        if shared:
            assert not grads[0].any()
            with pytest.raises(DerivationError, match="fixed-grid adjoint"):
                derive(g, optimizer=ADAM)
        else:
            d = derive(g, optimizer=ADAM)
            for name, grad, sign in zip(names, grads, [1, -1]):
                torch.testing.assert_close(grad, torch.full_like(grad, sign))
                assert d.params[name].grad == d.params[name].eps_gradient == Mono()
        with mock.patch.object(core, "_LIB", None):
            assert solve._sweep_reads(g)[0][u].unknown


def test_the_executed_kernel_enforces_a_singleton_drop():
    """Native broadcasting would accept a two-row input at a checked singleton."""
    from tensor_engine import Graph
    from tensor_engine.defn.run import UnboundLayout

    for combine in (Graph.add, Graph.mul):
        g = Graph()
        f = g.dim("f", base_size=3)
        x, y = (g.input(k, f, encoding="dense") for k in ("x", "y"))
        x.layout, y.layout = ("batch", 1, f), ("batch", 2, f)
        z = combine(g, x, y, "z")
        g.loss(z)
        model, inputs = liveness.executed(g, seq=2, batch=1)
        assert solve._sweep_reads(g)[0][x].some
        inputs["x"] = torch.ones_like(inputs["y"])
        with pytest.raises(UnboundLayout, match="non-singleton"):
            model(None, inputs=inputs)


def test_a_fixed_pull_through_a_saturated_temperature_and_a_two_axis_normalizer():
    """Neither an O(1) temperature nor an orthogonal RMS pull changes the projected entry order."""
    from math import exp, tanh
    from tensor_engine import ADAM, CoreUnavailableWarning, Graph, Mono, Objective, derive

    for normalized in (False, True):
        g = Graph()
        f = g.dim("f", base_size=3)
        n, j = g.dim("n", base_size=4, width=1), g.dim("j", base_size=2)
        dims = (n, j) if normalized else (n,)
        x, y = g.input("x", f, encoding="dense"), g.input("y", dims, encoding="dense")
        x.layout, y.layout = ("batch", 1, f), ("batch", 2, *dims)
        z = g.add(y, g.linear(x, dims, "W"), "z")
        if normalized:
            out = g.norm(z, "norm", gain=False, over=dims, eps=0.)
        else:
            t = g.scale(z, Mono(), "temperature", base_factor=.5)
            out = g.act(g.act(t, "tanh", "saturated"), "exp", "gate")
        g.loss(out, Objective(None, "sum", "mean", "mean"))
        model, inputs = liveness.executed(g, {"f": 3, "n": 4, "j": 2}, seq=2, batch=1)
        weight = model.params[model.key("W", 0)]
        with torch.no_grad():
            weight.zero_()
        inputs = {k: torch.ones_like(v) for k, v in inputs.items()}
        seed = torch.ones_like(inputs["y"])
        if normalized:
            # Alternating signs on different axes: unit RMS and dot(y, seed) = 0.
            inputs["y"][..., 1] = -1
            seed[..., ::2, :] = -1
            want = seed[0, 0].unsqueeze(-1).expand_as(weight)
        else:
            want = torch.full_like(weight, .5 * exp(tanh(.5)) * (1 - tanh(.5)**2))
        (value,), _ = model(None, inputs=inputs)
        grad, = torch.autograd.grad((value * seed).sum() / 2, weight)
        torch.testing.assert_close(grad, want)
        r = derive(g, optimizer=ADAM).params["W"]
        assert not r.unproven and r.eps_gradient == r.grad == Mono()
        with mock.patch.object(core, "_LIB", None), pytest.warns(CoreUnavailableWarning):
            fallback = derive(g, optimizer=ADAM).params["W"]
            assert fallback.unproven and fallback.proven_grad is fallback.eps_gradient is None


def test_an_empty_unit_slice_can_broadcast_against_an_empty_peer():
    from tensor_engine import Graph

    for combine in (Graph.add, Graph.mul):
        for reverse in (False, True):
            g = Graph()
            f = g.dim("f", base_size=3)
            x, y = (g.input(k, f, encoding="dense") for k in ("x", "y"))
            x.layout, y.layout = ("batch", 1, f), ("batch", 0, f)
            a = g.slice(x, (f,), "empty", position_index=(1, slice(1, 2)))
            g.loss(combine(g, y, a, "z") if reverse else combine(g, a, y, "z"))
            model, inputs = liveness.executed(g, seq=1, batch=1)
            inputs["x"].requires_grad_()
            (out,), _ = model(None, inputs=inputs)
            grad, = torch.autograd.grad(out.sum(), inputs["x"])
            assert out.shape == (1, 0, 3) and not grad.any()
            assert not solve._sweep_reads(g)[0][a].some


def test_an_empty_selection_does_not_add_a_regroup_without_the_core():
    from tensor_engine import Graph, lipschitz, primitives

    g = Graph()
    f, p, q = (g.dim(key, base_size=b) for key, b in (("f", 6), ("p", 2), ("q", 3)))
    x = g.input("x", f, encoding="dense")
    x.layout = ("batch", 2, f)
    selected = g.slice(x, (p, q), "selected", select={}).producer
    view = g.reshape(x, (p, q), "view").producer
    for op, certified in ((selected, False), (view, True)):
        assert index_maps._pull_seed(op, 0, True, False) is certified
        value = torch.arange(12.).reshape(1, 2, 6)
        ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
        torch.testing.assert_close(primitives.of(op).run(op, [value], None, ctx), value.view(1, 2, 2, 3))
    ctx = type("Sizes", (), {"numel": staticmethod(lambda dims: 6)})()
    signal = lipschitz.Measured("rms", lipschitz.const(1), lipschitz.const(6))
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            assert primitives.of(selected).lipschitz(selected, [signal], None, ctx).reads == ("max",)
            assert primitives.of(view).lipschitz(view, [signal], None, ctx).reads == ("rms",)
    assert primitives.of(view).index_map(view).inputs[0].regroups == (index_maps.Regroup(f, p, q, 2, True),)
    with mock.patch.object(core, "_LIB", None):
        for op in (selected, view):
            assert not primitives.of(op).index_map(op).inputs[0].regroups


def test_slices_partition_a_projection_output_but_not_its_dense_inputs():
    """Splitting a projection into structural copies must check the cut at the original output.
    Unrelated mixing projections with one slice each have no such common feature frame."""
    from fractions import Fraction
    from tensor_engine import Graph, Objective, parts
    from tensor_engine.errors import DerivationError

    for shared in (True, False):
        g = Graph()
        f, n, j = (g.dim(k, base_size=b) for k, b in (("f", 3), ("n", 4), ("j", 8)))
        x, y = g.input("x", f, encoding="dense"), g.input("y", n, encoding="dense")
        x.layout, y.layout = ("batch", 1, f), ("batch", 2, n)
        a = g.linear(x, n, "W")
        z = g.add(y, a, "z")
        u = g.linear(z, j, "U")
        v = u if shared else g.linear(z, j, "V")
        left = g.slice(u, (n,), "first", select={0: (0, Fraction(1, 2))})
        right = g.slice(v, (n,), "last", select={0: (Fraction(1, 2), 1)})
        g.loss(g.add(left, right, "join"), Objective(None, "sum", "mean", "mean"))
        if shared:
            split = parts.slices_of(g).graph
            assert split is not None
            for graph in (g, split):
                assert solve._sweep_reads(graph)[0][graph.tensors["W"]].some
        else:
            with pytest.raises(DerivationError, match="fixed-grid adjoint"):
                solve._sweep_reads(g)


def test_a_multicut_followed_by_a_radix_change_is_not_an_axiswise_window():
    """(8,12) → (4,6) → (2,12), then half of axis two, keeps rows 0 and 2, not columns 0:3."""
    from fractions import Fraction
    from tensor_engine import Graph

    g = Graph()
    r, c, p, q = (g.dim(k, base_size=b) for k, b in (("r", 8), ("c", 12), ("p", 2), ("q", 6)))
    x = g.input("x", (r, c), encoding="dense")
    x.layout = ("batch", 1, r, c)
    half = (0, Fraction(1, 2))
    a = g.slice(x, (p, c), "reshape", select={0: half, 1: half})
    # The second crop is recorded without a redundant slice flag.
    z = g.reshape(a, (p, q), "crop")
    z.producer.attrs["feature_select"] = {1: half}
    g.loss(z)
    model, inputs = liveness.executed(g, {"r": 8, "c": 12, "p": 2, "q": 6}, seq=1, batch=1)
    value = inputs["x"].requires_grad_()
    (out,), _ = model(None, inputs=inputs)
    torch.testing.assert_close(out, value[:, :, :4:2, :6])
    grad, = torch.autograd.grad(out.sum(), value)
    expected = torch.zeros_like(grad)
    expected[:, :, :4:2, :6] = 1
    torch.testing.assert_close(grad, expected)
    read = position_reads(g)[0][x]
    assert read.unknown and not read.features


def test_a_native_polynomial_kernel_cannot_skip_a_checked_drop():
    """The same singleton contract applies to an independently provided term and its optimized kernel."""
    from tensor_engine import Graph
    from tensor_engine.defn import pointwise, reads, term
    from tensor_engine.defn.run import UnboundLayout
    from tensor_engine.graph import Op, Tensor
    from tensor_engine.primitives.base import Primitive

    class ProductPlus(Primitive):
        def defn(self, op):
            a, b = pointwise.inputs(op)
            out = term.co("add", term.co("mul", a, b), b)
            return term.Defn(out, lambda xs, w, ctx: torch.addcmul(xs[1], xs[0], xs[1]))

    g = Graph()
    d = g.dim("d", base_size=3)
    x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
    x.layout, y.layout = ("batch", 1, d), ("batch", 2, d)
    op = Op("probe", (x, y), Tensor("out", (d,), layout=y.layout))
    rule = ProductPlus()
    defn = rule.defn(op)
    maps = reads.reads(op, defn).index_map.inputs
    assert index_maps._grid_reads(op, defn, maps)[0].positions == "all"
    a, b = torch.ones(1, 1, 3, requires_grad=True), torch.arange(6.).reshape(1, 2, 3)
    out = rule.run(op, [a, b], None, None)
    torch.testing.assert_close(out, 2 * b)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), a)[0], b.sum(1, keepdim=True))
    with pytest.raises(UnboundLayout, match="non-singleton"):
        rule.run(op, [a.expand_as(b), b], None, None)


def test_physical_views_do_not_turn_an_unrecorded_selection_into_a_seed():
    from tensor_engine import Graph

    g = Graph()
    f, p, q = (g.dim(k, base_size=b) for k, b in (("f", 6), ("p", 2), ("q", 3)))
    x = g.input("x", f, encoding="dense")
    x.layout = ("batch", 2, f)
    for make, eligible in ((g.reshape, True), (g.slice, False)):
        physical = make(x, (p, q), f"physical{len(g.ops)}").producer
        physical.attrs.update(physical_shape=("batch", 2, p, q), source_batch_axis=0)
        identity = make(x, (f,), f"identity{len(g.ops)}").producer
        identity.attrs["physical_identity"] = True
        for op in (identity, physical):
            assert index_maps._pull_seed(op, 0, True, False) is eligible


def test_no_core_execution_cannot_ignore_an_inconsistent_feature_cut():
    from fractions import Fraction
    from tensor_engine import Graph, primitives
    from tensor_engine.errors import UnsupportedMeasurementError

    g = Graph()
    f = g.dim("f", base_size=4)
    x = g.input("x", f, encoding="dense")
    x.layout = ("batch", 2, 3, f)
    op = g.slice(x, (f,), "cut").producer
    op.attrs["feature_select"] = {0: (0, Fraction(1, 2))}
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    with mock.patch.object(core, "_LIB", None), pytest.raises(UnsupportedMeasurementError, match=core.UNAVAILABLE.name):
        primitives.of(op).run(op, [torch.ones(1, 2, 3, 4)], None, ctx)
    with pytest.raises(ValueError, match="sliced feature reshape"):
        primitives.of(op).run(op, [torch.ones(1, 2, 3, 4)], None, ctx)


def test_malformed_selections_cannot_supply_a_physical_seed():
    from tensor_engine import Graph, primitives

    g = Graph()
    d, p, q = (g.dim(k, base_size=b) for k, b in (("d", 6), ("p", 2), ("q", 3)))
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    op = g.slice(x, (p, q), "part").producer
    for spelling in ("select", "feature_select"):
        op.attrs[spelling] = []
        with pytest.raises(ValueError, match="interval map"):
            index_maps._pull_seed(op, 0, True, False)
        with mock.patch.object(core, "_LIB", None), pytest.raises(ValueError, match="interval map"):
            primitives.of(op).run(op, [torch.ones(1, 2, 6)], None, None)
        del op.attrs[spelling]
    op.attrs["position_index"] = (1, slice(0, 1))
    op.attrs["physical_shape"] = ("batch", 2, p, q)
    with pytest.raises(ValueError, match="separate the cut"):
        primitives.of(op).index_map(op)


def test_an_inserted_axis_does_not_inherit_the_removed_singleton_check():
    """Only the first Drop binds the original input. A native kernel does not check intermediate extents."""
    from tensor_engine.defn import run, term
    from tensor_engine.graph import Op, Tensor

    p = term.Label("p", term.POSITION, width=1, extent=1)
    x = term.Input((term.B, p), 0)
    first = term.move((term.B,), term.Drop(p), x)
    again = term.move((term.B, p), term.Bc(p, 2), first)
    last = term.move((term.B,), term.Drop(p), again)
    source = Tensor("source", (), layout=("batch", 1))
    op = Op("probe", (source,), Tensor("out", (), layout=("batch",)))
    maps = [index_maps.Map("top", "top")]
    assert index_maps._grid_reads(op, term.Defn(first), maps)[0].positions == "all"
    assert index_maps._grid_reads(op, term.Defn(last), maps) == maps
    with pytest.raises(run.UnboundLayout, match="non-singleton"):
        run.interpret(term.Defn(last), op, [torch.ones(1, 1)], None, None)


def test_physical_coordinate_instructions_cannot_shadow_one_another():
    from tensor_engine import Graph, primitives

    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    for attrs in (dict(physical_identity=True, physical_index=(1, 0)),
                  dict(order=(0, 1, 2), physical_index=(1, 0)),
                  dict(physical_shape=x.layout, source_batch_axis=0, physical_index=(1, 0)),
                  dict(physical_identity=True, order=(0, 2, 1))):
        op = g.reshape(x, (d,), f"view{len(g.ops)}").producer
        op.attrs.update(attrs)
        with pytest.raises(ValueError, match="coordinate change"):
            index_maps._pull_seed(op, 0, True, False)
        for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
            with context, pytest.raises(ValueError, match="coordinate change"):
                primitives.of(op).run(op, [torch.ones(1, 2, 3)], None, None)


def test_a_physical_identity_validates_the_new_factorization():
    from tensor_engine import Graph, primitives

    g = Graph()
    d, p, q = (g.dim(k, base_size=b) for k, b in (("d", 6), ("p", 2), ("q", 3)))
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    data = torch.arange(12.).reshape(1, 2, 6)
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    for dims, valid in (((p, q), True), ((p,), False)):
        op = g.reshape(x, dims, f"view{len(g.ops)}").producer
        op.attrs["physical_identity"] = True
        if valid:
            op.output.layout = op.output.placement = ("batch", 2, ("mul", p, q))
        assert index_maps._pull_seed(op, 0, True, False) is valid
        for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
            with context:
                if valid:
                    torch.testing.assert_close(primitives.of(op).run(op, [data], None, ctx), data)
                    with pytest.raises(ValueError, match="feature volume"):
                        primitives.of(op).run(op, [data[..., :5]], None, ctx)
                else:
                    with pytest.raises(ValueError, match="feature volume"):
                        primitives.of(op).run(op, [data], None, ctx)


def test_only_the_original_canonical_crop_has_a_feature_relation_without_the_core():
    from fractions import Fraction
    from tensor_engine import Graph, primitives
    from tensor_engine.errors import UnsupportedMeasurementError

    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    for spelling in ("select", "feature_select"):
        for canonical in (True, False):
            g = Graph()
            d, p = g.dim("d", base_size=6), g.dim("p", base_size=3)
            x = g.input("x", d, encoding="dense")
            x.layout = ("batch", 2, d)
            op = (g.slice if canonical else g.reshape)(x, (p,), "cut").producer
            op.attrs[spelling] = {0: (0, Fraction(1, 2))}
            g.loss(op.output)
            rule = primitives.of(op)
            assert rule.index_map(op).inputs[0].features == (("take", p, d, 0, Fraction(1, 2)),)
            values = torch.arange(12.).reshape(1, 2, 6)
            torch.testing.assert_close(rule.run(op, [values], None, ctx), values[..., :3])
            with mock.patch.object(core, "_LIB", None):
                assert bool(rule.index_map(op).inputs[0].features) is (canonical and spelling == "select")
                assert solve._sweep_reads(g)[0][x].unknown
                if spelling == "select":
                    torch.testing.assert_close(rule.run(op, [values], None, ctx), values[..., :3])
                else:
                    with pytest.raises(UnsupportedMeasurementError, match=core.UNAVAILABLE.name):
                        rule.run(op, [values], None, ctx)


def test_unmarked_crop_refactorization_cannot_alias_the_original_trailing_axis():
    """The repeated trailing d is not preserved: output coordinate (0, 2) comes from input (1, 0)."""
    from fractions import Fraction
    from tensor_engine import Graph, primitives
    from tensor_engine.defn import run

    g = Graph()
    f, d, p = (g.dim(k, base_size=b) for k, b in (("f", 6), ("d", 4), ("p", 3)))
    x = g.input("x", (f, d), encoding="dense")
    x.layout = ("batch", 2, f, d)
    z = g.reshape(x, (p, d), "z")
    op = z.producer
    op.attrs["select"] = {1: (0, Fraction(1, 2))}
    g.loss(z)
    rule = primitives.of(op)
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    values = torch.arange(48.).reshape(1, 2, 6, 4)
    want = values[..., :2].reshape(1, 2, 3, 4)
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            assert rule.axis_links(op) == []
            torch.testing.assert_close(rule.run(op, [values], None, ctx), want)
            torch.testing.assert_close(run.interpret(rule.defn(op), op, [values], None, ctx), want)
            assert solve._sweep_reads(g)[0][x].unknown


def test_feature_and_spatial_axes_of_equal_extent_are_not_interchangeable():
    from fractions import Fraction
    from tensor_engine import Graph, primitives
    from tensor_engine.errors import UnlinkedAxes

    g = Graph()
    d, h = g.dim("d", base_size=4), g.dim("h", base_size=2)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 4, 2, d)
    op = g.slice(x, (h,), "cut").producer
    op.attrs["feature_select"] = {0: (0, Fraction(1, 2))}
    rule = primitives.of(op)
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    data = torch.arange(32.).reshape(1, 4, 2, 4).requires_grad_()
    out = rule.run(op, [data], None, ctx)
    torch.testing.assert_close(out, data[..., :2])
    seed = torch.arange(1., 17.).reshape_as(out)
    grad, = torch.autograd.grad(out, data, seed)
    torch.testing.assert_close(grad, torch.nn.functional.pad(seed, (0, 2)))
    assert rule.index_map(op).inputs[0].features == (("take", h, d, 0, Fraction(1, 2)),)

    x.layout = ("batch", d, 2, 4)
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            with pytest.raises(UnlinkedAxes, match="trailing"):
                rule.run(op, [data], None, ctx)
            with pytest.raises(UnlinkedAxes, match="trailing"):
                rule.index_map(op)


def test_a_feature_cut_requires_the_same_physical_binding_on_its_output():
    from fractions import Fraction
    from tensor_engine import Graph, primitives
    from tensor_engine.errors import UnlinkedAxes

    g = Graph()
    d, h = g.dim("d", base_size=4), g.dim("h", base_size=2)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    y = g.slice(x, (h,), "cut", select={0: (0, Fraction(1, 2))})
    op, data = y.producer, torch.arange(8.).reshape(1, 2, 4).requires_grad_()
    rule = primitives.of(op)
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            y.layout = ("batch", 2, h)
            out = rule.run(op, [data], None, ctx)
            assert out[0, 0, 1] == data[0, 0, 1]
            grad, = torch.autograd.grad(out[0, 0, 1], data)
            assert grad.nonzero().tolist() == [[0, 0, 1]]
            y.layout = ("batch", h, 2)
            with pytest.raises(UnlinkedAxes, match="trailing"):
                rule.run(op, [data], None, ctx)
            with pytest.raises(UnlinkedAxes, match="trailing"):
                rule.index_map(op)


def test_a_position_selector_cannot_reindex_a_cropped_feature():
    from fractions import Fraction
    from tensor_engine import Graph, primitives
    from tensor_engine.errors import UnlinkedAxes

    g = Graph()
    d, h, p = (g.dim(k, base_size=b) for k, b in (("d", 8), ("h", 4), ("p", 2)))
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 4, d)
    half = {0: (0, Fraction(1, 2))}
    y = g.slice(x, (h,), "cut", select=half)
    z = g.slice(y, (p,), "again", select=half)
    data = torch.arange(32.).reshape(1, 4, 8).requires_grad_()
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    reverse = [3, 2, 1, 0]
    op = y.producer
    op.attrs["position_index"] = (1, reverse)
    a = primitives.of(op).run(op, [data], None, ctx)
    out = primitives.of(z.producer).run(z.producer, [a], None, ctx)
    torch.testing.assert_close(out, data[:, reverse, :2])
    grad, = torch.autograd.grad(out[0, 0, 1], data)
    assert grad.nonzero().tolist() == [[0, 3, 1]]
    for axis in (2, -1):
        op.attrs["position_index"] = (axis, reverse)
        with pytest.raises(UnlinkedAxes, match="lead"):
            primitives.of(op).run(op, [data], None, ctx)
        with pytest.raises(UnlinkedAxes, match="lead"):
            primitives.of(op).index_map(op)


def test_a_retained_batch_digit_uses_the_real_batch_axis():
    from tensor_engine import Graph, primitives
    from tensor_engine.defn import run
    from tensor_engine.errors import UnlinkedAxes

    g = Graph()
    f = g.dim("f", base_size=4)
    x = g.input("x", f, encoding="dense")
    x.layout = ("batch", 2, f)
    op = g.reshape(x, (f,), "view").producer
    rule = primitives.of(op)
    data = torch.arange(24.).reshape(3, 2, 4)
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    op.attrs.update(physical_shape=("batch", "infer", f), source_batch_axis=-3)
    assert index_maps._pull_seed(op, 0, True, False)
    torch.testing.assert_close(rule.run(op, [data], None, ctx), data)
    torch.testing.assert_close(run.interpret(rule.defn(op), op, [data], None, ctx), data)
    op.attrs["source_batch_axis"] = 1
    with pytest.raises(UnlinkedAxes, match="batch"):
        index_maps._pull_seed(op, 0, True, False)
    with pytest.raises(UnlinkedAxes, match="batch"):
        rule.run(op, [data], None, ctx)


def test_a_repeated_feature_selector_is_not_a_pure_position_gather():
    from tensor_engine import Graph
    from tensor_engine.errors import UnlinkedAxes

    for axis in (2, -1):
        for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
            with context, pytest.raises(UnlinkedAxes, match="lead"):
                g = Graph()
                d = g.dim("d", base_size=4)
                x = g.input("x", d, encoding="dense")
                x.layout = ("batch", 2, d)
                g.slice(x, (d,), "repeat", select={}, position_index=(axis, [0] * 4))


@pytest.mark.parametrize("physical", [False, True])
def test_a_view_cannot_change_row_roles_even_when_the_sizes_agree(physical):
    from tensor_engine import ADAM, Graph, Objective, derive, primitives
    from tensor_engine.defn.reads import movement_wire

    g = Graph()
    d = g.dim("d", base_size=2)
    x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
    x.layout, y.layout = ("batch", 1, d), ("batch", 2, d)
    a = g.linear(x, d, "W")
    z = g.add(y, a, "z")
    v = g.reshape(z, (d,), "view")
    if physical:
        v.producer.attrs["physical_identity"] = True
    v.layout = v.placement = ("batch", d, 2)
    out = g.reshape(v, (d,), "transpose", order=(0, 2, 1))
    out.layout = out.placement = ("batch", 2, d)
    g.loss(out, Objective(None, "sum", "mean", "mean"))
    model, inputs = liveness.executed(g, {"d": 2}, seq=2, batch=1)
    data = torch.arange(4., dtype=torch.float64).reshape(1, 2, 2).requires_grad_()
    inputs.update(x=torch.zeros_like(inputs["x"]), y=data)
    (value,), _ = model(None, inputs=inputs)
    torch.testing.assert_close(value, data.transpose(1, 2))
    grad, = torch.autograd.grad(value[0, 0, 1], data)
    assert grad.nonzero().tolist() == [[0, 1, 0]]
    op = v.producer
    assert movement_wire(op, primitives.of(op).defn(op), "reads.rows") is None
    assert not index_maps._pull_seed(op, 0, True, False)
    assert solve._sweep_reads(g)[0][a].unknown
    assert primitives.of(op).local_along(op, d, 0) is None
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            assert not primitives.of(op).axis_links(op)
    g.loss_inputs.clear()
    g.objectives.clear()
    g.loss(g.feature_softmax(out, d, "softmax"), Objective(None, "sum", "mean", "mean"))
    model, inputs = liveness.executed(g, {"d": 2}, seq=2, batch=1)
    (value,), _ = model(None, inputs={k: torch.ones_like(t) for k, t in inputs.items()})
    seed = torch.arange(value.numel(), dtype=value.dtype).reshape_as(value)
    grad, = torch.autograd.grad(value, model.params[model.key("W", 0)], seed)
    assert not grad.any() and solve._sweep_reads(g)[0][a].unknown
    r = derive(g, optimizer=ADAM).params["W"]
    assert r.unproven and r.eps_gradient is r.proven_grad is None


def test_a_repeated_position_relabelled_as_a_feature_does_not_inherit_independence():
    from tensor_engine import Graph, primitives
    from tensor_engine.primitives.base import SUBGAUSSIAN, Tail

    for axis in (1, -2):
        g = Graph()
        d = g.dim("d", base_size=2)
        x = g.input("x", d, encoding="dense")
        x.layout = ("batch", 2, d)
        y = g.slice(x, (d,), "repeat", position_index=(axis, [0, 0]))
        y.layout = y.placement = ("batch", d, 2)
        op, tail = y.producer, Tail(SUBGAUSSIAN, frozenset({d}))
        ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
        for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
            with context:
                rule = primitives.of(op)
                out = rule.run(op, [torch.arange(4.).reshape(1, 2, 2)], None, ctx)
                assert torch.equal(out[:, 0], out[:, 1])
                assert rule.entry_tail(op, [tail]) is None
                assert rule.local_along(op, d, 0) is None
                assert not rule.axis_links(op)


def test_identity_factoring_cannot_pack_across_rows_or_preserve_a_changed_stride():
    from tensor_engine import Graph, primitives
    from tensor_engine.primitives.base import SUBGAUSSIAN, Tail

    g = Graph()
    d, p, q, j = (g.dim(k, base_size=b) for k, b in (("d", 2), ("p", 2), ("q", 3), ("j", 6)))
    x = g.input("x", (d, p), encoding="dense")
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    for separated in (True, False):
        x.layout = x.placement = ("batch", d, 2, p) if separated else ("batch", 2, d, p)
        v = g.reshape(x, (p, d), f"view{len(g.ops)}")
        v.producer.attrs["physical_identity"] = True
        v.layout = v.placement = ("batch", p, d, 2) if separated else ("batch", 2, p, d)
        op, data = v.producer, torch.arange(8.).reshape(1, 2, 2, 2).requires_grad_()
        rule = primitives.of(op)
        for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
            with context:
                out = rule.run(op, [data], None, ctx)
                at = (0, 0, 1, 0) if separated else (0, 0, 0, 1)
                grad, = torch.autograd.grad(out[at], data)
                assert grad.nonzero().tolist() == [list(at)]
                assert rule.local_along(op, d, 0) is not True
                tail = rule.entry_tail(op, [Tail(SUBGAUSSIAN, frozenset({d}))])
                assert tail is None or d not in tail.along
                if separated:
                    assert not rule.axis_links(op) and rule.index_map(op).rows is None
                    assert not index_maps._pull_seed(op, 0, True, False)
    # The leading digit d retains its stride when the suffix factors alone change.
    u = g.input("packed", (d, p, q), encoding="dense")
    u.layout = ("batch", 2, ("mul", d, p, q))
    v = g.reshape(u, (d, j), "packed_view")
    v.producer.attrs["physical_identity"] = True
    v.layout = v.placement = ("batch", 2, ("mul", d, j))
    assert primitives.of(v.producer).local_along(v.producer, d, 0) is True


def test_a_separated_identity_followed_by_softmax_has_no_broadcast_lower():
    from tensor_engine import Graph, Objective

    g = Graph()
    d, p = (g.dim(k, base_size=2) for k in ("d", "p"))
    x, y = g.input("x", d, encoding="dense"), g.input("y", (d, p), encoding="dense")
    x.layout, y.layout = ("batch", 1, d), ("batch", 2, d, p)
    a = g.linear(x, (d, p), "W")
    z = g.add(y, a, "z")
    u = g.reshape(z, (d, p), "separate", order=(0, 2, 1, 3))
    u.layout = u.placement = ("batch", d, 2, p)
    v = g.reshape(u, (p, d), "view")
    v.producer.attrs["physical_identity"] = True
    v.layout = v.placement = ("batch", p, d, 2)
    out = g.reshape(v, (p, d), "transpose", order=(0, 3, 1, 2))
    out.layout = out.placement = ("batch", 2, p, d)
    g.loss(g.feature_softmax(out, d, "softmax"), Objective(None, "sum", "mean", "mean"))
    model, inputs = liveness.executed(g, {"p": 2, "d": 2}, seq=2, batch=1)
    (value,), _ = model(None, inputs={k: torch.ones_like(v) for k, v in inputs.items()})
    seed = torch.arange(value.numel(), dtype=value.dtype).reshape_as(value)
    grad, = torch.autograd.grad(value, model.params[model.key("W", 0)], seed)
    assert not grad.any() and solve._sweep_reads(g)[0][a].unknown


def test_identity_cannot_turn_two_storage_axes_into_different_factors():
    from tensor_engine import Graph, primitives

    g = Graph()
    d, p, j, k = (g.dim(a, base_size=b) for a, b in (("d", 2), ("p", 6), ("j", 3), ("k", 4)))
    x = g.input("x", (d, p), encoding="dense")
    x.layout = ("batch", 1, d, p)
    v = g.reshape(x, (j, k), "view")
    v.producer.attrs["physical_identity"] = True
    v.layout = v.placement = ("batch", 1, j, k)
    actual = g.reshape(x, (j, k), "reshape")
    part = g.slice(actual, (d, k), "part", select={0: (0, 2 / 3)})
    data = torch.arange(12.).reshape(1, 1, 2, 6).requires_grad_()
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            assert not index_maps._pull_seed(v.producer, 0, True, False)
            with pytest.raises(ValueError, match="feature volume"):
                primitives.of(v.producer).run(v.producer, [data], None, ctx)
            moved = primitives.of(actual.producer).run(actual.producer, [data], None, ctx)
            out = primitives.of(part.producer).run(part.producer, [moved], None, ctx)
            grad, = torch.autograd.grad(out[0, 0, 1, 0], data)
            assert grad.nonzero().tolist() == [[0, 0, 0, 4]]


def test_a_physically_reordered_identity_does_not_inherit_logical_strides():
    from tensor_engine import Graph, primitives
    from tensor_engine.primitives.base import SUBGAUSSIAN, Tail

    g = Graph()
    d, p, q = (g.dim(k, base_size=2) for k in ("d", "p", "q"))
    x = g.input("x", (d, p, q), encoding="dense")
    x.layout = x.placement = ("batch", 2, p, d, q)
    v = g.reshape(x, (d, q, p), "view")
    v.producer.attrs["physical_identity"] = True
    v.layout = v.placement = ("batch", 2, d, q, p)
    op = v.producer
    data = torch.arange(16.).reshape(1, 2, 2, 2, 2).requires_grad_()
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            rule = primitives.of(op)
            out = rule.run(op, [data], None, ctx)
            grad, = torch.autograd.grad(out[0, 0, 0, 1, 0], data)
            assert grad.nonzero().tolist() == [[0, 0, 0, 1, 0]]
            assert not rule.axis_links(op) and rule.local_along(op, d, 0) is None
            assert rule.entry_tail(op, [Tail(SUBGAUSSIAN, frozenset({d}))]) is None


def test_the_unplaced_input_batch_is_canonical_not_an_arbitrary_extent():
    from tensor_engine import Graph, primitives
    from tensor_engine.errors import UnlinkedAxes

    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    op = g.reshape(x, (d,), "view").producer
    data = torch.arange(24.).reshape(2, 3, 4)
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    op.attrs["physical_shape"] = ("batch", "infer", d)
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            for axis in (0, -3):
                op.attrs["source_batch_axis"] = axis
                torch.testing.assert_close(primitives.of(op).run(op, [data], None, ctx), data)
            op.attrs["source_batch_axis"] = 1
            with pytest.raises(UnlinkedAxes, match="batch"):
                primitives.of(op).run(op, [data], None, ctx)


def test_identity_cannot_regroup_storage_axes_even_with_the_same_logical_dims():
    from tensor_engine import Graph, primitives

    g = Graph()
    a, b, c = (g.dim(k, base_size=2) for k in ("a", "b", "c"))
    x = g.input("x", (a, b, c), encoding="dense")
    x.layout = x.placement = ("batch", 1, ("mul", a, b), c)
    v = g.reshape(x, x.dims, "v")
    v.producer.attrs["physical_identity"] = True
    v.layout = v.placement = ("batch", 1, a, ("mul", b, c))
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    data = torch.arange(8.).reshape(1, 1, 4, 2).requires_grad_()
    # The required reshape before transpose changes the input row of the probe.
    right = data.reshape(1, 1, 2, 4).transpose(2, 3)
    wrong = data.transpose(2, 3)
    assert torch.autograd.grad(right[0, 0, 0, 1], data)[0].nonzero().tolist() == [[0, 0, 2, 0]]
    assert torch.autograd.grad(wrong[0, 0, 0, 1], data)[0].nonzero().tolist() == [[0, 0, 1, 0]]
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            assert not index_maps._pull_seed(v.producer, 0, True, False)
            with pytest.raises(ValueError, match="feature volume"):
                primitives.of(v.producer).run(v.producer, [data], None, ctx)


def test_selecting_or_repeating_a_row_is_never_an_entry_preserving_view():
    from tensor_engine import Graph, primitives

    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, 3, d)
    data = torch.arange(24.).reshape(1, 2, 3, 4).requires_grad_()
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    for make in (g.reshape, g.slice):
        for key, index, copies in (("physical_index", 0, 1), ("position_index", [0, 0], 2)):
            y = make(x, (d,), f"pick{len(g.ops)}")
            y.producer.attrs[key] = (1, index)
            y.layout = y.placement = ("batch", 3, d) if copies == 1 else x.layout
            op, rule = y.producer, primitives.of(y.producer)
            for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
                with context:
                    out = rule.run(op, [data], None, ctx)
                    grad, = torch.autograd.grad(out.sum(), data)
                    assert (grad[:, 0] == copies).all() and not grad[:, 1].any()
                    assert not rule.keeps_entries(op)


def test_the_extent_of_a_nonleading_batch_is_not_its_coordinate():
    from tensor_engine import Graph, primitives

    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    u = g.reshape(x, (d,), "perm", order=(1, 0, 2))
    u.layout = u.placement = (2, "batch", d)
    v = g.reshape(u, (d,), "rows")
    v.producer.attrs.update(physical_shape=("batch", 2, d), source_batch_axis=1)
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    data = torch.arange(24.).reshape(3, 2, 4).requires_grad_()
    perm = primitives.of(u.producer).run(u.producer, [data], None, ctx)
    rule = primitives.of(v.producer)
    rows = rule.run(v.producer, [perm], None, ctx)
    grad, = torch.autograd.grad(rows[0, 1, 0], data)
    assert grad.nonzero().tolist() == [[1, 0, 0]]
    assert not rule.index_map(v.producer).inputs[0].covers
    assert not index_maps._pull_seed(v.producer, 0, True, False)


def test_equal_base_products_do_not_establish_a_packed_digit_stride():
    from tensor_engine import Graph, primitives
    from tensor_engine.primitives.base import SUBGAUSSIAN, Tail

    g = Graph()
    d = g.dim("d", base_size=2)
    p, q = (g.dim(k, width=1, base_size=4) for k in ("p", "q"))
    x = g.input("x", (p, d, q), encoding="dense")
    x.layout = ("batch", 1, ("mul", p, d, q))
    v = g.reshape(x, (q, d, p), "view")
    v.producer.attrs["physical_identity"] = True
    v.layout = v.placement = ("batch", 1, ("mul", q, d, p))
    rule = primitives.of(v.producer)
    sizes = {p: 4, d: 2, q: 6}
    ctx = type("Sizes", (), {"size": staticmethod(sizes.__getitem__)})()
    data = torch.arange(48.).reshape(1, 1, 48).requires_grad_()
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            out = rule.run(v.producer, [data], None, ctx)
            grad, = torch.autograd.grad(out.view(6, 2, 4)[0, 1, 0], data)
            assert grad.view(4, 2, 6).nonzero().tolist() == [[0, 0, 4]]
            assert rule.local_along(v.producer, d, 0) is not True
            tail = rule.entry_tail(v.producer, [Tail(SUBGAUSSIAN, frozenset({d}))])
            assert tail is None or d not in tail.along


def test_a_physical_identity_cannot_change_spatial_extents():
    from tensor_engine import Graph, primitives

    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 1, 6, d)
    v = g.reshape(x, (d,), "view")
    v.producer.attrs["physical_identity"] = True
    v.layout = v.placement = ("batch", 2, 3, d)
    data = torch.arange(24.).reshape(1, 1, 6, 4).requires_grad_()
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            assert not index_maps._pull_seed(v.producer, 0, True, False)
            with pytest.raises(ValueError, match="feature volume"):
                primitives.of(v.producer).run(v.producer, [data], None, ctx)
            real = data.reshape(1, 2, 3, 4)[:, 1:2]
            grad, = torch.autograd.grad(real.sum(), data)
            assert (grad[:, :, 3:] == 1).all() and not grad[:, :, :3].any()


def test_unrecorded_selection_cannot_promote_a_conditional_grid():
    from tensor_engine import Graph, Objective, primitives

    for identity in (False, True):
        g = Graph()
        d = g.dim("d", base_size=3)
        x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
        x.layout, y.layout = ("batch", 1, d), ("batch", 2, d)
        a = g.linear(x, d, "W")
        z = g.add(y, a, "z")
        v = g.slice(z, z.dims, "unknown")
        if identity:
            v.producer.attrs["physical_identity"] = True
        else:
            v.producer.attrs.update(physical_shape=("batch", 2, d), source_batch_axis=0)
        g.loss(v, Objective(None, "sum", "mean", "mean"))
        decl = primitives.of(v.producer).index_map(v.producer)
        assert decl.rows is None and not decl.inputs[0].covers
        assert solve._sweep_reads(g)[0][a].unknown and not solve._grid_sums(g)[1]


def test_a_physical_radix_changes_feature_stride_despite_unchanged_logical_dims():
    from tensor_engine import Graph, primitives

    g = Graph()
    d, h = g.dim("d", base_size=4), g.dim("h", base_size=2)
    x = g.input("x", d, encoding="dense")
    x.layout = x.placement = ("batch", d, 2)
    v = g.reshape(x, (d,), "view")
    v.producer.attrs.update(physical_shape=("batch", 2, d), source_batch_axis=0)
    v.layout = v.placement = ("batch", 2, d)
    y = g.slice(v, (h,), "half", select={0: (0, .5)})
    g.loss(y)
    model, inputs = liveness.executed(g, {"d": 4, "h": 2}, seq=2, batch=1)
    data = torch.arange(8.).reshape(1, 4, 2).requires_grad_()
    (out,), _ = model(None, inputs={"x": data})
    grad, = torch.autograd.grad(out[0, 1, 0], data)
    assert grad.nonzero().tolist() == [[0, 2, 0]]
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            rule = primitives.of(v.producer)
            assert not rule.index_map(v.producer).inputs[0].passes
            assert rule.local_along(v.producer, d, 0) is not True
            assert not position_reads(g)[0][x].features


def test_a_copied_position_cannot_acquire_a_new_extent_by_respellings():
    from tensor_engine import Graph, primitives

    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 1, 6, d)
    for order in (None, (0, 1, 2, 3)):
        v = g.reshape(x, (d,), f"view{len(g.ops)}", order=order)
        v.layout = v.placement = ("batch", 2, 3, d)
        ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
        for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
            with context:
                rule = primitives.of(v.producer)
                assert rule.index_map(v.producer).rows is None
                assert not index_maps._pull_seed(v.producer, 0, True, False)
                with pytest.raises(ValueError, match="spatial extents"):
                    rule.run(v.producer, [torch.ones(1, 1, 6, 4)], None, ctx)


def test_a_spatial_radix_is_not_a_logical_feature_partition():
    from tensor_engine import Graph, primitives

    g = Graph()
    j, p, q, one = (g.dim(k, width=w, base_size=b) for k, w, b in
                    (("j", 1, 4), ("p", 0, 2), ("q", 1, 2), ("one", 0, 1)))
    x = g.input("x", j, encoding="dense")
    x.layout = x.placement = ("batch", 2, j)
    v = g.reshape(x, (p, q), "view")
    v.producer.attrs.update(physical_shape=("batch", "infer", p, q), source_batch_axis=0)
    y = g.slice(v, (one, q), "half", select={0: (0, .5)})
    ctx = type("Sizes", (), {"size": staticmethod({j: 8, p: 2, q: 2, one: 1}.__getitem__)})()
    data = torch.arange(16.).reshape(1, 2, 8).requires_grad_()
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            rule = primitives.of(v.producer)
            assert not rule.index_map(v.producer).inputs[0].regroups
            view = rule.run(v.producer, [data], None, ctx)
            out = primitives.of(y.producer).run(y.producer, [view], None, ctx)
            grad, = torch.autograd.grad(out[0, 1, 0, 0], data)
            assert grad.nonzero().tolist() == [[0, 0, 4]]


def test_separate_inferred_extents_do_not_cancel_in_a_stride():
    from tensor_engine import Graph, primitives

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d, "infer")
    v = g.reshape(x, (d,), "view")
    v.producer.attrs.update(physical_shape=("batch", 3, d, "infer"), source_batch_axis=0)
    rule = primitives.of(v.producer)
    data = torch.arange(24.).reshape(1, 2, 2, 6).requires_grad_()
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            out = rule.run(v.producer, [data], None, ctx)
            grad, = torch.autograd.grad(out[0, 0, 1, 0], data)
            assert grad.nonzero().tolist() == [[0, 0, 0, 4]]
            assert rule.local_along(v.producer, d, 0) is not True
            decl = rule.index_map(v.producer)
            assert not decl.inputs[0].passes and not decl.uniform and not decl.origins


def test_an_empty_peer_cannot_use_another_grids_witness():
    from tensor_engine import Graph, primitives
    from tensor_engine.defn.run import UnboundLayout

    for reverse in (False, True):
        g = Graph()
        d = g.dim("d", base_size=3)
        x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
        x.layout, y.layout = ("batch", 1, d), ("batch", 2, d)
        op = (g.add(y, x, "sum") if reverse else g.add(x, y, "sum")).producer
        for n in (0, 2):
            xs = [torch.ones(1, 1, 3), torch.ones(1, n, 3)]
            if reverse:
                xs.reverse()
            if n:
                assert primitives.of(op).run(op, xs, None, None).shape == (1, 2, 3)
            else:
                with pytest.raises(UnboundLayout, match="broadcast grid"):
                    primitives.of(op).run(op, xs, None, None)


def test_a_native_broadcast_must_keep_each_copied_feature_extent():
    from tensor_engine import Graph, primitives
    from tensor_engine.defn.run import UnboundLayout

    for growing in (True, False):
        g = Graph()
        d = g.dim("d", width=int(growing), base_size=1)
        x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
        x.layout, y.layout = ("batch", 1, d), ("batch", 2, d)
        op = g.add(x, y, "z").producer
        a = torch.ones(1, 1, 1, requires_grad=True)
        b = torch.ones(1, 2, 4 if growing else 0)
        # Native broadcasting alone would introduce an unmodelled feature sum.
        expected = 8 if growing else 0
        assert torch.autograd.grad((a + b).sum(), a)[0].item() == expected
        with pytest.raises(UnboundLayout, match="broadcast grid"):
            primitives.of(op).run(op, [a, b], None, None)
        assert primitives.of(op).run(op, [a, torch.ones_like(a).expand(1, 2, 1)], None, None).shape == (1, 2, 1)


def test_a_copied_batch_cannot_supply_extra_broadcast_multiplicity():
    from tensor_engine import Graph, primitives
    from tensor_engine.defn.run import UnboundLayout

    g = Graph()
    d = g.dim("d", base_size=3)
    x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
    x.layout, y.layout = ("batch", 1, d), ("batch", 2, d)
    op = g.add(x, y, "z").producer
    a = torch.ones(1, 1, 3, requires_grad=True)
    b = torch.ones(5, 2, 3)
    assert (torch.autograd.grad((a + b).sum(), a)[0] == 10).all()
    with pytest.raises(UnboundLayout, match="broadcast grid"):
        primitives.of(op).run(op, [a, b], None, None)
    matched = primitives.of(op).run(op, [a, b[:1]], None, None)
    assert (torch.autograd.grad(matched.sum(), a)[0] == 2).all()


def test_a_reshape_checks_realized_features_not_just_total_volume():
    from tensor_engine import Graph, primitives

    g = Graph()
    p, d = g.dim("p", base_size=2), g.dim("d", base_size=6)
    x = g.input("x", (p, d), encoding="dense")
    x.layout = ("batch", 1, p, d)
    v = g.reshape(x, (p, d), "view")
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    data = torch.arange(12.).reshape(1, 1, 3, 4).requires_grad_()
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            with pytest.raises(ValueError, match="extents"):
                primitives.of(v.producer).run(v.producer, [data], None, ctx)
            out = primitives.of(v.producer).run(v.producer, [data.view(1, 1, 2, 6)], None, ctx)
            assert torch.autograd.grad(out[0, 0, 1, 0], data)[0].nonzero().tolist() == [[0, 0, 1, 2]]


def test_coordinate_evidence_requires_a_verified_executed_frame():
    from tensor_engine import Graph, primitives
    from tensor_engine.primitives.base import SUBGAUSSIAN, Tail

    g = Graph()
    d, p, j = (g.dim(k, base_size=n) for k, n in (("d", 3), ("p", 2), ("j", 6)))
    x = g.input("x", (p, d), encoding="dense")
    x.layout = x.placement = ("batch", 4, p, d)
    bad = g.reshape(x, (d, p), "bad", order=(1, 0)).producer
    # Corrupt the physical program after lowering: no feature-only fallback.
    bad.attrs["order"] = (1, 0)
    bad.output.layout = bad.output.placement = None
    swap = g.reshape(x, (d, p), "swap", order=(1, 0)).producer
    merge = g.reshape(x, (j,), "merge").producer
    data = torch.arange(24.).reshape(1, 4, 2, 3).requires_grad_()
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    rule = primitives.of(swap)
    assert not rule.index_map(bad).inputs[0].passes
    assert rule.local_along(bad, d, 0) is None
    tail = Tail(SUBGAUSSIAN, frozenset({p, d}))
    for op, at in ((swap, (0, 1, 2, 1)), (merge, (0, 1, 5))):
        out = rule.run(op, [data], None, ctx)
        assert torch.autograd.grad(out[at], data)[0].nonzero().tolist() == [[0, 1, 1, 2]]
        assert rule.index_map(op).rows == 1
        assert rule.entry_tail(op, [tail]).along == frozenset(op.output.dims)
        with mock.patch.object(core, "_LIB", None):
            decl = rule.index_map(op)
            assert not decl.inputs[0].passes and not decl.inputs[0].regroups
            assert not decl.uniform and not decl.origins and decl.rows is None
            assert rule.local_along(op, d, 0) is None
            assert rule.entry_tail(op, [tail]) is None
    assert rule.local_along(swap, d, 0) is True
    assert rule.index_map(merge).inputs[0].regroups == (index_maps.Regroup(j, p, d, 2, False),)


def test_an_unplaced_reshape_still_binds_the_trailing_feature_digits():
    from tensor_engine import Graph, primitives

    g = Graph()
    p, d = g.dim("p", base_size=2), g.dim("d", base_size=6)
    x = g.input("x", (p, d), encoding="dense")
    x.layout = x.placement = None
    op = g.reshape(x, (p, d), "view").producer
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    data = torch.arange(12.).reshape(1, 1, 3, 4).requires_grad_()
    valid = data.reshape(1, 1, 2, 6)
    assert torch.autograd.grad(valid[0, 0, 1, 0], data)[0].nonzero().tolist() == [[0, 0, 1, 2]]
    for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
        with context:
            with pytest.raises(ValueError, match="extents"):
                primitives.of(op).run(op, [data], None, ctx)
            out = primitives.of(op).run(op, [valid], None, ctx)
            assert torch.autograd.grad(out[0, 0, 1, 0], valid)[0].nonzero().tolist() == [[0, 0, 1, 0]]


def test_a_runtime_spatial_reference_binds_the_source_as_well_as_the_target():
    from tensor_engine import Graph, primitives

    class Sizes:
        @staticmethod
        def size(d):
            return d.base_size

        @staticmethod
        def runtime_size(name, k):
            assert (name, k) == ("ref", 1)
            return 4

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    data = torch.arange(24.).reshape(1, 2, 2, 6).requires_grad_()
    wrong = data.reshape(1, 3, 2, 4)
    for k in (0, 1):
        assert torch.autograd.grad(wrong[0, 0, k, 0], data)[0].nonzero().tolist() == [[0, 0, 0, 4 * k]]
    for ref in (("input", "ref", 1), ("mul", 2, ("floordiv", ("input", "ref", 1), 2))):
        x.layout = x.placement = ("batch", 2, d, ref)
        op = g.reshape(x, (d,), f"view{len(g.ops)}").producer
        op.attrs.update(physical_shape=("batch", 3, d, ref), source_batch_axis=0)
        rule = primitives.of(op)
        for context in (contextlib.nullcontext(), mock.patch.object(core, "_LIB", None)):
            with context:
                with pytest.raises(ValueError, match="extents"):
                    rule.run(op, [data], None, Sizes())
                op.attrs["physical_shape"] = x.layout
                valid = torch.arange(16.).reshape(1, 2, 2, 4).requires_grad_()
                out = rule.run(op, [valid], None, Sizes())
                assert torch.autograd.grad(out[0, 0, 1, 0], valid)[0].nonzero().tolist() == [[0, 0, 1, 0]]
                op.attrs["physical_shape"] = ("batch", 3, d, ref)


def test_a_single_position_digit_survives_unit_axes_even_with_a_new_label():
    from tensor_engine import Graph, primitives

    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = None
    x.placement = ("batch", ("position", "x", 1), d)
    count = ("input", "x", 1)
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size),
                             "runtime_size": staticmethod(lambda name, axis: {("x", 1): 4}[name, axis])})()
    data = torch.arange(24.).reshape(2, 4, 3).requires_grad_()
    for i, shape in enumerate((("batch", 1, count, d), ("batch", count, 1, d))):
        y = g.reshape(x, (d,), f"add{i}")
        y.producer.attrs.update(physical_shape=shape, source_batch_axis=0)
        z = g.reshape(y, (d,), f"remove{i}")
        z.producer.attrs.update(physical_shape=("batch", count, d), source_batch_axis=0)
        value = data
        for op in (y.producer, z.producer):
            rule = primitives.of(op)
            value = rule.run(op, [value], None, ctx)
            decl = rule.index_map(op)
            assert decl.rows == 1 and decl.uniform and decl.origins == (0,)
            with mock.patch.object(core, "_LIB", None):
                assert rule.index_map(op).rows is None
        assert torch.autograd.grad(value[1, 2, 0], data)[0].nonzero().tolist() == [[1, 2, 0]]
