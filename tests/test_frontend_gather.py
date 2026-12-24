"""Fixed maps over a position axis (a graph's gather, segment sum and dense adjacency: `PositionReduce`'s table), and
position pads and crops whose amounts are computed from runtime extents. Every trace runs the graph-equals-model
check."""
import math
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, LION, MUON, SGD, Graph, Mono, derive_for, format_table, parameterize, structural
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.frontend import trace
from tensor_engine.graph import count_value
from tensor_engine.lipschitz import Measured, const
from tensor_engine.primitives import of
from tensor_engine.primitives.dependence import Step
from tests.test_frontend_reach import _check_at

EDGES = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 2, 4, 1], [1, 2, 3, 4, 5, 0, 3, 5, 1, 4]])
NODES = 6


def _messages(self, h):
    return h[..., self.edges[0], :]


def _segments(self, h):
    """Zeros with one row per node: a segment sum's output rows are the segments, a fixed count."""
    return h.new_zeros(h.shape[0], NODES, h.shape[-1]) if self.batched else h.new_zeros(NODES, h.shape[-1])


def _scatter_add(self, h):
    """A segment sum at each message's destination, copied along its features (nodes without a batch)."""
    return _segments(self, h).scatter_add(0, self.edges[1][:, None].expand(-1, h.shape[-1]), _messages(self, h))


AGGREGATES = {
    "none": lambda self, h: h,
    "gather": _messages,
    "index_add": lambda self, h: _segments(self, h).index_add_(-2, self.edges[1], _messages(self, h)) / self.degree,
    "scatter_add": lambda self, h: _scatter_add(self, h) / self.degree,
    "dense": lambda self, h: self.adjacency @ h,
}


class MessagePassing(nn.Module):
    """Two maps of node features around a fixed aggregation over a graph's nodes (positions) and a readout of
    ``outputs`` features (with a bias if ``bias``: N(0, ``bias_std``^2) if given, else torch's default)."""

    def __init__(self, width, aggregate="index_add", batched=False, bias=False, outputs=8, bias_std=None):
        super().__init__()
        self.aggregate, self.batched = aggregate, batched
        self.lin = nn.Linear(4, width, bias=False)
        self.lin2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, outputs, bias=bias)
        if bias_std is not None:
            nn.init.normal_(self.head.bias, std=bias_std)
        self.register_buffer("edges", EDGES)
        self.register_buffer("degree", torch.bincount(EDGES[1], minlength=NODES).float().clamp(min=1)[:, None])
        adjacency = torch.zeros(NODES, NODES).index_put_((EDGES[1], EDGES[0]), torch.ones(len(EDGES[0])),
                                                         accumulate=True)
        self.register_buffer("adjacency", adjacency / self.degree)

    def forward(self, x):
        h = AGGREGATES[self.aggregate](self, F.relu(self.lin(x)))
        return self.head(F.relu(self.lin2(h)))


EXAMPLES = {"TF": lambda _m: (torch.randn(NODES, 4),), "BTF": lambda _m: (torch.randn(2, NODES, 4),),
            "BF": lambda _m: (torch.randn(NODES, 4),)}


def _graph_trace(aggregate, layout="TF"):
    return trace(lambda width: MessagePassing(width, aggregate, layout == "BTF"), EXAMPLES[layout], (8, 16),
                 {"x": layout})


@pytest.mark.parametrize("aggregate, layout", [(aggregate, layout) for aggregate in ("gather", "index_add", "dense")
                                                for layout in ("TF", "BTF")] + [("scatter_add", "TF")])
def test_a_fixed_map_over_nodes_keeps_the_map_free_rules(aggregate, layout):
    """A fixed table over a fixed node count is an O(1) map: every coefficient is that of the network without it,
    under either optimizer. A gather is a selection of positions; a segment sum or dense adjacency a table whose rows
    sum their positions."""
    traced = _graph_trace(aggregate, layout)
    tables = [op for op in traced.graph.ops if op.kind == "position_reduce"]
    if aggregate == "gather":
        assert not tables
        (selection,) = [op for op in traced.graph.ops if "position_index" in op.attrs]
        assert selection.attrs["position_index"] == (len(EXAMPLES[layout](None)[0].shape) - 2, EDGES[0].tolist())
    else:
        (table,) = tables
        assert table.attrs["operation"] == "table" and len(table.attrs["table"]) == NODES
    plain = _graph_trace("none", layout)
    for optimizer in (ADAM, MUON):
        assert format_table(parameterize(derive_for(traced.graph, optimizer), optimizer)) == \
            format_table(parameterize(derive_for(plain.graph, optimizer), optimizer))


def test_a_segment_sum_is_the_transposed_gather_table():
    (op,) = [op for op in _graph_trace("index_add").graph.ops if op.kind == "position_reduce"]
    expected = torch.zeros(NODES, len(EDGES[1])).index_put_((EDGES[1], torch.arange(len(EDGES[1]))),
                                                            torch.tensor(1.0))
    assert torch.equal(torch.tensor(op.attrs["table"]), expected.double())


@pytest.mark.parametrize("aggregate", ["gather", "index_add", "dense"])
def test_nodes_declared_as_the_batch_are_refused(aggregate):
    with pytest.raises(FrontendError, match="along the batch axis couples the examples"):
        _graph_trace(aggregate, "BF")


def test_a_gather_at_indices_computed_from_the_input_is_refused():
    class DataGather(MessagePassing):
        def forward(self, x, ids):
            return self.head(F.relu(self.lin(x))[ids])

    with pytest.raises(FrontendError, match="getitem at an integer input's values is a data-dependent gather"):
        trace(DataGather, lambda _m: (torch.randn(NODES, 4), torch.tensor([0, 2, 2, 5])), (8, 16),
              {"x": "TF", "ids": "T"})


@pytest.mark.parametrize("body, message", [
    (lambda self, h: torch.ones_like(h).index_add_(0, self.edges[1], h[self.edges[0]]),
     "index_add_ accumulates into a tensor that is not a fresh table of zeros"),
    (lambda self, h: _segments(self, h).scatter_add(0, self.varying, h[self.edges[0]]),
     "the index table differs along an axis besides 0"),
    (lambda self, h: h.new_zeros(NODES, 2 * h.shape[-1]).scatter_add(
        0, self.edges[1][:, None].expand(-1, h.shape[-1]), h[self.edges[0]])[:, :h.shape[-1]],
     "scatter_add into zeros whose shape off axis 0 is not its source's"),
    (lambda self, h: (self.adjacency - 0.1) @ h, "a position table needs nonnegative entries"),
])
def test_maps_outside_the_fixed_table_rule_are_refused(body, message):
    """A segment sum accumulates into fresh zeros of the source's extent off the summed axis, at one index per source
    position; a signed table may cancel a coherent change."""
    class Refused(MessagePassing):
        def __init__(self, width):
            super().__init__(width)
            self.register_buffer("varying", (EDGES[1][:, None] + torch.arange(width)) % NODES)

        def forward(self, x):
            return self.head(body(self, F.relu(self.lin(x))))

    with pytest.raises(FrontendError, match=message):
        trace(Refused, EXAMPLES["TF"], (8, 16), {"x": "TF"})


LIKE_NODES = {
    "index_add": lambda h, edges: torch.zeros_like(h).index_add_(0, edges[1], h[edges[0]]),
    "scatter_add": lambda h, edges: torch.zeros_like(h).scatter_add(
        0, edges[1][:, None].expand(-1, h.shape[-1]), h[edges[0]]),
}


class LikeNodes(MessagePassing):
    """A GCN as usually written: the segment sum's zeros take the node count from the runtime input."""

    def __init__(self, width, aggregate):
        super().__init__(width)
        self.like = LIKE_NODES[aggregate]

    def forward(self, x):
        h = F.relu(self.lin(x))
        return self.head(F.relu(self.lin2(self.like(h, self.edges))))


@pytest.mark.parametrize("aggregate", LIKE_NODES)
def test_zeros_sized_by_the_runtime_node_count_are_checked_at_execution(aggregate):
    """The table has the traced node count of rows and the model the runtime one: the trace is the fixed-count
    model's (same rules), and execution checks the two counts agree, failing loudly at another node count."""
    traced = trace(lambda width: LikeNodes(width, aggregate), EXAMPLES["TF"], (8, 16), {"x": "TF"})
    (table,) = [op for op in traced.graph.ops if op.kind == "position_reduce"]
    assert table.attrs["rows_extent"] is not None and len(table.attrs["table"]) == NODES
    fixed = _graph_trace("index_add")
    for optimizer in (ADAM, MUON):
        assert format_table(parameterize(derive_for(traced.graph, optimizer), optimizer)) == \
            format_table(parameterize(derive_for(fixed.graph, optimizer), optimizer))
    _check_at(LikeNodes(8, aggregate), (torch.randn(NODES, 4),), traced)
    with pytest.raises(FrontendError, match=f"follow a runtime extent of {NODES + 2}, but the fixed table has {NODES} "
                                            "rows"):
        _check_at(LikeNodes(8, aggregate), (torch.randn(NODES + 2, 4),), traced)


def _late_mask(x):
    mask = torch.zeros(x.shape[1])
    mask[6:] = 1.0      # past the traced 4 positions: a no-op as traced
    return mask


def _filled_mask(x):
    mask = torch.zeros(x.shape[1])
    mask.masked_fill_(torch.arange(x.shape[1]) >= 6, 1.0)
    return mask


def _added_mask(x):
    mask = torch.zeros(x.shape[1])
    mask.add_((torch.arange(x.shape[1]) >= 6).float())
    return mask


class Overwritten(nn.Module):
    def __init__(self, width, body):
        super().__init__()
        self.body = body
        self.inp = nn.Linear(3, width, bias=False)
        self.out = nn.Linear(width, 5, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.register_buffer("index", torch.tensor([0, 2, 1]))

    def forward(self, x):
        return self.out(self.body(self, x, self.inp(x)))


def _view_added(x):
    mask = torch.zeros(x.shape[1])
    tail = mask[6:]
    tail += 1.0         # augmented assignment on a view writes its base
    return mask


def _data_mask(x):
    mask = torch.zeros(x.shape[1])
    mask.data[6:] = 1.0
    return mask


def _detached_doubled(self, x, h):
    d = h.detach()
    d *= 2.0            # writes h too
    return d + h


def _renamed_incremented(self, x, h):
    d = h * 1.0
    e = d
    d += 1.0            # writes e too: one tensor under two names
    return d + e


def _data_zeroed(self, x, h):
    y = h * 1.0
    h.data.mul_(0.0)
    return y + h


def _overwritten_index(self, x, h):
    index = self.index.clone()
    index[0] = x.shape[1] - 1
    return h[:, index]


@pytest.mark.parametrize("body, writer", [
    (lambda self, x, h: h + _late_mask(x)[None, :, None] * h, "setitem"),
    (lambda self, x, h: h + _filled_mask(x)[None, :, None] * h, "masked_fill_"),
    (lambda self, x, h: h + _added_mask(x)[None, :, None] * h, "add_"),
    (_overwritten_index, "__setitem__"),
    (lambda self, x, h: self.act(h) + h, "act"),      # nn.ReLU(inplace=True) also rewrites the residual
    (lambda self, x, h: h + _view_added(x)[None, :, None] * h, "iadd"),
    (lambda self, x, h: h + _data_mask(x)[None, :, None] * h, "setitem"),
    (_detached_doubled, "imul"),
    (_renamed_incremented, "iadd"),
    (_data_zeroed, "mul_"),
])
def test_a_value_written_in_place_while_read_elsewhere_is_refused(body, writer):
    """FX records an in-place write as a node of its own, so other readers' edges carry the old value: a mask set past
    the traced extent would be lowered as zero, an index table overwritten from the extent frozen as traced. That
    includes augmented assignment (recorded as the in-place operator it runs, `fx_rewrites.AugmentedProxy`) and writes
    through ``.data`` or ``.detach()``."""
    with pytest.raises(FrontendError, match=rf"\({writer}\) writes in place while another node reads it"):
        trace(lambda width: Overwritten(width, body), TOKENS, (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("alias", [lambda m: m.ravel(), lambda m: m.moveaxis(0, 0),
                                   lambda m: torch.broadcast_to(m, m.shape), torch.atleast_1d])
def test_a_write_through_any_alias_is_refused(alias):
    """The recording run's writes (`frontend._Recorder`) are storages, so a write through an alias any op makes (here
    ones returning a view or their input itself) is seen by every node holding that storage."""
    def body(self, x, h):
        mask = torch.zeros(x.shape[1])
        alias(mask)[6:] = 1.0
        return h + mask[None, :, None] * h
    with pytest.raises(FrontendError, match=r"reads mask, which setitem \(setitem\) writes in place while another"):
        trace(lambda width: Overwritten(width, body), TOKENS, (8, 16), {"x": "BTF"})


class _ScaledInput(Overwritten):
    def forward(self, x):
        x *= 2.0
        return self.out(self.inp(x))


def test_an_in_place_write_to_an_input_no_other_node_reads_is_refused():
    """The caller holds the input, so ``x *= 2.0`` writes a value outside the graph even with no other node reading."""
    with pytest.raises(FrontendError, match=r"imul \(imul\) writes the input x in place, which the caller reads"):
        trace(lambda width: _ScaledInput(width, None), TOKENS, (8, 16), {"x": "BTF"})


def test_an_augmented_assignment_no_other_node_reads_traces():
    """``out += h`` on a fresh value (a ResNet block's residual) is the out-of-place add, and an augmented assignment
    on a number writes nothing."""
    def written(self, x, h):
        out = h * 2.0
        out += h
        n = x.shape[1]
        n += 0
        return self.act(out)[:, :n]

    plain = trace(lambda width: Overwritten(width, lambda self, x, h: F.relu(h * 2.0 + h)[:, :x.shape[1] + 0]), TOKENS,
                  (8, 16), {"x": "BTF"})
    traced = trace(lambda width: Overwritten(width, written), TOKENS, (8, 16), {"x": "BTF"})
    assert [(op.kind, op.attrs) for op in traced.graph.ops] == [(op.kind, op.attrs) for op in plain.graph.ops]
    _check_at(Overwritten(8, written), (torch.randn(2, 6, 3),), traced)


def test_an_in_place_write_no_other_node_reads_traces():
    """A write to a fresh value no other node reads (the write's own result carries it on) is the out-of-place op."""
    def written(self, x, h):
        return self.act(h * 2.0)

    plain = trace(lambda width: Overwritten(width, lambda self, x, h: F.relu(h * 2.0)), TOKENS, (8, 16), {"x": "BTF"})
    traced = trace(lambda width: Overwritten(width, written), TOKENS, (8, 16), {"x": "BTF"})
    assert [(op.kind, op.attrs) for op in traced.graph.ops] == [(op.kind, op.attrs) for op in plain.graph.ops]
    _check_at(Overwritten(8, written), (torch.randn(2, 6, 3),), traced)


DENOMINATORS = {
    "index_add": lambda ex, h, idx: torch.zeros(h.shape[0]).index_add_(0, idx, ex)[idx],
    "scatter_add": lambda ex, h, idx: torch.zeros(h.shape[0]).scatter_add(0, idx, ex)[idx],
}


class Attending(MessagePassing):
    """A graph attention layer (GAT): a score per edge from its source's and destination's features, normalised over
    each node's incoming edges (an exp over its segment sum gathered back), weighting the summed messages."""

    def __init__(self, width, denominator="index_add", gathered=1):
        super().__init__(width)
        self.att = nn.Parameter(torch.randn(2, width) / width ** 0.5)
        self.denominator, self.gathered = DENOMINATORS[denominator], gathered

    def forward(self, x):
        h = self.lin(x)
        src, dst = self.edges
        ex = torch.exp(F.gelu((h[src] * self.att[0]).sum(-1) + (h[dst] * self.att[1]).sum(-1)))
        alpha = ex / self.denominator(ex, h, self.edges[self.gathered])
        return self.head(F.relu(self.lin2(torch.zeros_like(h).index_add_(0, dst, alpha.unsqueeze(-1) * h[src]))))


@pytest.mark.parametrize("denominator", DENOMINATORS)
def test_an_exp_over_its_gathered_segment_sum_is_a_softmax_over_each_group(denominator):
    """exp(s) / segment_sum(exp(s))[idx] at one fixed index table normalises each score over its group (a node's
    incoming edges): a softmax over a fixed number of entries, whose weights are Theta(1) and whose Jacobian
    diag(p) - p p^T is bounded both ways (claims.BLOCK_SOFTMAX_WEIGHTS / _DERIVATIVE at a fixed N), so the weights'
    scale is 0 and their change and the scores' gradient pass. The exp needs no tail premise: it is not an op."""
    traced = trace(lambda width: Attending(width, denominator), EXAMPLES["TF"], (8, 16), {"x": "TF"})
    (op,) = [op for op in traced.graph.ops if op.kind == "feature_softmax"]
    assert op.attrs["groups"] == tuple(EDGES[1].tolist()) and not op.attrs["over"]
    assert "exp" not in [op.attrs.get("fn") for op in traced.graph.ops]
    for optimizer in (ADAM, MUON):
        d = derive_for(traced.graph, optimizer)
        logits, weights = op.inputs[0].name, op.output.name
        assert d.issues == [] and d.forward[weights] == Mono()
        assert (d.delta[weights], d.grad[logits]) == (d.delta[logits], d.grad[weights])
        assert not any(s.name.startswith(("sub-Gaussian input", "spread feature softmax")) for s in d.stated)


def test_a_grouped_softmax_executes_a_softmax_over_each_group():
    groups = (0, 2, 0, 1, 2, 2)
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    x.layout = ("batch", Mono(), x.dims[0])
    op = graph.group_softmax(x, 1, groups, "p").producer
    values = torch.randn(2, len(groups), 3, dtype=torch.float64)
    expected = torch.empty_like(values)
    for group in set(groups):
        members = [e for e, g in enumerate(groups) if g == group]
        expected[:, members] = values[:, members].softmax(1)
    assert torch.allclose(of(op).run(op, [values], None, None), expected, rtol=0, atol=1e-12)


class Misnormalised(Attending):
    def forward(self, x):
        h = self.lin(x)
        src, dst = self.edges
        ex = torch.exp(torch.tanh((h[src] * self.att[0]).sum(-1)))
        return self.head(F.relu(self.lin2(torch.zeros_like(h).index_add_(
            0, dst, (ex / self.denominator(ex, h, dst)).unsqueeze(-1) * h[src]))))


@pytest.mark.parametrize("denominator, message", [
    (lambda ex, h, idx: torch.zeros(h.shape[0]).index_add_(0, idx, ex)[EDGES[0]],
     "divided by the sum of another group"),
    (lambda ex, h, idx: torch.zeros(h.shape[0]).index_add_(0, idx, ex, alpha=2.0)[idx], r"a sum \(alpha 1\)"),
    (lambda ex, h, idx: torch.zeros(NODES).index_add_(0, idx, ex)[idx], "the tracer stored as a constant"),
])
def test_exps_divided_by_other_than_their_group_sum_are_refused(denominator, message):
    """Divided by another group's sum (an entry need not be in it: no bound), by a scaled sum, or summed into zeros
    the tracer stores as one constant every call writes, it is no softmax."""
    class Refused(Misnormalised):
        def __init__(self, width):
            super().__init__(width)
            self.denominator = denominator

    with pytest.raises(FrontendError, match=message):
        trace(Refused, EXAMPLES["TF"], (8, 16), {"x": "TF"})


def _table_op(table, axis=1):
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    x.layout = ("batch", Mono(), x.dims[0])
    return graph.position_reduce(x, "mapped", (axis,), operation="table", table=table).producer


def test_a_table_maps_its_axis_and_reads_its_support():
    table = [[0.0, 2.0, 0.0], [0.5, 0.0, 1.0]]
    op = _table_op(table)
    primitive = of(op)
    x = torch.randn(2, 3, 4)
    ctx = SimpleNamespace(dtype=torch.float32, factor=lambda op: op.factor.value({}))       # the op's fused factor at the base shape
    torch.testing.assert_close(primitive.run(op, [x], None, ctx), torch.einsum("ij,bjf->bif", torch.tensor(table), x))
    # an input that is an exact zero at position 1 leaves output row 0 an exact zero; output row 1 reads positions 0, 2
    constants = torch.full((2, 3, 4), float("nan"), dtype=torch.float64)
    constants[:, 1] = 0.0
    step = Step(op, ctx, [(2, 3, 4)], (2, 2, 4), None, [constants], lambda xs, w: primitive.run(op, xs, w, ctx),
                (None,))
    out = primitive.constants(op, step).value
    assert (out[:, 0] == 0).all() and out[:, 1].isnan().all()
    demanded = torch.zeros(2, 2, 4, dtype=torch.bool)
    demanded[:, 1] = True
    (reads,), _ = structural.gradients(step.run, [((2, 3, 4), None)], None, demanded)
    assert reads.nonzero[:, [0, 2]].all() and reads.zero[:, 1].all()


def test_a_table_bounds_entries_by_its_largest_row_mass():
    op = _table_op([[0.0, 2.0, 0.0], [0.5, 0.0, 1.0]])
    bound = of(op).lipschitz(op, [Measured("max", const(3.0), const(4.0))], None, None)
    assert bound.reads == ("max",) and bound.inputs[0].value == 2.0 and bound.size.value == pytest.approx(6.0)


@pytest.mark.parametrize("table, message", [([[0.0, 0.0]], "not all zero"), ([[1.0, math.inf]], "finite"),
                                            ([[1.0], [1.0, 1.0]], "rectangular")])
def test_the_table_builder_rejects_malformed_tables(table, message):
    with pytest.raises(ValueError, match=message):
        _table_op(table)


def test_the_table_builder_refuses_a_signed_table():
    with pytest.raises(DerivationError, match="nonnegative entries"):
        _table_op([[1.0, -1.0]])


class Conv(nn.Module):
    """A depthwise causal convolution over (B, C, T) inputs: padded on both sides, cropped to the input's extent."""

    def __init__(self, width, crop=lambda x: x.shape[2]):
        super().__init__()
        self.inp = nn.Conv1d(3, width, 1, bias=False)
        self.conv = nn.Conv1d(width, width, 3, groups=width, padding=2, bias=False)
        self.out = nn.Linear(width, 5, bias=False)
        self.crop = crop

    def forward(self, x):
        return self.out(self.conv(self.inp(x))[:, :, :self.crop(x)].transpose(1, 2))


TOKENS = lambda _m: (torch.randn(2, 4, 3),)  # noqa: E731
CHANNELS = lambda _m: (torch.randn(2, 3, 4),)  # noqa: E731


def _conv(crop=lambda x: x.shape[2]):
    return trace(lambda width: Conv(width, crop), CHANNELS, (8, 16), {"x": "BCT"})


def test_a_crop_by_the_runtime_extent_executes_at_other_extents():
    """Mamba's causal convolution: the crop's bound is replayed at the runtime extent, never frozen at the traced 4."""
    traced = _conv()
    (crop,) = [op for op in traced.graph.ops if op.attrs.get("crop")]
    assert crop.kind == "spatial_transform"
    for positions in (6, 3):
        _check_at(Conv(8), (torch.randn(2, 3, positions),), traced)


def test_a_slice_by_a_runtime_extent_executes_at_other_extents():
    class Halved(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width, bias=False)

        def forward(self, x):
            return self.proj(x)[:, :x.shape[1] // 2]

    traced = trace(Halved, TOKENS, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    for positions in (6, 7):
        _check_at(Halved(8), (torch.randn(2, positions, 3),), traced)


@pytest.mark.parametrize("crop, positions", [(lambda x: 3 * x.shape[2] - 6, 6), (lambda x: 2 * x.shape[2] - 7, 3)])
def test_a_crop_whose_bound_leaves_the_axis_at_runtime_fails_loudly(crop, positions):
    """Python clamps a slice past the axis and wraps a negative stop; the crop would pad or fail instead, so it
    refuses (traced at 4 positions, both bounds lie in the axis)."""
    traced = _conv(crop)
    with pytest.raises(FrontendError, match="the slice's bounds leave the axis or cross"):
        _check_at(Conv(8, crop), (torch.randn(2, 3, positions),), traced)


@pytest.mark.parametrize("crop, message", [
    (lambda x: x.shape[2] // x.shape[2] + 3, "is not an integer expression of runtime position extents"),
    (lambda x: x.shape[2] - 6, "whose bounds leave the axis"),
])
def test_crops_outside_the_count_expressions_are_refused(crop, message):
    with pytest.raises(FrontendError, match=message):
        _conv(crop)


class Padded(nn.Module):
    """Tokens padded to a multiple of 3 positions (timm Swin's window padding), or token-shifted (RWKV)."""

    def __init__(self, width, shift=False):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.out = nn.Linear(width, 5, bias=False)
        self.shift = shift

    def forward(self, x):
        h = self.inp(x)
        if self.shift:
            return self.out(h + F.pad(h, (0, 0, 1, 0))[:, :4])
        return self.out(F.pad(h, (0, 0, 0, (3 - x.shape[1] % 3) % 3)))


def test_a_pad_by_runtime_extents_executes_at_other_extents():
    traced = trace(Padded, TOKENS, (8, 16), {"x": "BTF"})
    for positions in (6, 5, 3):
        _check_at(Padded(8), (torch.randn(2, positions, 3),), traced)


def test_a_crop_removing_every_entry_in_a_later_build_is_refused():
    """Each build's own amounts are checked: positions growing with the width (4, 8, ...) are cropped whole from the
    second build on, though not in the first."""
    class Cropped(Padded):
        def forward(self, x):
            t = x.shape[1]
            return self.out(F.pad(self.inp(x), (0, 0, t % 8 - t, t - t % 8)))

    with pytest.raises(FrontendError, match="cropping removes every source entry on spatial axis 1 in a build"):
        trace(Cropped, lambda model: (torch.randn(2, model.out.in_features // 2, 3),), (8, 16), {"x": "BTF"})


class GatheredPad(Padded):
    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("index", torch.tensor([0, 2, 1]))

    def forward(self, x):
        return self.out(F.pad(self.inp(x)[:, self.index], (0, 0, 0, x.shape[1] - 4)))


def test_a_runtime_pad_of_a_gathered_axis_grows_with_the_input():
    """A gathered axis has a FIXED extent (3), so a pad by T - 4 executes 3 + T - 4 positions at every input."""
    traced = trace(GatheredPad, TOKENS, (8, 16), {"x": "BTF"})
    (pad,) = [op for op in traced.graph.ops if op.kind == "spatial_transform"]
    assert [count_value(pad.attrs["physical_shape"][1], lambda leaf: length) for length in (4, 10)] == [3, 9]


def test_a_runtime_pad_of_an_axis_of_unknown_lineage_is_refused():
    """A runtime grid merged into a literal extent has UNKNOWN lineage: a runtime pad would freeze it at the traced."""
    class GridPad(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1, bias=False)

        def forward(self, x):
            h = self.conv(x)
            return F.pad(h.reshape(h.shape[0], h.shape[1], 16), (0, x.shape[2] - 4))

    with pytest.raises(FrontendError, match="the axis has no runtime extent, so its padded extent would be frozen"):
        trace(GridPad, lambda _: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})


def test_zero_amounts_on_the_feature_axis_pad_only_the_positions():
    traced = trace(lambda width: Padded(width, shift=True), TOKENS, (8, 16), {"x": "BTF"})
    (pad,) = [op for op in traced.graph.ops if op.kind == "spatial_transform"]
    assert pad.attrs["transform"] == ("pad", (0, 0, 1, 0), None)


def test_a_zero_pad_of_the_features_alone_is_the_identity():
    class Plain(Padded):
        def forward(self, x):
            return self.out(self.inp(x))

    class FeatureZeroPad(Padded):
        def forward(self, x):
            return self.out(F.pad(self.inp(x), (0, 0)))

    plain = [op.kind for op in trace(Plain, TOKENS, (8, 16), {"x": "BTF"}).graph.ops]
    assert [op.kind for op in trace(FeatureZeroPad, TOKENS, (8, 16), {"x": "BTF"}).graph.ops] == plain


class FeaturePad(Padded):
    """``F.pad`` of the trailing features by ``amounts(width)`` = (before, after), or by their own count (``shape``)."""

    def __init__(self, width, amounts=lambda w: (0, w), value=None, shape=False):
        super().__init__(width)
        self.amounts, self.value, self.shape = amounts(width), value, shape
        self.out = nn.Linear(width + sum(self.amounts), 5, bias=False)

    def forward(self, x):
        h = self.inp(x)
        return self.out(F.pad(h, (0, h.shape[-1]) if self.shape else self.amounts, value=self.value))


def _concat_with_zeros(before: Fraction, after: Fraction) -> Graph:
    """The definition: the features joined with zero blocks of ``before`` and ``after`` times their count."""
    g = Graph()
    width = g.dim("width", width=1, base_size=8)
    h = g.linear(g.input("x", g.dim("in", base_size=3), encoding="dense"), width, "inp.weight")
    parts = []
    for side, c in (("before", before), ("after", after)):
        zeros = [g.zero(h, f"{side}{k}") for k in range(c.numerator // c.denominator)]
        if c % 1:
            rest = g.dim(f"{side}_rest", width=1, base_size=int(8 * (c % 1)))
            zeros.append(g.slice(g.zero(h, f"{side}_full"), (rest,), f"{side}_rest", {0: (Fraction(0), c % 1)}))
        parts.append(zeros)
    joined = g.concat(parts[0] + [h] + parts[1], (g.dim("joined", width=1, base_size=int(8 * (1 + before + after))),),
                      "joined")
    g.loss(g.linear(joined, g.dim("out", base_size=5), "out.weight"))
    return g


def _table(graph, optimizer):
    """Each parameter's derived exponents."""
    return {name: (rule.multiplier, rule.init_std, rule.lr, rule.eps, rule.weight_decay, rule.one_minus_beta1,
                   rule.one_minus_beta2)
            for name, rule in parameterize(derive_for(graph, optimizer), optimizer).items()}


@pytest.mark.parametrize("model, before, after", [
    (lambda width: FeaturePad(width, shape=True), Fraction(0), Fraction(1)),
    (FeaturePad, Fraction(0), Fraction(1)),
    (lambda width: FeaturePad(width, lambda w: (w // 2, 2 * w)), Fraction(1, 2), Fraction(2)),
], ids=["shape", "literal", "both_sides"])
@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_a_pad_proportional_to_the_width_derives_as_a_concat_with_zero_features(model, before, after, optimizer):
    """The trace's graph check executes the concatenation against the module; its exponents are the definition's."""
    traced = trace(model, TOKENS, (8, 16), {"x": "BTF"})
    expected = _concat_with_zeros(before, after)
    (joined,), (concat,) = ([op for op in g.ops if op.kind == "concat"] for g in (traced.graph, expected))
    assert joined.output.dims[0].base_size == concat.output.dims[0].base_size
    assert [x.producer.kind for x in joined.inputs] == [x.producer.kind for x in concat.inputs]
    assert _table(traced.graph, optimizer) == _table(expected, optimizer)


def test_a_fixed_pad_of_a_growing_feature_axis_is_refused():
    with pytest.raises(FrontendError, match=r"a pad that is not a fixed fraction of the axis makes an extent "
                                            r"\(width \+ pad\) that is no power law"):
        trace(lambda width: FeaturePad(width, lambda w: (0, 2)), TOKENS, (8, 16), {"x": "BTF"})


def test_a_pad_of_the_features_by_a_nonzero_value_is_refused():
    with pytest.raises(FrontendError, match="appends constant features, which no rule models"):
        trace(lambda width: FeaturePad(width, value=1.0), TOKENS, (8, 16), {"x": "BTF"})


ISOLATED = torch.tensor([[0, 1, 2, 3, 4, 0, 2, 4, 1], [1, 2, 3, 4, 0, 3, 0, 1, 4]])      # node 5: no edge in or out
REPEATED = torch.cat([EDGES, EDGES[:, :3]], 1)                                            # three edges listed twice


class OnEdges(MessagePassing):
    """`MessagePassing` over the edge list ``edges``."""

    def __init__(self, width, aggregate, edges):
        super().__init__(width, aggregate)
        degree = torch.bincount(edges[1], minlength=NODES).float().clamp(min=1)[:, None]
        adjacency = torch.zeros(NODES, NODES).index_put_((edges[1], edges[0]), torch.ones(len(edges[0])),
                                                         accumulate=True)
        self.edges, self.degree, self.adjacency = edges, degree, adjacency / degree


def _rules(traced, optimizer):
    return format_table(parameterize(derive_for(traced.graph, optimizer), optimizer))


@pytest.mark.parametrize("edges", [ISOLATED, REPEATED], ids=["isolated_node", "repeated_edge"])
@pytest.mark.parametrize("aggregate", ["gather", "index_add", "scatter_add", "dense"])
def test_a_degenerate_fixed_map_keeps_the_map_free_rules(aggregate, edges):
    """A node no edge reaches (an all-zero table row) or an edge listed twice (two equal columns) is still a fixed map
    over a fixed node count."""
    traced = trace(lambda width: OnEdges(width, aggregate, edges), EXAMPLES["TF"], (8, 16), {"x": "TF"})
    tables = [op.attrs["table"] for op in traced.graph.ops if op.kind == "position_reduce"]
    if aggregate in ("index_add", "scatter_add"):
        (table,) = tables
        assert len(table[0]) == edges.shape[1] and (not any(table[5]) if edges is ISOLATED else
                                                    [row[0] for row in table] == [row[-3] for row in table])
    assert _rules(traced, ADAM) == _rules(_graph_trace("none"), ADAM)


def test_a_group_with_no_entry_is_a_softmax_over_the_others():
    """Scores grouped by a destination node 5 no edge reaches: the softmax runs over the groups that have entries."""
    class Isolated(Attending):
        def __init__(self, width):
            super().__init__(width)
            self.edges = ISOLATED

    traced = trace(Isolated, EXAMPLES["TF"], (8, 16), {"x": "TF"})
    (op,) = [op for op in traced.graph.ops if op.kind == "feature_softmax"]
    assert op.attrs["groups"] == tuple(ISOLATED[1].tolist()) and 5 not in op.attrs["groups"]
    assert derive_for(traced.graph, ADAM).issues == []


@pytest.mark.parametrize("optimizer", [SGD, LION, MUON], ids=["sgd", "sign", "muon"])
@pytest.mark.parametrize("aggregate", ["gather", "index_add", "scatter_add", "dense"])
def test_a_fixed_map_keeps_the_map_free_rules_under_other_optimizers(aggregate, optimizer):
    """`test_a_fixed_map_over_nodes_keeps_the_map_free_rules`'s derivation under SGD, sign descent (Lion) and Muon."""
    assert _rules(_graph_trace(aggregate), optimizer) == _rules(_graph_trace("none"), optimizer)


class _Block(nn.Module):
    def __init__(self, width, body):
        super().__init__()
        self.body = body
        self.fc = nn.Linear(width, width, bias=False)
        self.register_buffer("edges", EDGES)

    def forward(self, h):
        return h + self.fc(self.body(self, F.relu(h)))


class Stacked(nn.Module):
    """A residual stack of ``depth`` blocks ``h + fc(body(relu(h)))`` over (batch, nodes, features); with ``shared``
    every block's ``fc`` is one module."""

    def __init__(self, width, depth, body, shared=False):
        super().__init__()
        self.lin = nn.Linear(4, width, bias=False)
        self.h = nn.ModuleList(_Block(width, body) for _ in range(depth))
        if shared:
            for block in self.h:
                block.fc = self.h[0].fc
        self.head = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        h = self.lin(x)
        for block in self.h:
            h = block(h)
        return self.head(h)


class Tied(_Block):
    """One block whose ``fc`` maps the nodes' features both before and after ``body``."""

    def __init__(self, width, body):
        super().__init__(width, body)
        self.lin = nn.Linear(4, width, bias=False)
        self.head = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.head(self.fc(self.body(self, F.relu(self.fc(self.lin(x))))))


BODIES = {
    "segment_sum": lambda self, h: torch.zeros_like(h).index_add_(-2, self.edges[1], h[..., self.edges[0], :]),
    "cumsum": lambda self, h: h.cumsum(-2),
    "roll": lambda self, h: torch.roll(h, 1, -2),
}


def _stacked(body, shared=False):
    return trace(lambda width, depth: Stacked(width, depth, body, shared), EXAMPLES["BTF"], None, {"x": "BTF"},
                 axes={"width": (8, 16), "depth": (1, 2)})


@pytest.mark.parametrize("body", BODIES)
def test_a_fixed_map_scan_or_roll_in_a_depth_stack_keeps_the_map_free_rules(body):
    """Each block of a depth stack maps its nodes by a fixed table, a prefix sum or a cyclic shift: the rules are the
    map-free stack's."""
    traced = _stacked(BODIES[body])
    assert traced.stacks == {"h": "depth"}
    assert _rules(traced, ADAM) == _rules(_stacked(lambda self, h: h), ADAM)


@pytest.mark.parametrize("body", BODIES)
def test_a_tied_parameter_around_a_fixed_map_scan_or_roll_keeps_the_map_free_rules(body):
    def rules(body):
        return _rules(trace(lambda width: Tied(width, body), EXAMPLES["BTF"], (8, 16), {"x": "BTF"}), ADAM)

    assert rules(BODIES[body]) == rules(lambda self, h: h)


def test_a_parameter_shared_across_a_depth_stack_is_refused():
    with pytest.raises(FrontendError, match="parameter 'h.1.fc.weight' is shared between repeated blocks"):
        _stacked(BODIES["segment_sum"], shared=True)


def test_a_roll_of_a_value_with_no_batch_axis_is_refused():
    with pytest.raises(FrontendError, match="a roll of a value with no batch axis"):
        trace(lambda width: Stacked(width, 1, BODIES["roll"]), EXAMPLES["TF"], (8, 16), {"x": "TF"})
