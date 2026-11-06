"""Fixed maps over a position axis (a graph's gather, segment sum and dense adjacency: `PositionReduce`'s table), and
position pads and crops whose amounts are computed from runtime extents. Every trace runs the graph-equals-model
check."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MUON, Graph, Mono, derive_for, format_table, parameterize
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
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
    """Two maps of node features around a fixed aggregation over a graph's nodes (positions) and a readout."""

    def __init__(self, width, aggregate="index_add", batched=False):
        super().__init__()
        self.aggregate, self.batched = aggregate, batched
        self.lin = nn.Linear(4, width, bias=False)
        self.lin2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 8, bias=False)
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
    return trace(lambda width: MessagePassing(width, aggregate, layout == "BTF"), EXAMPLES[layout], (8, 16), {"x": layout})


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

    with pytest.raises(FrontendError, match="computed from the input's values"):
        trace(DataGather, lambda _m: (torch.randn(NODES, 4), torch.tensor([0, 2, 2, 5])), (8, 16),
              {"x": "TF", "ids": "T"})


@pytest.mark.parametrize("body, message", [
    (lambda self, h: torch.ones_like(h).index_add_(0, self.edges[1], h[self.edges[0]]),
     "index_add_ accumulates into a tensor that is not a fresh table of zeros"),
    (lambda self, h: _segments(self, h).scatter_add(0, self.varying, h[self.edges[0]]),
     "the index table differs along an axis besides 0"),
    (lambda self, h: torch.zeros_like(h).index_add_(0, self.edges[1], h[self.edges[0]]),
     "accumulates into zeros whose extent along axis 0 reads a runtime position extent"),
    (lambda self, h: h.new_zeros(NODES, 2 * h.shape[-1]).scatter_add(
        0, self.edges[1][:, None].expand(-1, h.shape[-1]), h[self.edges[0]])[:, :h.shape[-1]],
     "scatter_add into zeros whose shape off axis 0 is not its source's"),
    (lambda self, h: (self.adjacency - 0.1) @ h, "a position table needs finite nonnegative entries"),
])
def test_maps_outside_the_fixed_table_rule_are_refused(body, message):
    """A segment sum accumulates into fresh zeros of a fixed row count (zeros as long as a runtime extent would make
    the model's rows follow it), of the source's extent off the summed axis, at one index per source position; a
    signed table may cancel a coherent change."""
    class Refused(MessagePassing):
        def __init__(self, width):
            super().__init__(width)
            self.register_buffer("varying", (EDGES[1][:, None] + torch.arange(width)) % NODES)

        def forward(self, x):
            return self.head(body(self, F.relu(self.lin(x))))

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
    torch.testing.assert_close(primitive.run(op, [x], None, None), torch.einsum("ij,bjf->bif", torch.tensor(table), x))
    # an input that is an exact zero at position 1 leaves output row 0 an exact zero; output row 1 reads positions 0, 2
    constants = torch.full((2, 3, 4), float("nan"), dtype=torch.float64)
    constants[:, 1] = 0.0
    step = Step(op, None, [(2, 3, 4)], (2, 2, 4), None, [constants], None, (None,))
    out = primitive.constants(op, step)
    assert (out[:, 0] == 0).all() and out[:, 1].isnan().all()
    demanded = torch.zeros(2, 2, 4, dtype=torch.bool)
    demanded[:, 1] = True
    (reads,), _ = primitive.demand(op, step, demanded)
    assert reads[:, [0, 2]].all() and not reads[:, 1].any()


def test_a_table_bounds_entries_by_its_largest_row_mass():
    op = _table_op([[0.0, 2.0, 0.0], [0.5, 0.0, 1.0]])
    bound = of(op).lipschitz(op, [Measured("max", const(3.0), const(4.0))], None, None)
    assert bound.reads == ("max",) and bound.inputs[0].value == 2.0 and bound.size.value == pytest.approx(6.0)


@pytest.mark.parametrize("table, message", [([[1.0, -1.0]], "nonnegative"), ([[0.0, 0.0]], "not all zero"),
                                            ([[1.0], [1.0, 1.0]], "rectangular")])
def test_the_table_builder_refuses_malformed_tables(table, message):
    with pytest.raises(ValueError, match=message):
        _table_op(table)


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

    traced = trace(Halved, TOKENS, (8, 16), {"x": "BTF"})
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


def test_a_runtime_pad_of_an_axis_without_a_runtime_extent_is_refused():
    """A gathered axis has a fixed extent; a pad by the input's runtime extent would grow it with the input."""
    class GatheredPad(Padded):
        def __init__(self, width):
            super().__init__(width)
            self.register_buffer("index", torch.tensor([0, 2, 1]))

        def forward(self, x):
            return self.out(F.pad(self.inp(x)[:, self.index], (0, 0, 0, x.shape[1] - 4)))

    with pytest.raises(FrontendError, match="the axis has no runtime extent, so its padded extent would be frozen"):
        trace(GatheredPad, TOKENS, (8, 16), {"x": "BTF"})


def test_a_zero_pad_of_the_features_is_the_identity():
    traced = trace(lambda width: Padded(width, shift=True), TOKENS, (8, 16), {"x": "BTF"})
    (pad,) = [op for op in traced.graph.ops if op.kind == "spatial_transform"]
    assert pad.attrs["transform"] == ("pad", (0, 0, 1, 0), None)


def test_a_pad_of_the_features_is_refused():
    class FeaturePad(Padded):
        def forward(self, x):
            return F.pad(self.inp(x), (0, 2))

    with pytest.raises(FrontendError, match="F.pad of a feature axis appends zero features"):
        trace(FeaturePad, TOKENS, (8, 16), {"x": "BTF"})
