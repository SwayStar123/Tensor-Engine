import pytest
import torch
from torch import nn

from tensor_engine.frontend import FrontendError, _Builder, trace
from tensor_engine.graph import Graph
from tensor_engine.primitives.expand import expand_copies
from tensor_engine.torch_model import Shape


@pytest.mark.parametrize(
    "have,want,growing",
    [(2, 3, False), (2, 4, True), (1, 2, True), (None, 4, False)],
    ids=["fixed-nonmultiple", "independent-rounding", "growing-base-one", "unknown-fixed-source"],
)
def test_expand_refuses_unproved_repeats(have, want, growing):
    g = Graph()
    axes = {"width": 1} if growing else {}
    source, target = (g.dim(name, base_size=base, **axes) for name, base in (("have", have), ("want", want)))
    x = g.input("x", source, encoding="dense")
    with pytest.raises(ValueError, match="expand requires want to be a positive integer multiple of have"):
        g.expand(x, (target,), "copied", new=())
    assert "copied" not in g.tensors


def test_expand_refuses_an_unregistered_inserted_axis():
    g = Graph()
    x = g.input("x", (), encoding="dense")
    with pytest.raises(ValueError, match="expand requires output dimensions registered in the graph"):
        g.expand(x, (Graph().dim("copies"),), "copied", new=(0,))


def test_expand_keeps_fixed_extents_exact():
    g = Graph()
    base = 2**53 + 1
    source, target = g.dim("have", base_size=base), g.dim("want", base_size=3 * base)
    x = g.input("x", source, encoding="dense")
    g.expand(x, (target,), "copied", new=())
    shape = Shape({"have": base, "want": 3 * base}, {}, {})
    assert shape.size(g, "have") == base
    assert shape.size(g, "want") == 3 * base


@pytest.mark.parametrize("have,want,repeats", [(2, 4, 2), (4, 12, 3)])
def test_dependent_expand_multiplies_the_executed_extent(have, want, repeats):
    g = Graph()
    source = g.dim("have", base_size=2, width=1)
    target = g.dim("want", base_size=4, width=1)
    g.require_dim_multiple(target, source)
    x = g.input("x", source, encoding="dense")
    copied = g.expand(x, (target,), "copied", new=())
    shape = Shape({"have": have, "want": want}, {"width": 1.3}, {})
    shape.validate(g)
    values = torch.arange(shape.size(g, source.name), dtype=torch.float64)
    actual = expand_copies(values, copied.producer.attrs["sources"], copied.dims, lambda d: shape.size(g, d.name))
    torch.testing.assert_close(actual, values.repeat_interleave(repeats))
    torch.testing.assert_close(actual.square().mean(), values.square().mean())


def test_dependent_expand_refuses_incompatible_base_override():
    g = Graph()
    source, target = g.dim("have", base_size=2, width=1), g.dim("want", base_size=4, width=1)
    g.require_dim_multiple(target, source)
    shape = Shape({"have": 3, "want": 4}, {"width": 1.3}, {})
    with pytest.raises(ValueError, match="base size of want must be a positive integer multiple of have"):
        shape.validate(g)
    with pytest.raises(ValueError, match="base size of want must be a positive integer multiple of have"):
        shape.size(g, target.name)


def test_dependent_extent_refuses_conflicts_and_cycles():
    g = Graph()
    source, target, other = (g.dim(name, width=1) for name in ("have", "want", "other"))
    g.require_dim_multiple(target, source)
    with pytest.raises(ValueError, match="conflicting extents"):
        g.require_dim_multiple(target, other)
    with pytest.raises(ValueError, match="conflicting extents"):
        g.require_dim_multiple(source, target)


def test_dependent_extent_refuses_incompatible_reference_sizes():
    g = Graph()
    source, target = g.dim("have", base_size=2, width=1), g.dim("want", base_size=3, width=1)
    with pytest.raises(ValueError, match="base size of want must be a positive integer multiple of have"):
        g.require_dim_multiple(target, source)


@pytest.mark.parametrize("growth", [0, 0.5, 2])
def test_dependent_extent_refuses_incompatible_growth(growth):
    g = Graph()
    source = g.dim("have", base_size=2, width=1)
    target = g.dim("want", base_size=8, width=growth)
    with pytest.raises(ValueError, match="match its growth law"):
        g.require_dim_multiple(target, source)
    with pytest.raises(ValueError, match="expand requires want to be a positive integer multiple of have"):
        g.expand(g.input("x", source, encoding="dense"), (target,), "copied", new=())


def test_dependent_extent_refuses_a_foreign_dimension():
    g = Graph()
    with pytest.raises(ValueError, match="dimensions of the same graph"):
        g.require_dim_multiple(g.dim("want"), Graph().dim("have"))


def test_dependent_extent_refuses_a_shrinking_repeat_count():
    g = Graph()
    source = g.dim("have", base_size=2, width=1)
    target = g.dim("want", base_size=8, width=0.5)
    with pytest.raises(ValueError, match="no shrinking repeat axis"):
        g.require_dim_multiple(target, source, copies=target.size - source.size)


class _Repeat(nn.Module):
    def __init__(self, counts, dim=-1):
        super().__init__()
        self.proj = nn.Linear(2, 2, bias=False)
        self.register_buffer("counts", torch.tensor(counts))
        self.dim = dim

    def forward(self, x):
        return self.proj(x).repeat_interleave(self.counts, dim=self.dim)


def _trace_repeat(build):
    return trace(build, lambda _: (torch.ones(2, 3, 2),), (2, 4), {"x": "BTF"}, check=False)


def test_frontend_accepts_positive_scalar_tensor_repeats():
    traced = _trace_repeat(lambda _: _Repeat([2]))
    (repeat,) = (op for op in traced.graph.ops if op.kind == "expand")
    assert repeat.inputs[0].dims[-1].extent == 2
    assert repeat.output.dims[-1].extent == 4


@pytest.mark.parametrize(
    "counts,message",
    [([1, 3], "requires a scalar repeat count"), ([0], "requires a positive repeat count")],
    ids=["nonuniform", "zero-count"],
)
def test_frontend_refuses_invalid_repeats_in_a_later_build(counts, message):
    with pytest.raises(FrontendError, match=f"repeat_interleave {message} in every build"):
        _trace_repeat(lambda width: _Repeat([2] if width == 2 else counts))


def test_frontend_refuses_unproved_runtime_tensor_repeats():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    repeats = graph.placeholder("repeats")
    node = graph.call_method("repeat_interleave", (x, repeats))
    builder = object.__new__(_Builder)
    builder.groups = {node.name: (node,)}
    builder.records = [{"repeats": torch.tensor([2])}]
    with pytest.raises(FrontendError, match="repeat_interleave requires a scalar repeat count in every build"):
        builder.repeat(node, None)


def test_frontend_refuses_flattening_repeat():
    with pytest.raises(FrontendError, match="repeat_interleave must retain the input axes"):
        _trace_repeat(lambda _: _Repeat([2], dim=None))


def test_frontend_refuses_runtime_size_as_a_feature_repeat():
    class RepeatByLength(nn.Module):
        def forward(self, x):
            return x.repeat_interleave(x.size(1), dim=-1)

    with pytest.raises(FrontendError, match="repeat_interleave count depends on a runtime value"):
        _trace_repeat(lambda _: RepeatByLength())


def test_frontend_matches_the_executed_repeated_parameter_extent():
    class RepeatedReadout(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.project = nn.Linear(2, width, bias=False)
            self.readout = nn.Linear(3 * width, 1, bias=False)

        def forward(self, x):
            return self.readout(self.project(x).repeat_interleave(3, dim=-1))

    traced = _trace_repeat(RepeatedReadout)
    sizes, ratios = traced._check_built_at(RepeatedReadout(3), {"width": 2.6}, frozenset())
    target = next(op.output.dims[-1] for op in traced.graph.ops if op.kind == "expand")
    shape = Shape(traced.base_sizes, ratios, {})
    assert sizes["readout.weight"][target.name] == shape.size(traced.graph, target.name) == 9

    incompatible = RepeatedReadout(3)
    incompatible.readout = nn.Linear(8, 1, bias=False)
    with pytest.raises(ValueError, match="is not its shape at scale"):
        traced._check_built_at(incompatible, {"width": 2.6}, frozenset())
