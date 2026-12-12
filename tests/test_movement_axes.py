"""Read and derivative boundaries of movement terms."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensor_engine.defn import diff, term
from tensor_engine.defn.run import interpret
from tensor_engine.graph import DENSE, Graph
from tensor_engine.index_maps import unknown
from tensor_engine.primitives import of


@pytest.mark.parametrize("placed", [True, False])
def test_unrecorded_image_axes(placed):
    """A channel-first transpose exchanges the spatial indices; neither it nor a pick can assume channels last."""
    g = Graph()
    c = g.dim("channel", base_size=3)
    x = g.input("x", c, encoding=DENSE)
    x.layout = None
    if placed:
        x.placement = ("batch", c, ("position", "x", 2), ("position", "x", 3))
    swap = g.reshape(x, (c,), "swap", order=(0, 1, 3, 2)).producer
    pick = g.slice(x, (c,), "pick").producer
    pick.attrs["physical_index"] = (3, 1)
    data = torch.arange(24, dtype=torch.float64).reshape(1, 3, 2, 4)
    ctx = SimpleNamespace(size=lambda dim: dim.base_size, dtype=data.dtype)
    for op, expected in ((swap, data.transpose(2, 3)), (pick, data[..., 1])):
        p = of(op)
        assert torch.equal(interpret(p.defn(op), op, [data], None, ctx), expected)
        assert torch.equal(p.run(op, [data], None, ctx), expected)
        if placed:
            assert p.index_map(op).inputs[0].kind != "identity"
            assert p.axis_links(op) == [[("out", 0), ("in", 0, 0)]]
        else:
            assert p.index_map(op) == unknown(op)
            assert p.local_along(op, c, 0) is None


def test_concat_broadcast_derivatives_bind_the_second_operand():
    """The selected row's tangent is copied, and its pullback adds all the copies."""
    from tests.defn_corpus import broadcast_join
    op = next(op for op in broadcast_join().ops if op.kind == "concat")
    p = of(op)
    ctx = SimpleNamespace(dtype=torch.float64, size=lambda dim: dim.base_size)
    xs = [torch.ones(2, n, 3, dtype=ctx.dtype, requires_grad=True) for n in (5, 1)]
    d = p.defn(op)
    direction = torch.arange(6, dtype=ctx.dtype).reshape_as(xs[1])
    y, dy = torch.autograd.functional.jvp(lambda x: p.run(op, [xs[0], x], None, ctx), xs[1], direction)
    tangent = interpret(term.Defn(diff.tangent(d, 1)), op, xs, None, ctx, seed=direction)
    assert torch.equal(tangent, dy)
    seed = torch.arange(y.numel(), dtype=ctx.dtype).reshape_as(y)
    grad, = torch.autograd.grad(p.run(op, xs, None, ctx), xs[1], seed)
    pullback = interpret(term.Defn(diff.adjoint(d)[1]), op, xs, None, ctx, seed=seed)
    assert torch.equal(pullback, grad)


@pytest.mark.parametrize("left,right,kept", [(5, 5, True), (("input", "ids", 1), ("input", "ids", 1), True),
                                             (5, 1, False), (("input", "x", 1), ("input", "y", 1), False)])
def test_feature_join_reads_the_common_recorded_positions(left, right, kept):
    """Equal physical lengths need no broadcast, independent of which branches produced them."""
    g = Graph()
    h, d = g.dim("h", base_size=2), g.dim("d", base_size=3)

    def branch(name, length):
        x = g.input(name, (h, d), encoding=DENSE)
        x.layout = ("batch", length, h, d)
        return g.act(x, "relu", name + "_relu")

    op = g.concat([branch("x", left), branch("y", right)], (h, g.dim("joined", base_size=6)), "ycat").producer
    p = of(op)
    for i, read in enumerate(p.index_map(op).inputs):
        assert (read.kind == "identity") is kept
        assert (p.local_along(op, h, i) is True) is kept


def test_movement_inputs_name_each_spatial_axis():
    """Adjacent spatial axes are independent even when their extents and two feature extents coincide."""
    g = Graph()
    d, copy = g.dim("d", base_size=2), g.dim("copy", base_size=2)
    x = g.input("x", (d, d), encoding=DENSE)
    x.layout = ("batch", 2, 2, d, d)
    image = g.input("image", d, encoding=DENSE)
    image.layout = ("batch", d, 2, 2)
    for result, source in ((g.reshape(x, (g.dim("flat", base_size=4),), "view"), x),
                           (g.expand(x, (d, copy, d), "copies", new=(1,)), x),
                           (g.unfold(image, (d, g.dim("taps", base_size=4)), "patches",
                                     dict(kind="spatial", kernel_size=2, split_taps=True)), image)):
        op = result.producer
        de = of(op).defn(op)
        leaf, = [v for v in term.walk(de.out) if isinstance(v, term.Input)]
        assert tuple(label.sort for label in leaf.labels) == tuple(
            term.BATCH if axis == "batch" else term.FEATURE if axis == d else term.POSITION for axis in source.layout)
        assert len(set(leaf.labels)) == len(leaf.labels)
        data = torch.arange(2 ** len(source.layout), dtype=torch.float64).view(*([2] * len(source.layout)))
        ctx = SimpleNamespace(size=lambda dim: dim.base_size, dtype=data.dtype)
        assert torch.equal(interpret(de, op, [data], None, ctx), of(op).run(op, [data], None, ctx))


def test_permutation_uses_the_executed_view_not_its_initial_placement():
    """Tracing inserts a singleton after the graph builder has already placed the original three axes."""
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding=DENSE)
    x.layout = None
    x.placement = ("batch", ("position", "x", 1), d)
    view = g.reshape(x, (d,), "view")
    view.producer.attrs.update(physical_shape=("batch", 1, 2, d), source_batch_axis=0)
    op = g.reshape(view, (d,), "transposed", order=(0, 1, 3, 2)).producer
    data = torch.arange(12, dtype=torch.float64).reshape(2, 1, 2, 3)
    ctx = SimpleNamespace(size=lambda dim: dim.base_size, dtype=data.dtype)
    assert op.output.physical_layout == ("batch", 1, d, 2)
    assert of(op).axis_links(op) == [[("out", 0), ("in", 0, 0)]]
    assert torch.equal(interpret(of(op).defn(op), op, [data], None, ctx), data.transpose(2, 3))


def test_crop_resize_unfold_carry_the_recorded_image_axes():
    """Without shape overrides each spatial map must use the preceding map's verified physical output."""
    from tensor_engine.graph import exact_count
    from tests.defn_corpus import spatial_moves
    g = spatial_moves()
    c, taps = g.dims["c"], g.dims["taps"]
    crop, resize, patches = (g.tensors[name] for name in ("crop", "nearest", "patches"))
    assert crop.physical_layout == ("batch", c, 4, 3)
    assert resize.physical_layout == ("batch", c, 6, 6)
    batch, packed, windows = patches.physical_layout
    assert (batch, packed, exact_count(windows)) == ("batch", ("mul", c, taps), 9)
    op = patches.producer
    assert of(op).axis_links(op) == [[("out", 0), ("in", 0, 0)]]
