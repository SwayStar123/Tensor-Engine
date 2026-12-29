"""Plants of the block-fit gate (`index_maps.rests_on_fitted`), on stand-ins for its floors and reads, so they run
where the core is not built."""
from __future__ import annotations

from unittest import mock

from tensor_engine import Graph, index_maps
from tensor_engine.errors import DerivationError, UnlinkedAxes, UnsupportedMeasurementError
from tensor_engine.index_maps import _Count
from tensor_engine.index_maps import ALL, NONE, Map
from tests.plants import Plant


def _gate(read):
    """The gate on a two-tensor graph, the second's floor resting on a fitted block, the loss reading it by ``read``."""
    g = Graph()
    x = g.input("x", g.dim("d"))
    pooled = g.linear(x, g.dim("e"), "pooled")
    floors = {x: (1, frozenset()), pooled: (1, frozenset({pooled}))}
    with mock.patch.object(index_maps, "_spans", lambda graph: {}), \
            mock.patch.object(index_maps, "_floors", lambda graph, spans: floors), \
            mock.patch.object(index_maps, "reads", lambda graph, cut, *, grid: ({x: ALL, pooled: read}, {})):
        return index_maps.rests_on_fitted(g, frozenset())


def _counted(read):
    """`rests_on_counts` on a one-tensor graph whose floor is an underived input's free count, the loss reading it by
    ``read``."""
    g = Graph()
    x = g.input("x", g.dim("d"))
    floors = {x: (_Count("x"), frozenset({_Count("x")}))}
    with mock.patch.object(index_maps, "_spans", lambda graph: {}), \
            mock.patch.object(index_maps, "_floors", lambda graph, spans: floors), \
            mock.patch.object(index_maps, "reads", lambda graph, cut, *, grid: ({x: read}, {})):
        return index_maps.rests_on_counts(g, frozenset())


def _fork(shared):
    """The same broadcast read twice through one row and its transpose, versus one path."""
    g = Graph()
    d = g.dim("d", base_size=3)
    x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
    x.layout, y.layout = ("batch", 1, 1, d), ("batch", 2, 2, d)
    z = g.add(x, y, "z")
    t = g.reshape(z, (d,), "t", order=(0, 2, 1, 3))
    g.loss(g.add(z, t, "both") if shared else t)
    return index_maps.reads(g, grid=True)


def _cut(physical):
    from tensor_engine.primitives import of
    g = Graph()
    d, h = g.dim("d", base_size=4), g.dim("h", base_size=2)
    op = g.slice(g.input("x", d, encoding="dense"), (h,), "cut", select={0: (0, .5)}).producer
    if physical == "both":
        op.attrs["feature_select"] = op.attrs["select"]
    elif physical in ("position", "lead"):
        op.inputs[0].layout = ("batch", 2, d)
        op.attrs["position_index"] = (-1 if physical == "position" else 1, [1, 0])
    elif physical == "spatial":
        op.inputs[0].layout = ("batch", d, 2, 4)
    elif physical == "invalid":
        op.attrs["select"] = {0: (0, float("nan"))}
    elif physical == "null":
        op.attrs["select"] = None
    elif physical:
        op.attrs["physical_shape"] = ("batch", 4, h)
    if physical == "recorded":
        from tensor_engine import core
        op.attrs["feature_select"] = op.attrs.pop("select")
        with mock.patch.object(core, "_LIB", None):
            return of(op).defn(op)
    return of(op).defn(op)


def _batch_axis(axis):
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    op = g.reshape(x, (d,), "view").producer
    op.attrs.update(physical_shape=("batch", "infer", d), source_batch_axis=axis)
    return of(op).defn(op)


def _without_core(recorded):
    import torch
    from tensor_engine import core
    from tensor_engine.primitives import of
    g = Graph()
    d, h = g.dim("d", base_size=4), g.dim("h", base_size=2)
    op = g.slice(g.input("x", d, encoding="dense"), (h,), "cut", select={0: (0, .5)}).producer
    if recorded:
        op.attrs["feature_select"] = op.attrs.pop("select")
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    with mock.patch.object(core, "_LIB", None):
        return of(op).run(op, [torch.ones(1, 2, 4)], None, ctx)


def _extent(n):
    import torch
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    op = g.reshape(x, (d,), "v", order=(0, 1, 2)).producer
    op.output.layout = ("batch", n, d)
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    return of(op).run(op, [torch.ones(1, 2, 3)], None, ctx)


def _view(count):
    import torch
    from tensor_engine.primitives import of
    g = Graph()
    d, h = g.dim("d", base_size=4), g.dim("h", base_size=2)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    op = g.reshape(x, (h, h), "view").producer
    op.attrs["physical_identity"] = True
    op.output.layout = op.output.placement = ("batch", 2, ("mul", h, h))
    ctx = type("Sizes", (), {"size": staticmethod(lambda d: d.base_size)})()
    return of(op).run(op, [torch.ones(1, 2, count)], None, ctx)


def _drop(count, peer=2):
    import torch
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d", base_size=3)
    x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
    x.layout, y.layout = ("batch", 1, d), ("batch", 2, d)
    op = g.add(x, y, "z").producer
    return of(op).run(op, [torch.ones(1, count, 3), torch.ones(1, peer, 3)], None, None)


PLANTS = {
    "tensor_engine.defn.run:require_grid": Plant(lambda: _drop(1, 0), lambda: _drop(1), raises=ValueError),
    "tensor_engine.primitives.reshape:_execute": Plant(lambda: _extent(3), lambda: _extent(2), raises=ValueError),
    "tensor_engine.primitives.reshape:_view_value": Plant(lambda: _view(3), lambda: _view(4), raises=ValueError),
    "tensor_engine.defn.run:require_drops": Plant(lambda: _drop(2), lambda: _drop(1), raises=ValueError),
    "tensor_engine.primitives.reshape:_require_lead": Plant(lambda: _cut("position"),
                                                            lambda: _cut("lead"), raises=UnlinkedAxes),
    "tensor_engine.primitives.reshape:_selection": (
        Plant(lambda: _batch_axis(1), lambda: _batch_axis(0), raises=UnlinkedAxes),
        Plant(lambda: _cut("recorded"), lambda: _cut(False), raises=ValueError),
        Plant(lambda: _cut("null"), lambda: _cut(False), raises=ValueError),
        Plant(lambda: _cut("invalid"), lambda: _cut(False), raises=ValueError),
        Plant(lambda: _cut("spatial"), lambda: _cut(False), raises=UnlinkedAxes),
        Plant(lambda: _without_core(True), lambda: _without_core(False), raises=UnsupportedMeasurementError),
        Plant(lambda: _cut("both"), lambda: _cut(False), raises=ValueError)),
    "tensor_engine.index_maps:_backward.<locals>.pull": Plant(lambda: _fork(True), lambda: _fork(False),
                                                             raises=DerivationError, core=True),
    # a lag has a position to start from only on an identity or prefix map
    "tensor_engine.index_maps:lagged": Plant(lambda: index_maps.lagged(Map("across", lag=1)),
                                             lambda: index_maps.lagged(Map("identity", lag=1)), raises=ValueError),
    # fires where a read certain to reach some position rests on a free count; silent where it is unread
    "tensor_engine.index_maps:rests_on_counts": Plant(lambda: _counted(ALL), lambda: _counted(NONE)),
    # fires where the loss reads a tensor whose floor rests on a fitted block; silent where that tensor is unread
    "tensor_engine.index_maps:rests_on_fitted": Plant(lambda: _gate(ALL), lambda: _gate(NONE)),
}
