"""`executed_axes`: execution and certification read one resolver of an op's recorded axes. Regressions of review r3,
each executed through `GraphModel` in float64: a select keyed off the integers, and an explicit norm axis counted from
the start of a tensor executed without the layout's position axis."""
import inspect
import re
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Propagation, derive_for, executed_axes, primitives, torch_ops
from tensor_engine.graph import Dim, Reduction
from tensor_engine.onset import loss_ignored
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_model import GraphModel, Shape

INIT = Assumptions(gradient_scale="init", propagation=Propagation(default=None))
FIRST, SECOND = (F(0), F(1, 2)), (F(1, 2), F(1))


def model(g: Graph, d, base: dict, seed: int = 0) -> GraphModel:
    torch.manual_seed(seed)
    return GraphModel(g, d, parameterize(d, ADAM), Shape(base, {"width": 1}, {})).double()


# ----- a select's keys -------------------------------------------------------------------------------------------
def halves(keys: tuple, bounds=(FIRST, SECOND)) -> Graph:
    """h = W x on (batch, f) after a position mean, read by two selects (``keys``, ``bounds``) of h's full dims through
    one shared readout."""
    g = Graph()
    x = g.position_reduce(g.input("x", g.dim("in"), encoding="dense"), "pooled", (1,), operation="mean")
    h = g.linear(x, g.dim("f", width=1), "h")
    out = g.dim("out")
    for side, key, kept in zip("ab", keys, bounds):
        part = g.slice(h, h.dims, side, select={key: kept})
        g.loss(g.linear(part, out, f"y_{side}", shared="y_a" if side == "b" else None))
    return g


@pytest.mark.parametrize("key", [0.5, F(1, 2), True, 0.0])
def test_a_select_key_that_is_not_an_int_is_refused(key):
    """Review r3 regression: a key 0.5 passed `0 <= k < len(dims)`, `read_region` keyed disjoint halves on it while
    `run` enumerated integer keys only and read h whole twice, so the two reads cancelled exactly, yet certified."""
    with pytest.raises(ValueError, match="select key"):
        halves((key, key))


def test_a_recorded_non_int_key_is_refused_by_certification_and_execution():
    """The same attr recorded past the builder: neither `read_region` nor `run` reads it."""
    g = halves((0, 0))
    executed = model(g, derive_for(g, ADAM), {"in": 6, "f": 4, "out": 3})
    for side in "ab":
        op = g.tensors[side].producer
        op.attrs["select"] = {0.5: op.attrs["select"][0]}
    op = g.tensors["a"].producer
    with pytest.raises(ValueError, match="select key"):
        primitives.of(op).read_region(op, 0)
    with pytest.raises(ValueError, match="select key"):
        executed(None, inputs={"x": torch.randn(2, 5, 6, dtype=torch.double)})


def test_whole_reads_through_a_shared_readout_cancel_and_are_not_certified():
    """What the fractional keys executed: two whole reads (no key) through a shared readout with opposite seeds cancel
    exactly; the engine certifies nothing there."""
    g = halves((0, 0), ((F(0), F(1)), (F(0), F(1))))
    d = derive_for(g, ADAM)
    assert ("grad", "h") not in d.noncancelled
    m = model(g, d, {"in": 6, "f": 4, "out": 3})
    (y_a, y_b), recorded = m(None, record=True, retain_grad=True,
                             inputs={"x": torch.randn(2, 5, 6, dtype=torch.double)})
    s = torch.randn_like(y_a)
    ((y_a * s).sum() - (y_b * s).sum()).backward()
    h = recorded["h"][0]
    assert bool(recorded["a"][0].grad.any()) and not bool(h.grad.any())


# ----- explicit norm axes ----------------------------------------------------------------------------------------
def centred_k() -> Graph:
    """y = W x on (k, f) (both of 3), recorded (batch, position, k, f); a gainless LayerNorm over executed axis 2 of
    that rank (k); averaged over k (axis -2) into the loss."""
    g = Graph()
    k, f = g.dim("k", base_size=3), g.dim("f", base_size=3)
    y = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, f), "W")
    z = g.norm(y, "z", gain=False, kind="layer", over=Reduction.of(g, (k,), "z", executed=((2,), 4)))
    g.loss(g.feature_reduce(z, (k,), (f,), "m", "mean", (-2,), False))
    return g


def test_an_explicit_norm_axis_is_not_read_as_a_fixed_sum_from_the_end():
    """Review r3 regression: `fixed_sums` named recorded axis 2 as -2, so the mean over -2 read as zero and W frozen.
    Executed on a position-less input the tensor is (batch, k, f): axis 2 would centre f while the mean reduces k
    (the reviewer's rows below); the norm's explicit axis now executes at its recorded rank only, so that run raises."""
    g = centred_k()
    m = g.tensors["m"].producer
    assert not primitives.of(m).forward_zero(m, [False], None)
    assert "W" not in loss_ignored(g)
    d = derive_for(g, ADAM, INIT)
    assert d.params["W"].param.trainable
    executed = model(g, d, {"in": 6, "k": 3, "f": 3})
    with pytest.raises(ValueError, match="count from the start of the recorded rank-4 layout"):
        executed(None, record=True, inputs={"x": torch.randn(2, 6, dtype=torch.double)})
    rows = torch.tensor([[[1.0, 2, 4], [2, 5, 3], [1, 2, 4]]], dtype=torch.double)
    mean = torch_ops.norm(rows, (2,), kind="layer", eps=0.0).mean(-2)
    assert torch.allclose(mean, torch.tensor([[-4.0, 1, 3]], dtype=torch.double) / 14 ** 0.5)


def test_an_explicit_norm_axis_executed_at_the_recorded_rank_is_zero_yet_not_certified():
    """Just inside the executed fact: at the recorded rank the norm centres k and the mean over k is 0 to rounding;
    the engine refuses the reading (a nonnegative axis names another executed axis at another rank)."""
    g = centred_k()
    d = derive_for(g, ADAM, INIT)
    assert "W" not in loss_ignored(g) and d.params["W"].param.trainable
    (out,), recorded = model(g, d, {"in": 6, "k": 3, "f": 3})(
        None, record=True, inputs={"x": torch.randn(2, 4, 6, dtype=torch.double)})
    assert float(out.detach().abs().max()) < 1e-12 * float(recorded["z"][0].detach().abs().max())


# ----- coverage: every recorded executed axis (`executed_axes.AXIS_ATTRS`) -----------------------------------------
WITH_POSITIONS = 3          # the executed position extent; the position-less run drops that axis


def _x(g: Graph, *dims):
    return g.input("x", dims, encoding="dense")


def _dims(g: Graph):
    if "k" not in g.dims:
        g.dim("k", base_size=3)
        g.dim("v", base_size=4)
    return g.dims["k"], g.dims["v"]


def _buffered(build, attrs):
    """``build(g, x)`` on x (v,) as a fixed-buffer op (`offset`, `scale`) recording ``attrs``."""
    def case(g):
        y = build(g, _x(g, _dims(g)[1]))
        y.producer.attrs.update(buffer="m", physical_rank=3, **attrs)
        return y
    return case


def _placed(build, **attrs):
    """``build(g, x)`` on x (v,), its axis attrs placed after the builder as the frontend records them."""
    def case(g):
        y = build(g, _x(g, _dims(g)[1]))
        y.producer.attrs.update(attrs)
        return y
    return case


def _mix(g):
    k, v = _dims(g)
    y = g.mix(_x(g, k), g.input("values", (k, v), encoding="dense"), k, "y")
    y.producer.attrs["values_order"] = (0, 1, 2, 3)     # the values' executed order, recorded at rank 4
    return y


def _rope(g):
    h, d = g.dim("h", base_size=2), g.dim("d", base_size=4)
    x = _x(g, h, d)
    x.layout = ("batch", h, g.seq, d)                   # executed (batch, h, positions, d)
    y = g.rope(x, "y", d)
    assert y.producer.attrs["position_axis"] == 2
    return y


def _traced_reshape(g):
    """A traced physical reshape reading its batch extent at recorded axis 1 of a rank-3 input (of extent 3: the
    reshape (3, 2, v) of the executed (2, 3, v))."""
    y = g.reshape(x := _x(g, _dims(g)[1]), x.dims, "y")
    y.producer.attrs.update(physical_shape=("batch", 2, *x.dims), source_batch_axis=1, physical_rank=3)
    return y


def _position_index(g):
    return g.slice(x := _x(g, *_dims(g)), x.dims, "y", position_index=(1, 0))


def _physical_index(g):
    k, v = _dims(g)
    y = g.slice(_x(g, k, v), (v,), "y")
    y.producer.attrs["physical_index"] = (2, 0)         # the first k entry, at recorded axis 2
    return y


# each builds y through its builder on input x (and values) executed (batch, positions, *dims)
AXIS_CASES = {
    ("bias", "channel_axis"): _placed(lambda g, x: g.bias(x, "y", zero_init=False), channel_axis=2, physical_rank=3),
    ("concat", "physical_axis"): lambda g: g.concat([x := _x(g, _dims(g)[1]), x], x.dims, "y", along="positions",
                                                    physical_axis=(1, 3)),
    ("feature_reduce", "reduce_axes"): lambda g: g.feature_reduce(_x(g, *_dims(g)), (_dims(g)[0],), (_dims(g)[1],),
                                                                  "y", "mean", (2,), False),
    ("feature_softmax", "axis"): lambda g: g.group_softmax(_x(g, _dims(g)[1]), 1, (0, 0, 1), "y"),
    ("gain", "channel_axis"): _placed(lambda g, x: g.gain(x, "y", x.dims), channel_axis=2, physical_rank=3),
    ("mix", "values_order"): _mix,
    ("norm", "over"): lambda g: g.norm(_x(g, *_dims(g)), "y", gain=False, kind="layer",
                                       over=Reduction.of(g, (_dims(g)[0],), "y", ((2,), 4))),
    ("norm", "channel_axis"): _placed(lambda g, x: g.norm(x, "y"), channel_axis=2, physical_rank=3),
    ("offset", "buffer_axis"): _buffered(lambda g, x: g.offset(x, "y", table="m"), {"buffer_axis": 2}),
    ("offset", "buffer_order"): _buffered(lambda g, x: g.offset(x, "y", table="m"), {"buffer_order": (0, 1, 2)}),
    ("position_reduce", "reduce_axes"): lambda g: g.position_reduce(_x(g, _dims(g)[1]), "y", (1,)),
    ("reshape", "order"): lambda g: g.reshape(_x(g, *_dims(g)), _dims(g), "y", order=(0, 2, 1, 3)),
    ("reshape", "physical_index"): _physical_index,
    ("reshape", "position_index"): _position_index,
    ("reshape", "source_batch_axis"): _traced_reshape,
    ("rope", "position_axis"): _rope,
    ("scale", "buffer_axis"): _buffered(lambda g, x: g.scale(x, None, "y"), {"buffer_axis": 2}),
    ("scale", "buffer_order"): _buffered(lambda g, x: g.scale(x, None, "y"), {"buffer_order": (0, 1, 2)}),
    ("scan", "axis"): lambda g: g.scan(_x(g, _dims(g)[1]), "y", "sum", 1),
}


def test_every_recorded_axis_attr_has_a_case():
    assert set(AXIS_CASES) == {(kind, attr) for kind, attrs in executed_axes.AXIS_ATTRS.items() for attr in attrs}
    assert set(executed_axes.AXIS_ATTRS) <= set(primitives.PRIMITIVES)


@pytest.mark.parametrize("case", sorted(AXIS_CASES), ids="-".join)
def test_a_recorded_axis_executes_alike_from_the_end_or_is_refused_at_a_position_less_rank(case):
    """Built through its builder, executed on its recorded layout (3 positions) and position-less: the position-less
    run is refused by `executed_axes` or equals the recorded run at position 0."""
    kind, attr = case
    g = Graph()
    y = AXIS_CASES[case](g)
    g.loss(y)
    assert y.producer.kind == kind and attr in y.producer.attrs
    base = {"in": 6, "k": 3, "v": 4, "h": 2, "d": 4}
    executed = model(g, derive_for(g, ADAM, INIT), base)
    if "buffer" in y.producer.attrs:
        setattr(executed, executed._fixed_buffer_names[("m", 0)], torch.rand(4, dtype=torch.double) + 1)
    sources = [t for t in g.tensors.values() if t.producer is None]
    inputs = {t.name: torch.randn(*(2 if a == "batch" else base[a.name] if isinstance(a, Dim) else WITH_POSITIONS
                                    for a in t.physical_layout), dtype=torch.double) for t in sources}
    _, full = executed(None, record=True, inputs=inputs)
    try:
        _, less = executed(None, record=True, inputs={t.name: inputs[t.name].select(position(t), 0) for t in sources})
    except ValueError as error:
        assert "count from the start of the recorded rank" in str(error), error
        return
    torch.testing.assert_close(less["y"][0], full["y"][0].select(position(y), 0))


def position(t) -> int:
    """The position axis of ``t``'s recorded layout."""
    (axis,) = [i for i, a in enumerate(executed_axes.recorded_layout(t)) if a != "batch" and not isinstance(a, Dim)]
    return axis


@pytest.mark.parametrize("case", ["feature_reduce", "concat"])
def test_axes_named_from_the_end_execute_alike_or_are_refused_position_less(case):
    """A feature axis named from the end is the same executed axis position-less (the run equals the recorded one at
    position 0); a concat's default axis, the one before the features, is refused where it would be the batch."""
    g = Graph()
    k, v = _dims(g)
    x = _x(g, k, v)
    y = {"feature_reduce": lambda: g.feature_reduce(x, (k,), (v,), "y", "sum", (-2,), False),
         "concat": lambda: g.concat([x, x], x.dims, "y", along="positions")}[case]()
    g.loss(y)
    executed = model(g, derive_for(g, ADAM, INIT), {"k": 3, "v": 4})
    full = torch.randn(2, WITH_POSITIONS, 3, 4, dtype=torch.double)
    _, recorded = executed(None, record=True, inputs={"x": full})
    if case == "concat":
        with pytest.raises(ValueError, match="position-less"):
            executed(None, inputs={"x": full[:, 0]})
        return
    _, less = executed(None, record=True, inputs={"x": full[:, 0]})
    torch.testing.assert_close(less["y"][0], recorded["y"][0][:, 0])


# attrs whose names read like an axis but hold none: a feature `Dim` (or dims) or a flag
NOT_EXECUTED_AXES = {("bias", "bias_dims"), ("concat", "axis"), ("feature_reduce", "keepdim"),
                     ("position_reduce", "keepdim"), ("route", "top_dim")}
LOCAL_RESOLUTION = re.compile(r"%\s*(?:len\(\w*(?:layout|shape)\w*\)|\w+\.dim\(\)|\w+\.ndim\b)|\bshape\[1\]")


def _module_source(kind: str) -> str:
    return inspect.getsource(inspect.getmodule(type(primitives.PRIMITIVES[kind])))


def test_every_axis_like_attr_a_primitive_reads_is_registered():
    """A primitive reading an attr named like an axis reads a registered one (`executed_axes.AXIS_ATTRS`) or one that
    holds no executed axis: a new recorded axis cannot bypass the coverage test above."""
    read = re.compile(r'attrs(?:\.get)?[\[(]"(\w*(?:axis|axes|order|_index|dim)\w*)"')
    unregistered = {(kind, name) for kind in primitives.PRIMITIVES for name in read.findall(_module_source(kind))
                    if name not in executed_axes.AXIS_ATTRS.get(kind, ())}
    assert unregistered == NOT_EXECUTED_AXES


@pytest.mark.parametrize("kind", sorted(executed_axes.AXIS_ATTRS))
def test_no_recorded_axis_is_resolved_locally(kind):
    """The modules of the primitives recording axes resolve none modulo a rank or at a fixed position axis: every one
    goes through `executed_axes`."""
    assert not LOCAL_RESOLUTION.findall(_module_source(kind))
