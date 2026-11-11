"""`executed_axes`: execution and certification read one resolver of an op's recorded axes. Regressions of review r3,
each executed through `GraphModel` in float64: a select keyed off the integers, and an explicit norm axis counted from
the start of a tensor executed without the layout's position axis."""
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Propagation, derive_for, primitives, torch_ops
from tensor_engine.graph import Reduction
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
    Executed on a position-less input the tensor is (batch, k, f): the norm centres f (axis 2), the mean reduces k."""
    g = centred_k()
    m = g.tensors["m"].producer
    assert not primitives.of(m).forward_zero(m, [False], None)
    assert "W" not in loss_ignored(g)
    d = derive_for(g, ADAM, INIT)
    assert d.params["W"].param.trainable
    executed = model(g, d, {"in": 6, "k": 3, "f": 3})
    weight = executed.params[executed.key("W", 0)]
    (out,), recorded = executed(None, record=True, inputs={"x": torch.randn(2, 6, dtype=torch.double)})
    gw, = torch.autograd.grad((out * torch.randn_like(out)).sum(), (weight,))
    assert float(out.detach().abs().max()) > 1e-3 and float(gw.abs().max()) > 1e-3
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
