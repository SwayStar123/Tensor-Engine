"""`Primitive.fixed_sums` is a fact about executed axes: a gainless LayerNorm's centred sum, read by a feature mean or
a mix after a reshape that permutes the physical axes, executed through `GraphModel`."""
import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Propagation, derive_for, primitives, torch_ops
from tensor_engine.graph import Reduction
from tensor_engine.onset import loss_ignored
from tensor_engine.parameterization import parameterize
from tensor_engine.rulelang.vocabulary import fixes_sums
from tensor_engine.torch_model import GraphModel, Shape

INIT = Assumptions(gradient_scale="init", propagation=Propagation(default=None))


def permuted_readout(names, order, reduced: str, axis: int) -> Graph:
    """y = W x on dims ``names`` (k of 3, f growing), physically permuted by ``order``, a gainless LayerNorm over its
    logical last dim (executed: the last physical axis), averaged over dim ``reduced`` at physical ``axis`` into the
    loss."""
    g = Graph()
    dims = tuple(g.dim(n, base_size=3) if n == "k" else g.dim(n, width=1) for n in names)
    y = g.linear(g.input("x", g.dim("in"), encoding="dense"), dims, "W")
    p = y if order is None else g.reshape(y, dims, "p", order=order)
    z = g.norm(p, "z", gain=False, kind="layer", over=dims[-1:])
    kept = tuple(d for d in dims if d.name != reduced)
    g.loss(g.feature_reduce(z, (g.dims[reduced],), kept, "m", "mean", (axis,), False))
    return g


@pytest.mark.parametrize("names, order, reduced, axis, zero", [
    ("f", (0, 2, 1), "f", 1, False),        # positions moved last: the norm centres positions, f is reduced
    ("f", None, "f", -1, True),             # layouts agree: the centred f is reduced
    ("kf", None, "f", -1, True),
    ("kf", (0, 1, 3, 2), "k", -1, True),    # f and k swapped: the executed centred axis is k, which is reduced
    ("kf", (0, 1, 3, 2), "f", 2, False),    # ...and f, which is reduced, is not centred
    ("kf", (0, 3, 2, 1), "f", 1, False),    # positions moved last
])
def test_the_fixed_sum_holds_on_the_executed_axes(names, order, reduced, axis, zero):
    """The engine reads the mean as a structural zero and W as unread exactly where, executed in float64 at two widths
    with every parameter generic, the mean is 0 to rounding and W's gradient is."""
    g = permuted_readout(names, order, reduced, axis)
    m = g.tensors["m"]
    assert primitives.of(m.producer).forward_zero(m.producer, [False], None) is zero
    assert ("W" in loss_ignored(g)) is zero
    d = derive_for(g, ADAM, INIT)
    assert d.params["W"].param.trainable is not zero
    for width in (1, 4):
        torch.manual_seed(width)
        model = GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 6, "k": 3, "f": 3}, {"width": width}, {})).double()
        with torch.no_grad():
            for w in model.parameters():
                w.normal_()
        weight = model.params[model.key("W", 0)].requires_grad_(True)      # frozen where read as unread
        x = torch.randn(2, 4, 6, dtype=torch.float64)
        (out,), recorded = model(None, record=True, retain_grad=True, inputs={"x": x})
        z = recorded["z"][0]
        grads = torch.autograd.grad((out * torch.randn_like(out)).sum(), (weight, recorded["W"][0], z))
        value = float(out.detach().abs().max() / z.detach().abs().max())
        gradient = max(float(grad.abs().max() / grads[-1].abs().max()) for grad in grads[:2])
        assert (value < 1e-6) is zero and (value > 1e-3) is not zero, value
        assert (gradient < 1e-6) is zero and (gradient > 1e-3) is not zero, gradient


def centred_mix(names, order):
    """Weights: a gainless LayerNorm of W x on dims ``names`` (``order``: physically permuted first) over its logical
    last dim, mixed over k with values that are copies along k."""
    g = Graph()
    dims = tuple(g.dim(n, base_size=3) for n in names)
    x = g.input("x", g.dim("in"), encoding="dense")
    y = g.linear(x, dims, "W")
    z = g.norm(y if order is None else g.reshape(y, dims, "p", order=order), "z", gain=False, kind="layer",
               over=dims[-1:])
    v = g.dim("v", width=1)
    values = g.expand(g.linear(x, (v,), "V"), (g.dims["k"], v), "values", new=(0,))
    g.loss(g.mix(z, values, g.dims["k"], "m"))
    return g


@pytest.mark.parametrize("names, order, read", [
    ("k", None, True),                      # the norm centres k, which the mix sums
    ("kf", None, False),                    # it centres f, which the mix does not sum
    ("kf", (0, 1, 3, 2), False),            # it centres the last axis, holding k, but the mix sums the one holding f
])
def test_a_mix_reads_a_fixed_sum_only_on_the_axis_it_executes(names, order, read):
    """The norm fixes its last executed axis's sums; where the mix reads its weights' sum over k as fixed, executed in
    float64 the mix of copies along k is 0 to rounding."""
    g = centred_mix(names, order)
    z, mix = g.tensors["z"].producer, g.tensors["m"].producer
    assert primitives.of(z).fixed_sums(z) == {frozenset({-1}): 0.0}
    assert fixes_sums(mix, 0, "copy_axis") is read
    if read:
        d = derive_for(g, ADAM, INIT)
        model = GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 6, "k": 3, "v": 4}, {"width": 2}, {})).double()
        with torch.no_grad():
            for w in model.parameters():
                w.normal_()
        (out,), recorded = model(None, record=True, inputs={"x": torch.randn(2, 4, 6, dtype=torch.float64)})
        assert float(out.detach().abs().max()) < 1e-12 * float(recorded["values"][0].detach().abs().max())


def test_an_empty_reduction_is_refused():
    """Executed, a norm over dim=() centres every axis, so its features do not sum to 0: no graph may record one (it
    would fix that sum)."""
    x = torch.tensor([[1.0, 2.0], [3.0, 8.0]], dtype=torch.float64)
    expected = torch.tensor([-2.0, 2.0], dtype=torch.float64) / 7.25 ** 0.5
    assert torch.allclose(torch_ops.norm(x, (), kind="layer").mean(-1), expected)
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    with pytest.raises(ValueError, match="a reduction over no axes"):
        g.norm(x, "z", gain=False, kind="layer", over=Reduction.of(g, (), "empty"))
    with pytest.raises(ValueError, match="is not a suffix"):
        g.norm(x, "z", gain=False, kind="layer", over=())
