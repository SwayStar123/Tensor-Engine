"""Second adversarial round on `noncancellation._disjoint_support` (`Primitive.read_region`) and on exact fixed sums
(`Primitive.fixed_sums`, `ZeroSum`), each attempt executed through `GraphModel` in float64: counterexamples (strict
xfails, the reason naming the hole), guard-passing graphs that hold, and per claim a control just outside the guard."""
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, primitives
from tensor_engine.exponents import Mono
from tensor_engine.graph import Reduction
from tensor_engine.onset import loss_ignored
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_model import GraphModel, Shape
from tests.test_noncancellation_breakit import INIT, h_statement

FIRST, SECOND = (F(0), F(1, 2)), (F(1, 2), F(1))
FIXED_SUM = "exact fixed sum"


def run(g: Graph, d, base: dict, width: int = 1, seed: int = 0):
    """(outputs, recorded tensors) of g at init, float64."""
    torch.manual_seed(seed)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(base, {"width": width}, {})).double()
    return model(None, record=True, retain_grad=True, inputs={"x": torch.randn(2, 5, base["in"], dtype=torch.double)})


def read_parts(g: Graph, d, base: dict, readers: tuple[str, str], width: int = 1):
    """h's gradient and the two readers' contributions, the loss seeding the second readout with the first's seed
    negated (shared readouts: equal reads cancel exactly)."""
    (y_a, y_b), recorded = run(g, d, base, width)
    s = torch.randn_like(y_a)
    ((y_a * s).sum() - (y_b * s).sum()).backward(retain_graph=True)
    h = recorded["h"][0]
    total = h.grad.clone()
    parts = [torch.autograd.grad(recorded[n][0], h, recorded[n][0].grad, retain_graph=True)[0] for n in readers]
    return total, parts


# ----- disjoint support ------------------------------------------------------------------------------------------
def keyed_selects(key: int) -> Graph:
    """h = W x read by two selects keyed ``key`` (halves [0, 1/2), [1/2, 1)), each output of h's full size, through one
    shared readout. A key outside 0..len(dims)-1 is accepted by `Graph.slice`; `Reshape.run` selects nothing on it."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("fused", width=1), "h")
    out = g.dim("out")
    for side, kept in (("a", FIRST), ("b", SECOND)):
        part = g.slice(h, h.dims, f"part_{side}", select={key: kept})
        g.loss(g.linear(part, out, f"y_{side}", shared="y_a" if side == "b" else None))
    return g


@pytest.mark.xfail(strict=True, reason="read_region keys a select's ranges as k - len(dims) without checking "
                                       "0 <= k < len(dims); Reshape.run ignores such a key and reads h whole, so two "
                                       "'disjoint halves' are two whole reads that cancel, yet h is certified")
@pytest.mark.parametrize("key", [-1, 1])
def test_a_select_keyed_off_the_dims_does_not_certify(key):
    g = keyed_selects(key)
    d = derive_for(g, ADAM)
    total, (a, b) = read_parts(g, d, {"in": 6, "fused": 8, "out": 3}, ("part_a", "part_b"))
    assert float(a.norm()) > 0 and torch.equal(a, -b) and not bool(total.any())       # executed: they cancel
    assert ("grad", "h") not in d.noncancelled and h_statement(d)


def indexed_reads(index: int, k_size: int) -> Graph:
    """h = W x on (k, mid), k fixed: read by a select of k's first half and by one entry of k (``physical_index``, as
    the frontend's unbind records it), each regrouped to (mid,) and read by one shared readout."""
    g = Graph()
    k, mid = g.dim("k", base_size=k_size), g.dim("mid", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, mid), "h")
    half = g.dim("k_half", base_size=k_size // 2)
    a = g.slice(h, (half, mid), "part_a", select={0: FIRST})
    a = g.reshape(a, (g.dim("flat", width=1, base_size=k_size // 2 * 8),), "flat_a") if k_size > 2 else \
        g.reshape(a, (mid,), "flat_a")
    b = g.slice(h, (mid,), "part_b")
    b.producer.attrs["physical_index"] = (-2, index)
    if k_size > 2:
        g.loss(g.linear(a, g.dim("out_a"), "y_a"))
        g.loss(g.linear(b, g.dim("out_b"), "y_b"))
    else:
        out = g.dim("out")
        g.loss(g.linear(a, out, "y_a"))
        g.loss(g.linear(b, out, "y_b", shared="y_a"))
    return g


@pytest.mark.parametrize("index", [3, -1])
def test_an_entry_outside_a_selected_half_is_certified_and_disjoint_executed(index):
    """Guard passed and sound: k's first half and its last entry (index 3 or -1 of 4) read disjoint entries
    executed, so the contributions' supports never meet."""
    g = indexed_reads(index, 4)
    d = derive_for(g, ADAM)
    assert ("grad", "h") in d.noncancelled
    (y_a, y_b), recorded = run(g, d, {"in": 6, "k": 4, "k_half": 2, "mid": 8, "flat": 16, "out_a": 3, "out_b": 3})
    ((y_a * torch.randn_like(y_a)).sum() + (y_b * torch.randn_like(y_b)).sum()).backward(retain_graph=True)
    h = recorded["h"][0]
    a, b = (torch.autograd.grad(recorded[n][0], h, recorded[n][0].grad, retain_graph=True)[0]
            for n in ("part_a", "part_b"))
    assert bool(a.any()) and bool(b.any()) and not bool((a * b).any())


def test_support_control_an_entry_inside_the_selected_half_stays_stated():
    """Just outside the guard: entry 0 of k (extent 2) lies in the selected half [0, 1/2), so no certificate and h's
    statement stays; executed with a shared readout and opposite seeds, the two reads cancel exactly."""
    g = indexed_reads(0, 2)
    d = derive_for(g, ADAM)
    assert ("grad", "h") not in d.noncancelled and h_statement(d)
    total, (a, b) = read_parts(g, d, {"in": 6, "k": 2, "k_half": 1, "mid": 8, "out": 3}, ("part_a", "part_b"))
    assert bool(a.any()) and torch.equal(a, -b) and not bool(total.any())


# ----- exact fixed sums ------------------------------------------------------------------------------------------
def renormalised_mean(path: str | None) -> Graph:
    """y = W x on (k, j, mid), a gainless LayerNorm over mid, then ``path`` (None, a scalar "scale" or "add" of itself),
    averaged over mid, then an RMS norm over j whose eps (1e-40) is below the mean's rounding residue squared."""
    g = Graph()
    k, j, mid = g.dim("k", base_size=2), g.dim("j", base_size=3), g.dim("mid", width=1)
    y = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, j, mid), "W")
    z = g.norm(y, "z", gain=False, kind="layer", over=(mid,))
    if path == "scale":
        z = g.scale(z, Mono(), "c", base_factor=3.0)
    if path == "add":
        z = g.add(z, z, "zz")
    m = g.feature_reduce(z, (mid,), (k, j), "m", "mean", (-1,), False)
    g.loss(g.norm(m, "r", gain=False, kind="rms", over=(j,), eps=1e-40))
    return g


def renormalised_reads(g: Graph, d) -> tuple[float, float]:
    """Executed at width 1 under a unit loss seed: (max |loss input|, max |y's gradient|)."""
    (out,), recorded = run(g, d, {"in": 6, "mid": 8, "k": 2, "j": 3}, seed=1)
    gy, = torch.autograd.grad((out * torch.randn_like(out)).sum(), (recorded["W"][0],))
    return float(out.detach().abs().max()), float(gy.abs().max())


def test_a_direct_mean_of_centred_entries_states_its_exact_read():
    """Guard passed and stated: read directly, the mean is a structural zero under `exact fixed sum`, which names the
    executed residue a tiny-eps normaliser makes full-size (here it does: a unit output, y's gradient O(1))."""
    g = renormalised_mean(None)
    d = derive_for(g, ADAM, INIT)
    assert "W" in loss_ignored(g) and not d.params["W"].param.trainable
    assert any(s.name == FIXED_SUM for s in d.stated)
    value, gradient = renormalised_reads(g, d)
    assert value > 0.5 and gradient > 1e-3


@pytest.mark.xfail(strict=True, reason="the ZeroSum passed through a scalar Scale or a same-dims Add makes W loss-"
                                       "invariant (unstepped) with no statement: `exact fixed sum` is stated only "
                                       "where the reduction reads the norm directly (`fixed_values`), yet executed "
                                       "the residue, renormalised, makes the loss read W at O(1)")
@pytest.mark.parametrize("path", ["scale", "add"])
def test_a_mean_of_centred_entries_through_a_scalar_path_states_its_exact_read(path):
    g = renormalised_mean(path)
    d = derive_for(g, ADAM, INIT)
    value, gradient = renormalised_reads(g, d)
    assert value > 0.5 and gradient > 1e-3                      # executed: the loss reads W
    assert "W" in loss_ignored(g) and not d.params["W"].param.trainable
    assert any(s.name == FIXED_SUM for s in d.stated)


def centred_columns(axes: tuple[int, ...]) -> Graph:
    """y = W x on (k, j, mid) (k, j fixed), a gainless LayerNorm over the executed axes ``axes`` of its rank-5 layout
    (batch, position, k, j, mid), averaged over k into the loss."""
    g = Graph()
    k, j, mid = g.dim("k", base_size=2), g.dim("j", base_size=3), g.dim("mid", width=1)
    y = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, j, mid), "W")
    extents = tuple(y.physical_layout[a] for a in axes)
    z = g.norm(y, "z", gain=False, kind="layer", over=Reduction.of(g, extents, "z", executed=(axes, 5)))
    g.loss(g.feature_reduce(z, (k,), (j, mid), "m", "mean", (2,), False))
    return g


@pytest.mark.parametrize("axes, zero", [((2,), True), ((2, 3), False), ((3,), False)])
def test_explicit_non_trailing_centring_is_read_where_executed(axes, zero):
    """An explicit LayerNorm axis that is not trailing (k): the mean over k, reduced by a positive axis, is a
    structural zero iff the centring covers k only among the reduced axes; executed it is 0 to rounding exactly then
    (with every parameter generic)."""
    g = centred_columns(axes)
    m = g.tensors["m"]
    assert primitives.of(m.producer).forward_zero(m.producer, [False], None) is zero
    assert ("W" in loss_ignored(g)) is zero
    d = derive_for(g, ADAM, INIT)
    (out,), recorded = run(g, d, {"in": 6, "mid": 8, "k": 2, "j": 3}, width=2)
    ratio = float(out.detach().abs().max() / recorded["z"][0].detach().abs().max())
    assert (ratio < 1e-12) is zero and (ratio > 1e-3) is not zero


def split_centred(reduced: str) -> Graph:
    """y = W x on (f,), a gainless LayerNorm over f, regrouped f -> (f1, f2), averaged over ``reduced``: "f2" (part of
    the centred axis) or "both" (all of it)."""
    g = Graph()
    f, f1, f2 = g.dim("f", width=1), g.dim("f1", base_size=2), g.dim("f2", width=1)
    z = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), f, "W"), "z", gain=False, kind="layer")
    r = g.reshape(z, (f1, f2), "r")
    over, axes, out = ((f2,), (-1,), (f1,)) if reduced == "f2" else ((f1, f2), (-2, -1), ())
    g.loss(g.feature_reduce(r, over, out, "m", "mean", axes, False))
    return g


def test_fixed_sum_control_part_of_a_regrouped_centred_axis_is_not_zero():
    """Just outside the guard: the reduction reads a regroup of the norm (no fixed sum of the reshape) over half the
    centred axis: neither zero nor ignored, and executed both the mean and y's gradient are full-size."""
    g = split_centred("f2")
    m = g.tensors["m"]
    assert not primitives.of(m.producer).forward_zero(m.producer, [False], None)
    assert "W" not in loss_ignored(g)
    d = derive_for(g, ADAM, INIT)
    assert d.params["W"].param.trainable
    (out,), recorded = run(g, d, {"in": 6, "f": 8, "f1": 2, "f2": 4}, width=2)
    gy, gz = torch.autograd.grad((out * torch.randn_like(out)).sum(), (recorded["W"][0], recorded["z"][0]))
    assert float(out.detach().abs().max() / recorded["z"][0].detach().abs().max()) > 1e-2
    assert float(gy.abs().max() / gz.abs().max()) > 1e-2


def sinkhorn_sum(axis: int, eps: float) -> Graph:
    """Sinkhorn(W x) over fixed (r, c), summed over the executed ``axis`` into the loss."""
    g = Graph()
    r, c = g.dim("r", base_size=3), g.dim("c", base_size=3)
    s = g.sinkhorn(g.linear(g.input("x", g.dim("in"), encoding="dense"), (r, c), "W"), r, c, "s", iters=3, eps=eps)
    over, out = ((r,), (c,)) if axis == -2 else ((c,), (r,))
    g.loss(g.feature_reduce(s, over, out, "m", "sum", (axis,), False))
    return g


@pytest.mark.parametrize("axis, eps, ignored", [(-2, 0.0, True), (-1, 0.0, False), (-2, 1e-2, False)])
def test_sinkhorn_column_sums_are_read_fixed_only_where_executed(axis, eps, ignored):
    """A column sum of an eps = 0 Sinkhorn is exactly 1: W ignored, executed its spread over inputs and its
    gradient vanish to rounding; a row sum, or eps > 0 (the control just outside the guard), varies: W read."""
    g = sinkhorn_sum(axis, eps)
    assert ("W" in loss_ignored(g)) is ignored
    d = derive_for(g, ADAM, INIT)
    assert d.params["W"].param.trainable is not ignored
    (out,), recorded = run(g, d, {"in": 6, "r": 3, "c": 3})
    gy, = torch.autograd.grad((out * torch.randn_like(out)).sum(), (recorded["W"][0],))
    spread = float(out.detach().max() - out.detach().min())
    assert (spread < 1e-12) is ignored and (spread > 1e-6) is not ignored
    assert (float(gy.abs().max()) < 1e-12) is ignored and (float(gy.abs().max()) > 1e-8) is not ignored
