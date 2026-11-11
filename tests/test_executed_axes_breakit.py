"""Break-it round on `executed_axes`: certifications that read a recorded axis outside the resolver, against `GraphModel`
in float64 at the executed ranks it accepts (an input with or without its position axis). `onset.block_null` (stated
as `exact cancellation`) reads W's gradient as identically zero at init from the values' copies (`copy_flow`, from
`axis_links`) and the weights' fixed sum (`fixes_sums`); `FeatureReduce.axis_links` and `Reshape.axis_links` read a
nonnegative recorded axis on the recorded layout, so execution refuses it at another rank (`executed_axes.at_layout`),
and `mix_values` aligns weights and values from the end, refusing different leading axes."""
import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Propagation, derive_for
from tensor_engine.exponents import Mono
from tensor_engine.onset import loss_ignored, onset
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_model import GraphModel, Shape

INIT = Assumptions(gradient_scale="init", propagation=Propagation(default=None))
BASE = {"in": 6, "j": 3, "k": 3, "v": 4, "out": 2}
WITH, WITHOUT = (2, 3, 6), (2, 6)            # x with and without its position axis (of extent 3 = k's)


def copies_read(kind: str, axis: int) -> Graph:
    """Values t = expand(U x) on (j, k, v), copies along k, reduced to (k, v) over j at executed ``axis`` (``kind``:
    a feature mean, or entry 0 by `physical_index`); mixed over k by a gainless LayerNorm of W x."""
    g = Graph()
    j, k, v = g.dim("j", base_size=3), g.dim("k", base_size=3), g.dim("v", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    t = g.expand(g.linear(x, (j, v), "U"), (j, k, v), "t", new=(1,))
    if kind == "mean":
        values = g.feature_reduce(t, (j,), (k, v), "values", "mean", (axis,), False)
    else:
        values = g.slice(t, (k, v), "values")
        values.producer.attrs["physical_index"] = (axis, 0)
    g.loss(g.mix(g.norm(g.linear(x, (k,), "W"), "z", gain=False, kind="layer"), values, k, "m"))
    return g


def mixed_inputs(pairs: bool) -> Graph:
    """A gainless LayerNorm of W x over n mixing values that are copies along n of a second input p (``pairs``: per
    (query, key) pair of positions), read out by R."""
    g = Graph()
    n, v = g.dim("n", base_size=3), g.dim("v", width=1)
    weights = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), (n,), "W"), "z", gain=False, kind="layer")
    values = g.expand(g.input("p", (v,), encoding="dense"), (n, v), "values", new=(0,))
    mixed = g.mix(weights, values, n, "m", keys=Mono.of(keys=1) if pairs else None)
    g.loss(g.linear(mixed, g.dim("out"), "R"))
    return g


def gradient(g: Graph, inputs: dict) -> tuple[float, float]:
    """W's executed loss gradient at init and the loss input, as their largest entries."""
    d = derive_for(g, ADAM, INIT)
    torch.manual_seed(0)
    model = GraphModel(g, d, parameterize(d, ADAM),
                       Shape({**BASE, "n": 3}, {"width": 1}, {})).double()
    weight = model.params[model.key("W", 0)]
    (out,), _ = model(None, record=True, inputs={name: torch.randn(*shape, dtype=torch.double)
                                                 for name, shape in inputs.items()})
    gw, = torch.autograd.grad((out * torch.randn_like(out)).sum(), (weight,))
    return float(gw.abs().max()), float(out.detach().abs().max())


def assert_null_executed(g: Graph, inputs: dict):
    """The engine's reading: W's gradient identically zero at init (`block_null`, stated `exact cancellation`)."""
    assert "W" in onset(g).block_null and "W" not in loss_ignored(g)
    assert "exact cancellation" in {s.name for s in derive_for(g, ADAM, INIT).param_stated["W"]}
    gw, size = gradient(g, inputs)
    assert gw < 1e-12 and size < 1e-12, (gw, size)


@pytest.mark.parametrize("kind", ["mean", "index"])
@pytest.mark.parametrize("x", [WITH, WITHOUT])
def test_copies_reduced_from_the_end_are_null_executed(kind, x):
    """Guard passed and sound: reduced at axis -3 (j from the end at every rank) the values stay copies along k, and
    W's gradient is 0 to rounding with or without the position axis."""
    assert_null_executed(copies_read(kind, -3), {"x": x})


@pytest.mark.parametrize("kind", ["mean", "index"])
def test_copies_reduced_from_the_start_are_null_at_the_recorded_rank(kind):
    """At the recorded rank axis 2 is j: the same null, executed."""
    assert_null_executed(copies_read(kind, 2), {"x": WITH})


@pytest.mark.parametrize("kind", ["mean", "index"])
def test_copies_reduced_from_the_start_are_refused_position_less(kind):
    """Axis 2 names j on the recorded layout, which `axis_links` reads: execution at another rank (position-less, where
    it is k) is refused, so the stated null holds at every rank that runs."""
    g = copies_read(kind, 2)
    assert "W" in onset(g).block_null
    with pytest.raises(ValueError, match="count from the start of the recorded rank-5 layout"):
        gradient(g, {"x": WITHOUT})


@pytest.mark.parametrize("pairs", [False, True])
def test_mixed_inputs_at_one_leading_shape_are_null_executed(pairs):
    """Control: weights and values at the leading shape they are recorded at."""
    p = (2, 3, 3, 4) if pairs else (2, 3, 4)
    assert_null_executed(mixed_inputs(pairs), {"x": WITH, "p": p})


@pytest.mark.parametrize("pairs", [False, True])
def test_position_less_weights_mixing_positioned_values_are_refused(pairs):
    """Weights without the values' position axis: which of the values' leading axes the weights lack is not recorded,
    so `mix_values` (aligning feature axes from the end) refuses them rather than meet n with a position axis."""
    g = mixed_inputs(pairs)
    assert "W" in onset(g).block_null
    p = (2, 3, 3, 4) if pairs else (2, 3, 4)
    with pytest.raises(ValueError, match="hold different leading axes: not aligned"):
        gradient(g, {"x": WITHOUT, "p": p})


def test_a_sinkhorn_on_a_permuted_layout_fixes_its_executed_column_sums():
    """Control: an eps = 0 Sinkhorn of a physically permuted (r, c) normalises executed axis -2 (holding c); a mean over
    executed axis -2 reads it fixed (W loss-ignored): executed it is 1/3, W's gradient 0 (the permutation's order
    refuses any other rank)."""
    g = Graph()
    r, c = g.dim("r", base_size=3), g.dim("c", base_size=3)
    y = g.linear(g.input("x", g.dim("in"), encoding="dense"), (r, c), "W")
    s = g.sinkhorn(g.reshape(y, (r, c), "p", order=(0, 1, 3, 2)), r, c, "s", eps=0.0)
    g.loss(g.feature_reduce(s, (c,), (r,), "m", "mean", (-2,), False))
    assert "W" in loss_ignored(g)
    d = derive_for(g, ADAM, INIT)
    torch.manual_seed(0)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE | {"r": 3, "c": 3}, {"width": 1}, {})).double()
    weight = model.params[model.key("W", 0)].requires_grad_(True)
    (out,), _ = model(None, record=True, inputs={"x": torch.randn(*WITH, dtype=torch.double)})
    gw, = torch.autograd.grad((out * torch.randn_like(out)).sum(), (weight,))
    assert torch.allclose(out.detach(), torch.full_like(out, 1 / 3), atol=1e-12) and float(gw.abs().max()) < 1e-12
