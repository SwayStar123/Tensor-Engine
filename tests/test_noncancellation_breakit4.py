"""Fourth adversarial round on `noncancellation._disjoint_support`: `Reshape.read_region` against `Reshape.run`, each
attempt executed through `GraphModel` in float64. A `physical_index` region is keyed from the end of the recorded
layout, but `run` selects that axis of the executed tensor counted from its start: on a tensor executed without the
layout's position axis (as `GraphModel` runs a position-less input; the frontend's own graphs execute such tensors,
e.g. `diffusers_unet`'s ``temb``) a nonnegative position names another axis."""
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_model import GraphModel, Shape
from tests.test_noncancellation_breakit import h_statement

FIRST = (F(0), F(1, 2))
BASE = {"in": 6, "k": 2, "mid": 2, "k_half": 1, "out": 3}


def indexed(position: int, index: int) -> Graph:
    """h = W x on (k, mid), both of exact extent 2: read by a select of k's first half and by entry ``index`` of the
    executed axis ``position`` (`physical_index`, as the frontend records an unbind), through one shared readout."""
    g = Graph()
    k, mid = g.dim("k", base_size=2), g.dim("mid", base_size=2)
    h = g.linear(g.input("x", g.dim("in", width=1), encoding="dense"), (k, mid), "h")
    a = g.reshape(g.slice(h, (g.dim("k_half", base_size=1), mid), "part_a", select={0: FIRST}), (mid,), "flat_a")
    b = g.slice(h, (mid,), "part_b")
    b.producer.attrs["physical_index"] = (position, index)
    out = g.dim("out")
    g.loss(g.linear(a, out, "y_a"))
    g.loss(g.linear(b, out, "y_b", shared="y_a"))
    return g


def parts(g: Graph, d, x_shape: tuple) -> tuple[torch.Tensor, torch.Tensor]:
    """The two reads' executed contributions to h's gradient at init, ``x`` of ``x_shape``."""
    torch.manual_seed(0)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE, {"width": 1}, {})).double()
    (y_a, y_b), recorded = model(None, record=True, retain_grad=True,
                                 inputs={"x": torch.randn(*x_shape, dtype=torch.double)})
    ((y_a * torch.randn_like(y_a)).sum() + (y_b * torch.randn_like(y_b)).sum()).backward(retain_graph=True)
    h = recorded["h"][0]
    a, b = (torch.autograd.grad(recorded[n][0], h, recorded[n][0].grad, retain_graph=True)[0]
            for n in ("part_a", "part_b"))
    assert bool(a.any()) and bool(b.any())
    return a, b


def test_a_nonnegative_index_on_a_position_less_tensor_is_disjoint_or_refused():
    """Break-it regression: position 2 was keyed k's entry 1 against the recorded layout, but `run` selects axis 2 of
    an executed tensor lacking the position axis (mid): the reads met while certified. Now refused: by the certificate,
    and by execution, which runs a nonnegative recorded axis at the recorded rank only (`executed_axes.at_layout`)."""
    g = indexed(2, 1)
    d = derive_for(g, ADAM)
    assert ("grad", "h") not in d.noncancelled
    with pytest.raises(ValueError, match="count from the start of the recorded rank-4 layout"):
        parts(g, d, (3, 6))                       # executed h: (batch, k, mid)


@pytest.mark.parametrize("position, x_shape", [(-2, (3, 5, 6)), (-2, (3, 6))])
def test_an_index_keyed_from_the_end_is_disjoint_executed(position, x_shape):
    """Guard passed and sound: keyed from the end, at either executed rank."""
    g = indexed(position, 1)
    d = derive_for(g, ADAM)
    assert ("grad", "h") in d.noncancelled
    a, b = parts(g, d, x_shape)
    assert not bool((a * b).any())


@pytest.mark.parametrize("x_shape", [(3, 5, 6), (3, 6)])
def test_support_control_an_index_inside_the_selected_half_stays_stated(x_shape):
    """Just outside the guard: entry 0 of k lies in the selected half, so no certificate and h's statement stays;
    executed the reads meet."""
    g = indexed(-2, 0)
    d = derive_for(g, ADAM)
    assert ("grad", "h") not in d.noncancelled and h_statement(d)
    a, b = parts(g, d, x_shape)
    assert bool((a * b).any())


def odd_halves(k_size: int) -> Graph:
    """h = W x on (k, mid), k of odd exact extent: read by selects of k's halves [0, 1/2) and [1/2, 1), whose bound
    k_size / 2 rounds half to even."""
    g = Graph()
    k, mid = g.dim("k", base_size=k_size), g.dim("mid", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, mid), "h")
    first = round(F(k_size, 2))
    for side, kept, rows in (("a", FIRST, first), ("b", (F(1, 2), F(1)), k_size - first)):
        part = g.slice(h, (g.dim(f"k_{side}", base_size=rows), mid), f"part_{side}", select={0: kept})
        g.loss(g.linear(part, g.dim(f"out_{side}"), f"y_{side}"))
    return g


@pytest.mark.parametrize("k_size", [3, 5])
@pytest.mark.parametrize("width", [1, 3])
def test_halves_of_an_odd_axis_round_alike_in_certification_and_execution(k_size, width):
    """Guard passed and sound: at an exact .5 bound both reads round the one stored Fraction half to even."""
    g = odd_halves(k_size)
    d = derive_for(g, ADAM)
    assert ("grad", "h") in d.noncancelled
    first = round(F(k_size, 2))
    torch.manual_seed(width)
    base = {"in": 6, "k": k_size, "mid": 4, "k_a": first, "k_b": k_size - first, "out_a": 3, "out_b": 3}
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(base, {"width": width}, {})).double()
    (y_a, y_b), recorded = model(None, record=True, retain_grad=True,
                                 inputs={"x": torch.randn(2, 5, 6, dtype=torch.double)})
    ((y_a * torch.randn_like(y_a)).sum() + (y_b * torch.randn_like(y_b)).sum()).backward(retain_graph=True)
    h = recorded["h"][0]
    a, b = (torch.autograd.grad(recorded[n][0], h, recorded[n][0].grad, retain_graph=True)[0]
            for n in ("part_a", "part_b"))
    assert bool(a[..., :first, :].any()) and not bool(a[..., first:, :].any())
    assert bool(b[..., first:, :].any()) and not bool(b[..., :first, :].any())
