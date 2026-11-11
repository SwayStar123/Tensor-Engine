"""Fifth adversarial round on `noncancellation._disjoint_support`: the region readers (`Reshape.read_region`,
`PositionReduce.read_region`) against their `run`, each attempt executed through `GraphModel` in float64. A table's
region keys its reduced axis from the end of the recorded layout, but `_tabled` maps ``reduce_axes[0] % x.dim()`` of
the executed tensor: on a tensor executed without the layout's position axis (`GraphModel` runs a position-less
input) a nonnegative axis names a feature axis and a negative one the batch axis."""
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_model import GraphModel, Shape

BASE = {"in": 6, "hidden": 2, "k": 2, "k_half": 1, "out_a": 3, "out_b": 3}


def tables(axis_b: int) -> Graph:
    """h = W x (hidden of exact extent 2) read by two fixed tables over the position axis, A as axis 1 (its first
    column), B as ``axis_b`` (its second column), each through its own readout."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", base_size=2), "h")
    for side, axis, table in (("a", 1, [[1, 0], [1, 0]]), ("b", axis_b, [[0, 1], [0, 1]])):
        rows = g.position_reduce(h, f"rows_{side}", (axis,), operation="table", table=table)
        g.loss(g.linear(rows, g.dim(f"out_{side}"), f"y_{side}"))
    return g


def permuted() -> Graph:
    """h = W x permuted to the layout (batch, k, position), read by a table over the position axis (first column) and
    by a select of the second half of its one feature dim, which `run` applies to the trailing (position) axis."""
    g = Graph()
    k = g.dim("k", base_size=2)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), k, "h0")
    p = g.reshape(h, (k,), "h", order=(0, 2, 1))
    a = g.position_reduce(p, "rows_a", (2,), operation="table", table=[[1, 0], [1, 0]])
    b = g.slice(p, (g.dim("k_half", base_size=1),), "rows_b", select={0: (F(1, 2), F(1))})
    g.loss(g.linear(a, g.dim("out_a"), "y_a"))
    g.loss(g.linear(b, g.dim("out_b"), "y_b"))
    return g


def meet(g: Graph, d, x_shape: tuple) -> bool:
    """Whether the two reads' executed contributions to h's gradient at init share an entry, ``x`` of ``x_shape``."""
    torch.manual_seed(0)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE, {"width": 1}, {})).double()
    (y_a, y_b), recorded = model(None, record=True, retain_grad=True,
                                 inputs={"x": torch.randn(*x_shape, dtype=torch.double)})
    ((y_a * torch.randn_like(y_a)).sum() + (y_b * torch.randn_like(y_b)).sum()).backward(retain_graph=True)
    h = recorded["h"][0]
    a, b = (torch.autograd.grad(recorded[n][0], h, recorded[n][0].grad, retain_graph=True)[0]
            for n in ("rows_a", "rows_b"))
    assert bool(a.any()) and bool(b.any())
    return bool((a * b).any())


@pytest.mark.xfail(strict=True, reason="PositionReduce.read_region keys reduce_axes against the recorded layout, but "
                   "_tabled maps reduce_axes[0] % x.dim() of the executed tensor: executed position-less (batch, "
                   "hidden), axis 1 maps hidden and axis -2 the batch, so the certified-disjoint reads meet")
def test_tables_on_a_position_less_tensor_are_disjoint_or_refused():
    g = tables(-2)
    d = derive_for(g, ADAM)
    assert ("grad", "h") not in d.noncancelled or not meet(g, d, (2, 6))


@pytest.mark.parametrize("axis_b, x_shape", [(-2, (2, 2, 6)), (1, (2, 6)), (1, (2, 2, 6))])
def test_tables_addressing_one_executed_axis_are_disjoint_executed(axis_b, x_shape):
    """Guard passed and sound: both tables map the same executed axis (the position axis, or both hidden)."""
    g = tables(axis_b)
    d = derive_for(g, ADAM)
    assert ("grad", "h") in d.noncancelled
    assert not meet(g, d, x_shape)


def test_a_select_and_a_table_behind_a_trailing_position_axis_are_disjoint_executed():
    """Guard passed and sound: with the position axis after the features the select's key from the end and `run`'s
    trailing axes both name the position axis, the table's too."""
    g = permuted()
    d = derive_for(g, ADAM)
    assert ("grad", "h") in d.noncancelled
    assert not meet(g, d, (3, 2, 6))
