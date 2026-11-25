"""`entrywise_cones`: each cone exit's order composed exactly from the primitives' `jet` rules (blind wave 7, N1), the
max kept and stated where no rule derives it; `jets` and the activations' stated Taylor coefficients."""
import math
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, derive_for, entrywise_cones, trace
from tensor_engine.activations import ACTIVATIONS, resolve
from tests.test_eps_cancelling_paths import traced

C = 2.0 ** 53       # u + C rounds u away in float64: an exact order must not read the executed floats


class Scalar(nn.Module):
    """One linear head u = W x and a loss sum(f(u)): u's cone is f's ops."""

    def __init__(self, width, f):
        super().__init__()
        self.f = f
        self.head = nn.Linear(16, width)

    def forward(self, x):
        return self.f(self.head(x)).sum(-1)


def cones_of(f):
    graph = trace(lambda width: Scalar(width, f), lambda model: (torch.randn(8, 16),), None, {"x": "BF"},
                  axes={"width": (32, 64)}).graph
    return graph, entrywise_cones.cones(graph)


@pytest.mark.parametrize("loss, orders", [("exp(u) - u", [1]), ("u - tanh(u)", [2]),
                                          ("1 + u - m ** 2 - exp(u)", [1, 1]), ("exp(u)", []), ("u ** 2", [1]),
                                          ("u * u.detach() + u ** 3", [1])])
def test_a_cone_reads_each_exits_order_where_two_paths_meet(loss, orders):
    """u ** 2 traces as u * u: two paths, order 1 (as the product's own rule reads); exp(u) is one path, no cone; a
    detached factor's path carries no pullback, so u * u.detach() + u^3 reads u + 3 u^2, not 3 u^2."""
    found, undetermined = entrywise_cones.cones(traced(loss).graph)
    assert sorted(k for c in found.values() for k in c.orders.values()) == orders and undetermined == ()


@pytest.mark.parametrize("f, order", [(lambda u: u * (((u + C) + 1) - C), 0),        # (u + 1) u exactly: 1 + 2u
                                      (lambda u: u * u.detach() + u * u * u, 1)])
def test_orders_compose_the_exact_pullback(f, order):
    _, (found, undetermined) = cones_of(f)
    assert undetermined == () and [k for c in found.values() for k in c.orders.values()] == [order]


def test_a_cone_no_rule_expands_keeps_the_max_and_is_stated():
    graph, (found, undetermined) = cones_of(lambda u: torch.relu(u) - u)       # relu states no expansion at 0
    assert found == {} and [t.name for t in undetermined] == ["head.bias"]
    (statement,) = [s for s in derive_for(graph, ADAM).stated if s.name == entrywise_cones.UNCANCELLED_PATHS.name]
    assert "head.bias" in statement.statement


@pytest.mark.parametrize("f, orders", [(lambda u: F.gelu(u) - u, [0]), (lambda u: 2 * F.gelu(u) - u, None)])
def test_a_rational_prefix_derives_orders_within_its_degree_only(f, orders):
    """gelu' = 1/2 + sqrt(2/pi) u + ...: its stated prefix fixes gelu(u) - u's pullback -1/2 (order 0), not
    2 gelu(u) - u's, whose first nonzero coefficient is irrational (not derived: the max is kept)."""
    _, (found, undetermined) = cones_of(f)
    assert [list(c.orders.values()) for c in found.values()] == ([] if orders is None else [orders])
    assert len(undetermined) == (orders is None)


class Scaled(nn.Module):
    """u = n^-1/2 v, then u - tanh(u): the growing scale bounds v's cone, so u's own cone is read (order 2)."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.head = nn.Linear(16, width)

    def forward(self, x):
        u = self.width ** -0.5 * self.head(x)
        return (u - torch.tanh(u)).sum(-1)


def test_a_growing_scale_bounds_the_cone_and_the_order_downstream_is_read():
    graph = trace(Scaled, lambda model: (torch.randn(8, 16),), None, {"x": "BF"}, axes={"width": (32, 64)}).graph
    found, undetermined = entrywise_cones.cones(graph)
    assert undetermined == () and [(u.producer.kind, list(c.orders.values())) for u, c in found.items()] == [
        ("scale", [2])]


@pytest.mark.parametrize("fn", [fn for fn, a in ACTIVATIONS.items() if a.taylor is not None])
def test_stated_taylor_coefficients_match_the_executed_function(fn):
    """Each stated coefficient is the executed function's k-th derivative at 0 over k! (float64 autograd)."""
    coefficients = ACTIVATIONS[fn].taylor
    assert all(isinstance(c, Fraction) for c in coefficients)
    x = torch.zeros((), dtype=torch.float64, requires_grad=True)
    y = resolve(ACTIVATIONS[fn].torch)(x)
    for k, c in enumerate(coefficients):
        assert y.item() / math.factorial(k) == pytest.approx(float(c), abs=1e-9), (fn, k)
        (y,) = torch.autograd.grad(y, x, create_graph=True) if y.requires_grad else (torch.zeros(()),)
