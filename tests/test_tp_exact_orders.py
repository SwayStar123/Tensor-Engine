"""The limit decides no order by a float tolerance: a small quantity keeps its own order, or is an unknown part."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, torch_ops
from tensor_engine.errors import LimitRefusal
from tensor_engine.tp import MOVED_TOL
from tensor_engine.tp.compare import UNRESOLVED, ZERO_TOL, row_refusals, tp_orders
from tensor_engine.tp.gaussian import GaussianMatrix
from tensor_engine.tp.program import LimitModel, Trace, undeclared
from tensor_engine.tp.series import Saturated, Series
from tensor_engine.tp.tape import Layout, Node, Pull, Tape, _scale

N = 2048
BAND = 5 / math.sqrt(2 * N)      # five standard deviations of a mean square over N unit Gaussians


def _moment(a, b):
    return float((a * b).mean())


@pytest.mark.parametrize("c", [1e-3, 1e-6, 1e-9, 1e-11])
def test_a_small_change_of_a_column_keeps_its_fresh_gaussian_part(c):
    """W (x0 + c d) - W x0 = c W d at every c: along W x0 by d's regression on x0, and a fresh Gaussian of variance
    c^2 times d's residual moment (the Master Theorem's conditioning); in three steps, each given the earlier ones."""
    gen = torch.Generator().manual_seed(0)
    matrix = GaussianMatrix("W", N, N, 1.0, gen)
    x = [torch.randn(N, 1, generator=gen, dtype=torch.float64)]
    y = [matrix.apply(x[0], {})[0]]
    for _ in range(3):
        d = torch.randn(N, 1, generator=gen, dtype=torch.float64)
        basis = torch.cat([x[0]] + [b - a for a, b in zip(x, x[1:])], dim=1)
        leaves = torch.cat([y[0]] + [b - a for a, b in zip(y, y[1:])], dim=1)
        coefficients = torch.linalg.lstsq(basis, d).solution
        residual = _moment(d, d) - _moment(d, basis @ coefficients)
        x.append(x[-1] + c * d)
        y.append(matrix.apply(x[-1], {})[0])
        fresh = y[-1] - y[-2] - c * leaves @ coefficients
        assert _moment(fresh, fresh) / (c * c * residual) == pytest.approx(1, rel=BAND)
        assert abs(_moment(fresh, y[0])) <= BAND * c * math.sqrt(residual * _moment(y[0], y[0]))


@pytest.mark.parametrize("c", [1e-3, 1e-6, 1e-9])
def test_a_small_change_keeps_its_zdot_term(c):
    """W W^T y: Z-dot is y itself (E[d(W^T y) / d Z-hat^{W^T y}] = 1), so a change c e of y changes it by c e."""
    gen = torch.Generator().manual_seed(1)
    matrix = GaussianMatrix("W", N, N, 1.0, gen)
    y0, e = (torch.randn(N, 1, generator=gen, dtype=torch.float64) for _ in range(2))
    dots = []
    for y in (y0, y0 + c * e):
        u, parity = matrix.apply_t(y, {})
        dots.append(matrix.parts(u, parity).dot[0])
    torch.testing.assert_close(dots[1] - dots[0], c * e, rtol=0, atol=1e-3 * c)


def test_a_repeated_column_adds_no_direction():
    """An exact combination of applied columns is in the span: no fresh part, the basis unchanged."""
    gen = torch.Generator().manual_seed(2)
    matrix = GaussianMatrix("W", N, N, 1.0, gen)
    x = torch.randn(N, 2, generator=gen, dtype=torch.float64)
    y, _ = matrix.apply(x, {})
    matrix.apply_t(torch.randn(N, 1, generator=gen, dtype=torch.float64), {})    # no bitwise repeat lookup after this
    mixed, _ = matrix.apply(x @ torch.tensor([[0.3], [-1.7]], dtype=torch.float64), {})
    assert matrix.fwd.basis.size == 2
    torch.testing.assert_close(mixed, y @ torch.tensor([[0.3], [-1.7]], dtype=torch.float64), rtol=0, atol=1e-12)


def test_a_small_pulled_order_is_an_unknown_part_not_a_decided_zero():
    """A VJP 5e-11 of its cotangent, with no cancellation, is not rounding of an exact zero: the gradient holds its
    order as an unknown part (`Series.undetermined`), which its readers refuse."""
    g = Series.of(torch.ones(4, 8, dtype=torch.float64))
    node = Node(Series.of(torch.ones(4, 8, dtype=torch.float64)), ("B", "P"), (4, 8), "x")
    node.accept(Pull([(g.map(lambda c: 5e-11 * c), _scale(g))]))
    assert node.grad is not None and node.grad.undetermined and node.grad.floor.order == 0


def test_a_pulled_order_above_rounding_is_kept():
    g = Series.of(torch.ones(4, 8, dtype=torch.float64))
    node = Node(Series.of(torch.ones(4, 8, dtype=torch.float64)), ("B", "P"), (4, 8), "x")
    node.accept(Pull([(g.map(lambda c: 1e-6 * c), _scale(g))]))
    assert node.grad.lead == 0 and node.grad.floor is None


def _activation(fn, order, shape=(4, 1, 8)):
    """A limit model's smooth map of the activation ``fn`` at the input 2 r^order."""
    graph = Graph()
    d = graph.dim("d")
    op = graph.act(graph.input("x", d, encoding="dense"), fn, "y").producer
    limit = LimitModel.__new__(LimitModel)
    limit.tape, limit.stated = Tape(Layout(graph, {"d": shape[-1]}, 1)), []
    axes = ("B", "P", d)
    x = Node(Series.of(torch.full(shape, 2.0, dtype=torch.float64), order), axes, shape, "x")
    return limit.smooth(lambda a: torch_ops.act(a, fn), op, x, axes, "y")


def test_a_bounded_activation_of_a_growing_input_saturates_whatever_a_probe_would_see():
    """relu6 is linear on [0, 6]: a random probe of a small tensor reads it as homogeneous; its declaration does not."""
    with pytest.raises(Saturated):
        _activation("relu6", Fraction(1, 2))


def test_a_homogeneous_activation_expands_at_its_inputs_order():
    value = _activation("relu", Fraction(1, 2)).value
    assert value.lead == Fraction(1, 2) and value.floor is None
    torch.testing.assert_close(value.coef(Fraction(1, 2)), torch.full((4, 1, 8), 2.0, dtype=torch.float64))


def test_an_undeclared_map_is_expanded_only_at_order_zero():
    """A map with no declared homogeneity or smoothness at 0 (a parameter map) is refused off order 0, not probed."""
    axes, shape = ("B", "P"), (4, 8)
    undeclared(Node(Series.of(torch.ones(shape, dtype=torch.float64)), axes, shape, "w"), "map")
    with pytest.raises(LimitRefusal, match="declares neither"):
        undeclared(Node(Series.of(torch.ones(shape, dtype=torch.float64), Fraction(-1, 2)), axes, shape, "w"), "map")


@pytest.mark.parametrize("share, decided", [(MOVED_TOL / 10, True), (math.sqrt(MOVED_TOL * ZERO_TOL), False),
                                             (ZERO_TOL * 10, True)])
def test_a_change_between_rounding_and_the_conditioning_noise_is_undecided(share, decided):
    """A change is exactly zero only within float64 forward rounding of its tensor; up to the conditioning's noise it
    keeps its order and its row reads a refusal; above, it is a decided change."""
    value = torch.ones(4, 8, dtype=torch.float64)
    trace = Trace(values=[{("h", 0): Series.of(value)}, {("h", 0): Series.of(value * (1 + share))}])
    (_, _, _, order, _), = [row for row in tp_orders(trace, 1) if row[0] == "delta"]
    assert order == (None if share < MOVED_TOL else 0)
    assert row_refusals(trace, {}, 1).get(("delta", "h", 1), frozenset()) == (frozenset() if decided else {UNRESOLVED})
