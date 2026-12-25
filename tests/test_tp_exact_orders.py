"""The limit decides no order by a quantity's size alone: a small quantity keeps its own order, or is an unknown part.
The zeros it does read from floats (a sum within `ROUNDING` of the terms it adds, a recomputed value's change within
`MOVED_TOL`) are stated where they decide (`program.ROUNDING_READ_AS_ZERO`)."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, torch_ops
from tensor_engine.errors import LimitRefusal
from tensor_engine.tp import MOVED_TOL
from tensor_engine.tp.compare import UNRESOLVED, ZERO_TOL, row_refusals, tp_orders
from tensor_engine.tp.gaussian import GaussianMatrix, _Basis
from tensor_engine.tp.program import ROUNDING_READ_AS_ZERO, LimitModel, Trace, undeclared
from tensor_engine.tp.series import Saturated, Series, smooth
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


def test_a_tiny_leaf_remainder_is_not_hidden_by_a_larger_one():
    """Leaves z, z + 1e-4 a, z + 1e-13 b: the Z-dot regression basis holds all three directions, whatever the ratio of
    their parts outside the span (`GaussianMatrix._outside_regressors` scales each remainder to unit RMS)."""
    gen = torch.Generator().manual_seed(3)
    matrix = GaussianMatrix("W", N, N, 1.0, gen)
    z, a, b = (torch.randn(N, 1, generator=gen, dtype=torch.float64) for _ in range(3))
    reg = _Basis(N, torch.float64, zero_odd=False)
    matrix._regressors(reg, torch.cat([z, z + 1e-4 * a, z + 1e-13 * b], dim=1), None)
    assert reg.size == 3
    _, _, outside, _ = reg.outside(b, None)
    assert float(outside) < 1e-2        # b is in the span, to the 1e-3 its float sum with z keeps of it


def test_a_small_pulled_order_is_an_unknown_part_not_a_decided_zero():
    """A VJP 5e-11 of its cotangent, with no cancellation, is not rounding of an exact zero: the gradient holds its
    order as an unknown part (`Series.undetermined`), which its readers refuse."""
    g = Series.of(torch.ones(4, 8, dtype=torch.float64))
    node = Node(Series.of(torch.ones(4, 8, dtype=torch.float64)), ("B", "P"), (4, 8), "x")
    node.accept(Pull([(g.map(lambda c: 5e-11 * c), _scale(g))]))
    assert node.grad is not None and node.grad.undetermined and node.grad.floor.order == 0


def test_a_sum_read_as_an_exact_cancellation_is_recorded():
    """Within `ROUNDING` of the terms it adds a sum is read as exactly zero, and the tape says where (`Trace.stated`)."""
    tape = Tape(Layout(Graph(), {}, 1))
    sizes = torch.ones(2, dtype=torch.float64)
    assert tape._cancelled("w", torch.tensor([1e-3, 1.0], dtype=torch.float64), sizes).tolist() == [1e-3, 1.0]
    assert tape.cancelled == set()
    assert tape._cancelled("w", torch.tensor([1e-17, 1.0], dtype=torch.float64), sizes).tolist() == [0.0, 1.0]
    assert tape.cancelled == {"w"}


def test_a_pulled_order_above_rounding_is_kept():
    g = Series.of(torch.ones(4, 8, dtype=torch.float64))
    node = Node(Series.of(torch.ones(4, 8, dtype=torch.float64)), ("B", "P"), (4, 8), "x")
    node.accept(Pull([(g.map(lambda c: 1e-6 * c), _scale(g))]))
    assert node.grad.lead == 0 and node.grad.floor is None


def _activation(fn, order, shape=(4, 1, 8), value=None):
    """(A limit model's smooth map of the activation ``fn`` at the input ``value`` (default 2 r^order), its input, its
    tape)."""
    graph = Graph()
    d = graph.dim("d")
    op = graph.act(graph.input("x", d, encoding="dense"), fn, "y").producer
    limit = LimitModel.__new__(LimitModel)
    limit.tape, limit.stated = Tape(Layout(graph, {"d": shape[-1]}, 1)), []
    axes = ("B", "P", d)
    x = Node(Series.of(torch.full(shape, 2.0, dtype=torch.float64), order) if value is None else value, axes, shape, "x")
    return limit.smooth(lambda a: torch_ops.act(a, fn), op, x, axes, "y"), x, limit.tape


def test_a_bounded_activation_of_a_growing_input_saturates_whatever_a_probe_would_see():
    """relu6 is linear on [0, 6]: a random probe of a small tensor reads it as homogeneous; its declaration does not."""
    with pytest.raises(Saturated):
        _activation("relu6", Fraction(1, 2))


def test_a_homogeneous_activation_expands_at_its_inputs_order():
    value = _activation("relu", Fraction(1, 2))[0].value
    assert value.lead == Fraction(1, 2) and value.floor is None
    torch.testing.assert_close(value.coef(Fraction(1, 2)), torch.full((4, 1, 8), 2.0, dtype=torch.float64))


def _step(a):
    return (a > 0).to(a.dtype)


@pytest.mark.parametrize("fn, k, floor", [(_step, -1, Fraction(-1, 4)), (torch.relu, 0, Fraction(-3, 4)),
                                          (lambda a: torch.relu(a) ** 2, 1, Fraction(-5, 4))])
def test_a_kinked_maps_remainder_is_its_unknown_part(fn, k, floor):
    """A map with k derivatives continuous across its kink, at a + r^-1/2 b with a density at the kink: the expansion's
    remainder has RMS r^-(k + 3/2) / 2 (its mean is lower), which the floor states, no lower."""
    torch.manual_seed(0)
    a, b = torch.randn(2, 400_000, dtype=torch.float64)
    series = smooth(fn, [Series.of(a) + Series.of(b, Fraction(-1, 2))], [None], smoothness=[k])
    assert series.floor.order == floor
    widths = (1e2, 1e6)
    rms = [(fn(a + b / math.sqrt(r)) - sum(t.coef * r ** float(e) for e, t in series.terms.items() if e > floor))
           .pow(2).mean().sqrt().item() for r in widths]
    slope = math.log(rms[1] / rms[0]) / math.log(widths[1] / widths[0])
    assert abs(slope - float(floor)) < 0.03, slope


@pytest.mark.parametrize("fn, value, gradient", [("relu", Fraction(-3, 4), Fraction(-1, 4)),
                                                 ("tanh", Fraction(-3, 2), Fraction(-3, 2))])
def test_an_activation_with_a_derivative_jump_is_expanded_as_continuous_no_more(fn, value, gradient):
    """The limit reads `Primitive.kinked`: relu's value is decided above r^-3/4 and its gradient above r^-1/4 only; a
    smooth activation keeps the Taylor floor of the kept window."""
    torch.manual_seed(0)
    shape = (4, 1, 8)
    x = Series.of(torch.randn(shape, dtype=torch.float64)) + Series.of(torch.randn(shape, dtype=torch.float64),
                                                                       Fraction(-1, 2))
    out, node, tape = _activation(fn, 0, shape, x)
    assert out.value.floor.order == value
    tape.backward([(out, Series.of(torch.ones(shape, dtype=torch.float64)))])
    assert node.cotangent().lead == 0 and node.cotangent().floor.order == gradient


def test_an_undeclared_map_is_expanded_only_at_order_zero():
    """A map with no declared homogeneity or smoothness at 0 (a parameter map) is refused off order 0, not probed."""
    axes, shape = ("B", "P"), (4, 8)
    undeclared(Node(Series.of(torch.ones(shape, dtype=torch.float64)), axes, shape, "w"), "map")
    with pytest.raises(LimitRefusal, match="declares neither"):
        undeclared(Node(Series.of(torch.ones(shape, dtype=torch.float64), Fraction(-1, 2)), axes, shape, "w"), "map")


@pytest.mark.parametrize("share, decided", [(MOVED_TOL / 10, True), (math.sqrt(MOVED_TOL * ZERO_TOL), False),
                                             (ZERO_TOL * 10, True)])
def test_a_change_between_rounding_and_the_conditioning_noise_is_undecided(share, decided):
    """A change is exactly zero only within float64 forward rounding of its tensor, and that reading is stated; up to
    the conditioning's noise it keeps its order and its row reads a refusal; above, it is a decided change."""
    value = torch.ones(4, 8, dtype=torch.float64)
    trace = Trace(values=[{("h", 0): Series.of(value)}, {("h", 0): Series.of(value * (1 + share))}])
    (_, _, _, order, _), = [row for row in tp_orders(trace, 1) if row[0] == "delta"]
    assert order == (None if share < MOVED_TOL else 0)
    assert trace.stated == ([("h (change 1)", ROUNDING_READ_AS_ZERO)] if share < MOVED_TOL else [])
    assert row_refusals(trace, {}, 1).get(("delta", "h", 1), frozenset()) == (frozenset() if decided else {UNRESOLVED})
