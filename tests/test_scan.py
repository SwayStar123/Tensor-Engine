"""Prefix scans (`primitives.scan`): the rules against the executed cumsum / cumprod, the builder's refusals."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import Graph, Mono, rules, solve
from tensor_engine.assumptions import GradientScale
from tensor_engine.claims.positivity import attains
from tensor_engine.graph import SUMMED, Dim
from tensor_engine.errors import DerivationError
from tensor_engine.primitives import of
from tensor_engine.primitives.scan import PREFIX_PRODUCT_ROWS
from tensor_engine.rules import Assumptions
from tests import bands

SCALES = (8, 32, 128)       # N: the input's entries have size N^e
EXTENT = 4                  # the scanned positions (fixed)
SEED_SETS = 16              # independent draws of every measured slope: its band is read from their spread
E = Fraction(-1, 2)
T = Mono.of(seq=1)


class _Context:
    def __init__(self):
        self.reads, self.required = [], []

    def factor(self, op):
        raise AssertionError("a scan has no multiplier")

    def regime(self, input_index, what, saturates, gain):
        self.reads.append((input_index, what, saturates))

    def require_le(self, expr, bound, why):
        self.required.append((expr, bound))


def _slope(measure):
    return float(np.polyfit(np.log(SCALES), np.log([measure(n) for n in SCALES]), 1)[0])


def _slopes(measure):
    """One slope per seed set of ``measure(n, seed_set)``."""
    return np.array([_slope(lambda n: measure(n, seed_set)) for seed_set in range(SEED_SETS)])


def _agree(slopes, expected, tests):
    assert abs(slopes.mean() - float(expected)) <= bands.mean(slopes, tests)


def _rms(x):
    return x.square().mean().sqrt().item()


def _prefix(fn):
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    op = graph.scan(x, "prefix", fn, 1).producer
    return op


def _run(op, x):
    return of(op).run(op, [x], None, None)


def _entries(n, e=E, seed_set=0):
    generator = torch.Generator().manual_seed(n + 10_000 * seed_set)
    return torch.randn(4096, EXTENT, 4, generator=generator) * n ** float(e)


def test_fixed_prefix_sum_rules():
    """Over a fixed extent the forward, change and gradient of a prefix sum follow their inputs' exponents."""
    op = _prefix("sum")
    assert rules.summed_dims(op) == (Dim(SUMMED, Mono()),)
    x = Mono.of(seq=E)
    assert rules.forward(op, [x], None, _Context()) == [x]
    assert rules.delta(op, [Mono()], [x], None, _Context()) == [x]
    for scale in GradientScale:
        assert rules.backward(op, [Mono()], x, None, None, replace(Assumptions(), gradient_scale=scale)) == [x]

    def gradient(n, seed_set):
        inputs = torch.randn(4096, EXTENT, 4, requires_grad=True)
        return _rms(torch.autograd.grad(_run(op, inputs), inputs, _entries(n, seed_set=seed_set))[0])

    for measure in (lambda n, seed_set: _rms(_run(op, _entries(n, seed_set=seed_set))), gradient):
        _agree(_slopes(measure), E, tests=2)


def test_fixed_prefix_product_rows():
    """Factors of size N^e, independent: row q of their prefix product has size N^((q+1)e). Row 0 attains the rule's
    forward N^e, every later row is below it for e < 0: an upper bound (attained for Theta(1) factors), so the
    forward is not classified as attained and the per-row reading is stated. The input is read against an O(1)
    reference."""
    op = _prefix("prod")
    for e in (E, Fraction(-1, 4)):
        ctx = _Context()
        (forward,) = rules.forward(op, [Mono.of(seq=e)], None, ctx)
        assert ctx.reads == [(0, "input", True)] and ctx.required == [(Mono.of(seq=e), Mono())]
        # Every row reads the same seeded prefix product.
        rms = {}
        for seed_set in range(SEED_SETS):
            for n in SCALES:
                out = _run(op, _entries(n, e, seed_set))
                rms[n, seed_set] = [_rms(out[:, q]) for q in range(EXTENT)]
        rows = [_slopes(lambda n, seed_set: rms[n, seed_set][q]) for q in range(EXTENT)]
        for q, slopes in enumerate(rows):
            _agree(slopes, (q + 1) * e, tests=2 * (EXTENT + 1))
        _agree(rows[0], forward.get("seq"), tests=2 * (EXTENT + 1))
    total = _prefix("sum")
    assert PREFIX_PRODUCT_ROWS in of(op).stated(op) and PREFIX_PRODUCT_ROWS not in of(total).stated(total)
    assert attains("scan", "forward", "passthrough", 0, "prod: x0")[0] == "upper_only"


def test_prefix_sum_map_is_well_conditioned():
    """The fixed prefix-sum map C (lower-triangular ones) has singular values in [1/2, K] (C^-1 = I - shift has norm at
    most 2): the reason its forward, change and gradient attain their inputs' scale (`positivity.ATTAINS`)."""
    op = _prefix("sum")
    for extent in (2, 8, 64):
        identity = torch.eye(extent, dtype=torch.float64)[None, :, :]
        singular = torch.linalg.svdvals(_run(op, identity)[0])
        assert singular.min() >= 0.5 and singular.max() <= extent
    for direction, role in (("forward", "sum: x0"), ("delta", "sum: dx0"), ("backward", "sum: in0: g")):
        assert attains("scan", direction, "passthrough", 0, role)[0] == "exact"

    graph = Graph()
    d, a = graph.dim("repeated", base_size=3), graph.dim("unique", base_size=2)
    x = graph.input("x", (d, d, a), encoding="dense")
    x.layout = ("batch", graph.counts.seq, d, a, d)
    y = graph.scan(x, "repeated_prefix", "sum", 2)
    got = _run(y.producer, torch.ones(1, 1, 3, 2, 3))
    torch.testing.assert_close(got[0, 0, :, 0, 0], torch.tensor([1., 2., 3.]))
    assert rules.summed_links(y.producer) == () and rules.summed_dims(y.producer) == (d,)
    solve.resolve_assumptions(graph, Assumptions(init_coherent=((y, (d.name,)),)))


def _graph(seq=Mono()):
    graph = Graph(seq=seq, positions=seq)
    width = graph.dim("width", width=1)
    return graph, width, graph.input("x", graph.dim("in"), encoding="dense")


@pytest.mark.parametrize(("seq", "fn", "axis", "error", "match"), [
    (Mono(), "sum", 2, DerivationError, "prefix: cumsum along the growing feature dim width: a readout's own init map"),
    (Mono(), "prod", 2, DerivationError, "prefix: cumprod along the growing feature dim width: a product of a growing "
                                         "number"),
    (T, "sum", 1, DerivationError, r"prefix: cumsum along positions growing like seq: its rows are maximally "
                                   r"correlated \(rows q and q' share min\(q, q'\) \+ 1 entries\)"),
    (T, "prod", 1, DerivationError, "prefix: cumprod along positions growing like seq: a product of a growing number"),
    (Mono(), "sum", 0, DerivationError, "prefix: scan along the batch axis mixes examples"),
    (Mono(), "sum", 3, ValueError, "prefix: scan axis 3 outside h's physical rank 3"),
], ids=["growing_width", "growing_width_product", "growing_positions", "growing_positions_product", "batch",
        "rank"])
def test_refused(seq, fn, axis, error, match):
    """The scanned axis's extent is read from the input's physical layout, never from the caller."""
    graph, width, x = _graph(seq)
    with pytest.raises(error, match=match):
        graph.scan(graph.linear(x, width, "h"), "prefix", fn, axis)


def test_without_a_layout_is_refused():
    graph, _, x = _graph()
    x.layout = None
    with pytest.raises(ValueError, match="prefix: scan of x without a verified physical layout"):
        graph.scan(x, "prefix", "sum", 1)


def test_fixed_axes_read_from_the_layout():
    """Positions (fixed) and a fixed feature dim beside the growing width: the feature dim's scan is position-wise."""
    graph, width, x = _graph()
    state = graph.dim("state")
    grid = graph.linear(x, (width, state), "grid")
    positions = graph.scan(grid, "positions", "sum", 1).producer
    features = graph.scan(grid, "state", "sum", -1).producer
    assert (positions.attrs["axis"], positions.attrs["over"]) == (1, None)
    assert (features.attrs["axis"], features.attrs["over"]) == (3, state)
