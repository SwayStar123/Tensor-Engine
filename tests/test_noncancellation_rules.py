"""The per-primitive rules `noncancellation` reads, checked on the executed graph (`GraphModel`): every read region
(`Primitive.read_region`) bounds the backward contribution the op sends that input, and every matrix input
(`Primitive.matrix_input`) receives exactly the forward's scalar times W^T g. Every primitive declaring either rule has
a case here."""
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, noncancellation
from tensor_engine.claims import NONCANCEL_DISJOINT_SUPPORT
from tensor_engine.exponents import Mono
from tensor_engine.noncancellation import Certificate
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import Primitive
from tensor_engine.solve import gradient_attainment
from tensor_engine.torch_model import GraphModel, Shape

SUPPORT = Certificate("disjoint support", NONCANCEL_DISJOINT_SUPPORT)
FIRST, SECOND = (F(0), F(1, 2)), (F(1, 2), F(1))
POSITIONS = 4


def tables(first, second) -> Graph:
    """h = W x read by two fixed position tables (`PositionReduce` "table"), each through its own trained readout."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "h")
    for side, table in (("a", first), ("b", second)):
        rows = g.position_reduce(h, f"rows_{side}", (1,), operation="table", table=table)
        g.loss(g.linear(rows, g.dim(f"out_{side}"), f"y_{side}"))
    return g


def slices() -> Graph:
    """h read by two feature selections (halves) and by two unbinds of an axis of exact extent 2."""
    g = Graph()
    k, f = g.dim("k", base_size=2), g.dim("f", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, f), "h")
    for side, kept in (("a", FIRST), ("b", SECOND)):
        part = g.slice(h, (k, g.dim(f"half_{side}", width=1)), f"half_{side}", select={1: kept})
        g.loss(g.linear(part, g.dim(f"out_{side}"), f"y_{side}"))
    for index in (0, 1):
        entry = g.slice(h, (f,), f"entry_{index}")
        entry.producer.attrs["physical_index"] = (-2, index)
        g.loss(g.linear(entry, g.dim(f"out_{index}"), f"e_{index}"))
    return g


def matrices() -> Graph:
    """Plain, scaled two-sided, transposed (tied) and grouped (broadcast, then batched) uses of matrices."""
    g = Graph()
    hidden, group = g.dim("hidden", width=1), g.dim("group")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "h")
    pair = g.linear(h, (g.dim("rows"), g.dim("mid", width=1)), "pair", scale=Mono.of(width=-1))
    back = g.linear(g.linear(h, g.dim("up", width=1), "W"), hidden, "back", shared="W")
    members = g.grouped(g.grouped(back, group, g.dim("member", width=1), "spread"), group, g.dim("own", width=1),
                        "each")
    g.loss(g.linear(pair, g.dim("out_a"), "y_a"))
    g.loss(g.linear(members, g.dim("out_b"), "y_b"))
    return g


SIZES = {"in": 6, "hidden": 4, "k": 2, "f": 4, "half_a": 2, "half_b": 2, "rows": 2, "mid": 3, "up": 5, "group": 3,
         "member": 2, "own": 3, **{f"out_{s}": 3 for s in ("a", "b", 0, 1)}}
REGION_CASES = {"reshape": slices, "position_reduce": lambda: tables([[1, 2, 0, 0]], [[0, 0, 1, 1], [0, 0, 0, 3]])}
MATRIX_CASES = {"linear": matrices, "grouped": matrices}


def declaring(rule: str) -> set[str]:
    return {kind for kind, p in PRIMITIVES.items() if getattr(type(p), rule) is not getattr(Primitive, rule)}


def taped(g: Graph, width: int) -> list:
    """Each executed (op, inputs, output) of ``g`` at ``width`` (`GraphModel.tape`), every input requiring grad."""
    torch.manual_seed(width)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(SIZES, {"width": width}, {}))
    model.tape = []
    model(None, inputs={"x": torch.randn(2, POSITIONS, SIZES["in"], requires_grad=True)})
    return [(op, model.used_parameter(op, layer) if op.param is not None else None, xs, out)
            for op, layer, xs, out in model.tape]


def contribution(xs, out, index):
    """The backward contribution of the op to input ``index`` for a random output gradient, and that gradient."""
    g = torch.randn_like(out)
    return torch.autograd.grad(out, xs[index], g, retain_graph=True)[0], g


def inside(region: dict, shape) -> torch.Tensor:
    """The executed entries ``region`` keeps: [round(lo n), round(hi n)) on each keyed axis."""
    mask = torch.ones(shape, dtype=torch.bool)
    for axis, (lo, hi) in region.items():
        n = shape[axis]
        kept = torch.zeros(n, dtype=torch.bool)
        kept[round(lo * n):round(hi * n)] = True
        mask &= kept.reshape((n,) + (1,) * (-axis - 1))
    return mask


def check_region(op, xs, out, index) -> None:
    region = of(op).read_region(op, index)
    sent, _ = contribution(xs, out, index)
    mask = inside(region, sent.shape)
    assert not bool(sent[~mask].any()), f"{op.output.name}: a contribution outside {region}"
    assert bool(sent[mask].ne(0).any()), f"{op.output.name}: nothing sent inside {region}"


def matrix_maps(op, w):
    """The forward without its scalar and the backward W^T g of ``op`` (explicit einsums over its param's layout)."""
    p, x_dims = op.param, len(op.inputs[0].dims)
    if op.kind == "grouped":
        m = w.reshape(w.shape[0], w.shape[1:1 + len(p.out_dims)].numel(), -1)          # (group, out, in)
        batched = op.attrs["batched"]

        def forward(x):
            flat = x.flatten(-x_dims + 1).flatten(0, -3) if batched else x.flatten(-x_dims).flatten(0, -2)
            return torch.einsum("ngi,goi->ngo" if batched else "ni,goi->ngo", flat, m)

        def backward(g):
            flat = g.flatten(-len(p.out_dims)).flatten(0, -3)
            return torch.einsum("ngo,goi->ngi" if batched else "ngo,goi->ni", flat, m)
        return forward, backward
    m = w.reshape(w.shape[:len(p.out_dims)].numel(), -1)                 # (out, in)
    transpose = op.attrs.get("execution_transpose", op.attrs.get("transpose"))
    m = m.T if transpose else m
    contracted = len(p.in_dims if not transpose else p.out_dims)
    produced = len(op.output.dims) - (x_dims - contracted)

    def forward(x):
        return x.flatten(-contracted).flatten(0, -2) @ m.T

    def backward(g):
        return g.flatten(-produced).flatten(0, -2) @ m
    return forward, backward


def check_matrix(op, w, xs, out, index) -> None:
    forward, backward = matrix_maps(op, w)
    plain = forward(xs[index]).reshape(-1)
    scalar = (out.reshape(-1) @ plain) / (plain @ plain)
    torch.testing.assert_close(out.reshape(-1), scalar * plain)
    sent, g = contribution(xs, out, index)
    torch.testing.assert_close(sent.reshape(-1), (scalar * backward(g)).reshape(-1))


def test_every_declared_rule_has_an_executed_case():
    """A primitive declaring a rule (or inheriting one) is checked below: a new declaration cannot go untested."""
    assert declaring("read_region") == set(REGION_CASES)
    assert declaring("matrix_input") == set(MATRIX_CASES)


@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("kind", sorted(REGION_CASES))
def test_every_read_region_bounds_the_executed_contribution(kind, width):
    """Through the shipped executor, each op of ``kind`` declaring a region sends its input nothing outside it."""
    checked = 0
    for op, _, xs, out in taped(REGION_CASES[kind](), width):
        for index in range(len(xs)):
            if op.kind == kind and of(op).read_region(op, index) is not None:
                check_region(op, xs, out, index)
                checked += 1
    assert checked >= 2


@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("kind", sorted(MATRIX_CASES))
def test_every_matrix_input_receives_w_transpose_g(kind, width):
    """Through the shipped executor, the forward is a scalar times W x and the backward that scalar times W^T g."""
    checked = 0
    for op, w, xs, out in taped(MATRIX_CASES[kind](), width):
        for index in range(len(xs)):
            if op.kind == kind and of(op).matrix_input(op, index):
                check_matrix(op, w, xs, out, index)
                checked += 1
    assert checked >= 2


def test_a_table_reads_the_span_of_its_nonzero_columns():
    """`PositionReduce.read_region`: a table reads the span of its nonzero columns (a gap inside it is read), keyed at
    its position axis from the end; a mean reads every position."""
    g = tables([[1, 2, 0, 0]], [[0, 0, 1, 1], [0, 0, 0, 3]])
    regions = [of(op).read_region(op, 0) for op in (g.tensors[f"rows_{s}"].producer for s in "ab")]
    assert regions == [{-2: FIRST}, {-2: SECOND}]
    gap = tables([[1, 0, 0, 2]], [[0, 0, 0, 1]]).tensors["rows_a"].producer
    assert of(gap).read_region(gap, 0) == {-2: (F(0), F(1))}
    mean = Graph()
    x = mean.input("x", mean.dim("f"), encoding="dense")
    reduced = mean.position_reduce(x, "mean", (1,)).producer
    assert of(reduced).read_region(reduced, 0) is None


def test_disjoint_tables_certify_overlapping_ones_stay_stated(monkeypatch):
    """Tables over disjoint position spans certify h's gradient sum: its tie and only its statement drop, coefficients
    do not move. Overlapping spans (the negative control) keep both, and executed both write the shared position."""
    graph = tables([[1, 2, 0, 0]], [[0, 0, 1, 1]])
    certified = derive_for(graph, ADAM)
    with monkeypatch.context() as patch:
        patch.setattr(noncancellation, "certificate", lambda *args: None)
        uncertified = derive_for(graph, ADAM)
    assert certified.noncancelled == {("grad", "h"): SUPPORT}
    assert not gradient_attainment(certified)[1] & {("grad", "h"), ("param", "h")}
    assert {("grad", "h"), ("param", "h")} <= gradient_attainment(uncertified)[1]
    assert set(certified.stated) < set(uncertified.stated)
    assert [s.name for s in set(uncertified.stated) - set(certified.stated)] == ["attained part not cancelled"]
    assert certified.params == uncertified.params
    overlapping = tables([[1, 1, 0, 0]], [[0, 1, 1, 0]])
    plain = derive_for(overlapping, ADAM)
    assert plain.noncancelled == {}
    assert {("grad", "h"), ("param", "h")} <= gradient_attainment(plain)[1]
    sent = [contribution(xs, out, 0)[0] for op, _, xs, out in taped(overlapping, 2) if op.kind == "position_reduce"]
    assert bool((sent[0].ne(0) & sent[1].ne(0))[:, 1].all())
    assert not bool(sent[0][:, 2:].any()) and not bool(sent[1][:, ::3].any())
