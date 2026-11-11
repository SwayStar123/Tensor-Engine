"""Non-cancellation certificates (`noncancellation`): co-leading attained gradient contributions read on disjoint
coordinates of the summed tensor cannot cancel, so the gradient there is attained, not tied (`solve._summed_rest`);
coefficients do not move."""
from dataclasses import replace
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Propagation, derive_for, noncancellation
from tensor_engine.claims import NONCANCEL_DISJOINT_SUPPORT
from tensor_engine.exponents import Mono
from tensor_engine.noncancellation import Certificate
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import of
from tensor_engine.solve import gradient_attainment, gradient_parts
from tensor_engine.torch_model import GraphModel, Shape

SUPPORT = Certificate("disjoint support", NONCANCEL_DISJOINT_SUPPORT)
INIT = Assumptions(gradient_scale="init", propagation=Propagation(default=None))     # the grid's "init_grads"
UNCANCELLED = "attained part not cancelled"
FIRST = (F(0), F(1, 2))
SECOND, OVERLAPPING = (F(1, 2), F(1)), (F(1, 4), F(3, 4))
THIRDS = (F(0), F(1, 3)), (F(1, 3), F(1))
# the splits' base sizes: fused, then the two parts
SPLITS = {"halves": ((FIRST, SECOND), (8, 4, 4)), "thirds": (THIRDS, (9, 3, 6)),
          "overlapping": ((FIRST, OVERLAPPING), (8, 4, 4))}


def two_slices(first, second, third: str | None = None) -> Graph:
    """h = W x read by two slices (``first``, ``second``), each through its own trained readout; ``third``: "low", a
    third read of h scaled by 1/width into another readout's input (its contribution strictly below theirs), or
    "whole", h read whole by a third readout (co-leading, no known region)."""
    g = Graph()
    x, fused = g.input("x", g.dim("in"), encoding="dense"), g.dim("fused", width=1)
    h = g.linear(x, fused, "h")
    for side, kept in (("a", first), ("b", second)):
        part = g.slice(h, (g.dim(f"half_{side}", width=1),), f"part_{side}", select={0: kept})
        g.loss(g.linear(part, g.dim(f"out_{side}"), f"y_{side}"))
    if third == "low":
        g.loss(g.linear(g.add(g.linear(x, fused, "z"), g.scale(h, Mono.of(width=-1), "low"), "sum"),
                        g.dim("out_c"), "y_c"))
    elif third == "whole":
        g.loss(g.linear(h, g.dim("out_c"), "y_c"))
    return g


def uncertified(graph: Graph, monkeypatch, assumptions: Assumptions = Assumptions()):
    """The derivation with no certificate read."""
    with monkeypatch.context() as patch:
        patch.setattr(noncancellation, "certificate", lambda *args: None)
        return derive_for(graph, ADAM, assumptions)


def stated(d, name: str):
    return next((s for s in d.stated if s.name == name), None)


def test_disjoint_slices_certify_the_sum_and_drop_its_statement(monkeypatch):
    """Two consumers reading disjoint halves of h: tied without the certificate, attained with it; only that
    statement moves."""
    graph = two_slices(FIRST, SECOND)
    certified, plain = derive_for(graph, ADAM), uncertified(graph, monkeypatch)
    assert certified.noncancelled == {("grad", "h"): SUPPORT}
    assert plain.noncancelled == {}
    assert {("grad", "h"), ("param", "h")} <= gradient_attainment(plain)[1]
    assert not gradient_attainment(certified)[1] & {("grad", "h"), ("param", "h")}
    assert "h's gradient" in stated(plain, UNCANCELLED).statement
    assert stated(certified, UNCANCELLED) is None
    assert set(plain.stated) - set(certified.stated) == {stated(plain, UNCANCELLED)}
    assert set(certified.stated) <= set(plain.stated)
    assert certified.params == plain.params
    rules, plain_rules = parameterize(certified, ADAM), parameterize(plain, ADAM)
    assert {name: replace(rule, assumes=()) for name, rule in rules.items()} == {
        name: replace(rule, assumes=()) for name, rule in plain_rules.items()}
    assert set(plain_rules["h"].assumes) - set(rules["h"].assumes) == {stated(plain, UNCANCELLED)}


def test_overlapping_slices_stay_stated():
    """The negative control: [0, 1/2) and [1/4, 3/4) share coordinates, so the tie and its statement stay."""
    d = derive_for(two_slices(FIRST, OVERLAPPING), ADAM)
    assert d.noncancelled == {}
    assert {("grad", "h"), ("param", "h")} <= gradient_attainment(d)[1]
    assert "h's gradient" in stated(d, UNCANCELLED).statement


def test_a_strictly_lower_third_keeps_the_certificate_a_coleading_unknown_one_blocks_it():
    """A third contribution strictly below the pair cannot cancel it: still certified. A co-leading third read whole
    (no region known) may: tied."""
    low, whole = (derive_for(two_slices(FIRST, SECOND, third), ADAM) for third in ("low", "whole"))
    # the third adds low's gradient times 1/width: strictly below h's
    assert gradient_parts(low)["grad", "low"][0] == gradient_parts(low)["grad", "h"][0]
    assert low.noncancelled == {("grad", "h"): SUPPORT}
    assert not gradient_attainment(low)[1] & {("grad", "h"), ("param", "h")}
    assert whole.noncancelled == {}
    assert {("grad", "h"), ("param", "h")} <= gradient_attainment(whole)[1]


def test_a_zero_width_region_is_refused():
    """A select [1/2, 1/2) is no fraction of h: refused even though it overlaps nothing."""
    g = Graph()
    h = g.input("x", g.dim("fused", width=1), encoding="dense")
    reads = [(g.slice(h, (g.dim(name, width=1),), name, select={0: kept}).producer, 0)
             for name, kept in (("empty", (F(1, 2), F(1, 2))), ("first", FIRST), ("second", SECOND))]
    assert noncancellation.certificate(reads[:2]) is None
    assert noncancellation.certificate(reads[1:]) == SUPPORT


def test_regions_are_the_executed_index_maps():
    """`Reshape.read_region` from its attrs: a select keeps its fraction, a slice recording no selection is unknown."""
    g = two_slices(FIRST, SECOND)
    first, second = (g.tensors[f"part_{side}"].producer for side in "ab")
    assert first.kind == "reshape" and first.inputs[0] is g.tensors["h"]
    regions = [of(op).read_region(op, 0) for op in (first, second)]
    assert regions == [{-1: FIRST}, {-1: SECOND}]
    unknown = Graph()
    part = unknown.slice(unknown.input("x", unknown.dim("a", width=1), encoding="dense"),
                         (unknown.dim("b", width=1),), "part")
    assert of(part.producer).read_region(part.producer, 0) is None
    assert noncancellation.certificate([(first, 0), None]) is None


def executed_parts(g: Graph, sizes: dict, width: int) -> tuple[list, torch.Tensor]:
    """Each readout's executed backward contribution to h's gradient (`GraphModel`, h read by part_a and part_b), and
    h's gradient."""
    torch.manual_seed(width)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(sizes, {"width": width}, {}))
    (y_a, y_b), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(2, 5, 6)})
    ((y_a * torch.randn_like(y_a)).sum() + (y_b * torch.randn_like(y_b)).sum()).backward()
    h = recorded["h"][0]
    whole = h.grad.clone()          # before the per-slice backward passes, whose retained gradient adds to it
    parts = [torch.autograd.grad(recorded[f"part_{side}"][0], h, recorded[f"part_{side}"][0].grad,
                                 retain_graph=True)[0] for side in "ab"]
    assert torch.equal(parts[0] + parts[1], whole)
    assert all(bool(p.ne(0).any()) for p in parts)
    return parts, whole


def split_parts(split: str, width: int) -> tuple[list, torch.Tensor]:
    """`executed_parts` of a `SPLITS` case."""
    (first, second), (fused, a, b) = SPLITS[split]
    parts, whole = executed_parts(two_slices(first, second), {"in": 6, "fused": fused, "half_a": a, "half_b": b,
                                                              "out_a": 3, "out_b": 3}, width)
    assert whole.shape[-1] == fused * width
    return parts, whole


@pytest.mark.parametrize("split", ["halves", "thirds"])
@pytest.mark.parametrize("width", [1, 2, 3])
def test_the_executed_contributions_have_disjoint_support(split, width):
    """On the executed graph, each certified slice's contribution to h's gradient is supported on its own fraction
    (non-dyadic too): ||sum||^2 = sum of ||each||^2."""
    assert derive_for(two_slices(*SPLITS[split][0]), ADAM).noncancelled == {("grad", "h"): SUPPORT}
    parts, whole = split_parts(split, width)
    assert not bool((parts[0].ne(0) & parts[1].ne(0)).any())
    assert torch.equal(whole.square(), parts[0].square() + parts[1].square())


@pytest.mark.parametrize("width", [1, 2, 3])
def test_the_executed_overlapping_contributions_share_coordinates(width):
    """The control, executed: [0, 1/2) and [1/4, 3/4) both write h's coordinates in [1/4, 1/2)."""
    parts, _ = split_parts("overlapping", width)
    shared = parts[0].ne(0) & parts[1].ne(0)
    n = 8 * width
    assert bool(shared[..., n // 4:n // 2].all()) and not bool(shared[..., n // 2:].any())


def two_entries(first: int, second: int) -> Graph:
    """h = W x of dims (k, f), k of exact extent 2, read by two unbinds of k (`physical_index` (-2, i), as the
    frontend records ``h.unbind(-2)[i]``), each through its own trained readout."""
    g = Graph()
    k, f = g.dim("k", base_size=2), g.dim("f", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, f), "h")
    for side, index in (("a", first), ("b", second)):
        part = g.slice(h, (f,), f"part_{side}")
        part.producer.attrs["physical_index"] = (-2, index)
        g.loss(g.linear(part, g.dim(f"out_{side}"), f"y_{side}"))
    return g


def test_an_unbound_entry_reads_its_fraction_of_the_executed_axis():
    """`Reshape.read_region` of a `physical_index`: entry i of an axis of exact extent n is [i/n, (i+1)/n), keyed from
    the end. Only a negative position on a recorded layout is read (a nonnegative one counts from the executed tensor's
    start, which may lack the position axis); an unrecorded one is refused (a permutation upstream moves which dim
    executes last); an axis growing with width, a position axis or one out of range: unknown."""
    g = two_entries(0, 1)
    op, h = g.tensors["part_a"].producer, g.tensors["h"]
    assert h.physical_layout[0] == "batch" and h.physical_layout[2:] == h.dims      # a linear map's: recorded

    def region(position, index):
        op.attrs["physical_index"] = (position, index)
        return of(op).read_region(op, 0)
    first, second = {-2: (F(0), F(1, 2))}, {-2: (F(1, 2), F(1))}
    assert region(-2, 0) == first and region(-2, 1) == region(-2, -1) == second
    assert region(2, 0) is None and region(2, 1) is None          # nonnegative: `run` counts from the executed start
    assert region(-1, 0) is None                                  # f grows with width: no exact extent
    assert region(-3, 0) is None and region(-5, 0) is None        # a position axis, out of range
    h.layout = None
    assert region(-2, 1) is None and region(2, 1) is None       # unrecorded: refused (break-it round 3)


def test_unbound_entries_certify_when_distinct_and_their_executed_contributions_are_disjoint():
    """Entries 0 and 1 of k: disjoint, certified; executed, each readout's contribution lives on its own entry. Entries 1
    and -1 (the same one): not certified; executed, both write it."""
    assert derive_for(two_entries(0, 1), ADAM).noncancelled == {("grad", "h"): SUPPORT}
    assert derive_for(two_entries(1, -1), ADAM).noncancelled == {}
    sizes = {"in": 6, "k": 2, "f": 4, "out_a": 3, "out_b": 3}
    (a, b), whole = executed_parts(two_entries(0, 1), sizes, 2)
    assert bool(a[..., 0, :].ne(0).all()) and bool(b[..., 1, :].ne(0).all())
    assert not bool(a[..., 1, :].any()) and not bool(b[..., 0, :].any())
    assert torch.equal(whole.square(), a.square() + b.square())
    (a, b), _ = executed_parts(two_entries(1, -1), sizes, 2)
    assert bool((a.ne(0) & b.ne(0))[..., 1, :].all())


@pytest.mark.corpus
@pytest.mark.parametrize("name", ["hf_mixtral_batched_mm", "hf_qwen3_moe_batched_mm"])
def test_a_fused_gate_up_chunk_is_certified(name, monkeypatch):
    """The fused expert gate/up projection chunked in two halves (two select reshapes): certified at each layer; the
    last layer's parameter loses its tie (the first's still sums ties from above); coefficients do not move."""
    from tests.test_community_model_corpus import require_pinned, traced_case
    require_pinned("transformers")
    graph = traced_case(name).graph
    certified, plain = derive_for(graph, ADAM), uncertified(graph, monkeypatch)
    fused = [f"model.model.layers.{layer}.mlp.experts.gate_up_proj" for layer in (0, 1)]
    assert certified.noncancelled == {("grad", f): SUPPORT for f in fused}
    assert ("param", fused[1]) in gradient_attainment(plain)[1]
    assert gradient_attainment(plain)[1] - gradient_attainment(certified)[1] == {("grad", fused[1]),
                                                                                ("param", fused[1])}
    assert f"{fused[1]}'s gradient" in stated(plain, UNCANCELLED).statement
    assert f"{fused[1]}'s gradient" not in stated(certified, UNCANCELLED).statement
    assert certified.params == plain.params


def shared_readers() -> Graph:
    """h = W x read twice by one hidden map W, each use into one shared trained readout y."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "h")
    out, mid = g.dim("out"), g.dim("mid", width=1)
    for side in "ab":
        hidden = g.linear(h, mid, f"W_{side}", shared="W_a" if side == "b" else None)
        g.loss(g.linear(hidden, out, f"y_{side}", shared="y_a" if side == "b" else None))
    return g


def contributions(width: int, opposite: float) -> list:
    """Per seed, each use's executed backward contribution to h's gradient at init (`GraphModel`, drawn from that
    seed), the second readout's gradient -``opposite`` times the first's (random)."""
    g = shared_readers()
    d = derive_for(g, ADAM, INIT)
    rules, sizes = parameterize(d, ADAM), {"in": 6, "hidden": 8, "mid": 8, "out": 3}
    out = []
    for seed in range(3):
        torch.manual_seed(seed)
        model = GraphModel(g, d, rules, Shape(sizes, {"width": width}, {}))
        (y_a, y_b), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(4, 8, 6)})
        seed_a = torch.randn_like(y_a)
        ((y_a * seed_a).sum() + (y_b * (-opposite * seed_a)).sum()).backward(retain_graph=True)
        h = recorded["h"][0]
        out.append([torch.autograd.grad(recorded[f"W_{side}"][0], h, recorded[f"W_{side}"][0].grad,
                                        retain_graph=True)[0] for side in "ab"])
    return out


def test_a_shared_weight_can_cancel_and_stays_tied():
    """One W (and readout) read twice: executed at init, the second readout's gradient the first's negated cancels h's
    gradient exactly (W^T g - W^T g = 0); halved and negated, half of it. The engine keeps h tied and its statement."""
    d = derive_for(shared_readers(), ADAM, INIT)
    assert d.noncancelled == {}
    assert ("grad", "h") in gradient_attainment(d)[1]
    assert "h's gradient" in stated(d, UNCANCELLED).statement
    exact, half = (contributions(4, opposite) for opposite in (1.0, 0.5))
    assert all(float(a.square().sum()) > 0 and torch.equal(a + b, torch.zeros_like(a)) for a, b in exact)
    assert all(torch.equal(2 * b, -a) for a, b in half)
