"""Non-cancellation certificates (`noncancellation`): co-leading attained gradient contributions read on disjoint
coordinates of the summed tensor, or one of them an init-time transposed use of a Gaussian matrix used once (its
innovation), cannot cancel, so the gradient there is attained, not tied (`solve._summed_rest`); coefficients do not
move."""
from dataclasses import replace
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Propagation, derive_for, noncancellation
from tensor_engine.claims import NONCANCEL_DISJOINT_SUPPORT, NONCANCEL_INNOVATION
from tensor_engine.exponents import Mono
from tensor_engine.model_zoo import models as M
from tensor_engine.noncancellation import Certificate
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import of
from tensor_engine.primitives.route import moe_block
from tensor_engine.solve import gradient_attainment, gradient_parts
from tensor_engine.torch_model import GraphModel, Shape

SUPPORT = Certificate("disjoint support", NONCANCEL_DISJOINT_SUPPORT)
INNOVATION = Certificate("innovation", NONCANCEL_INNOVATION)
INIT = Assumptions(gradient_scale="init", propagation=Propagation(default=None))     # the grid's "init_grads"
RANDOM_BACKWARD = "random backward independence"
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
    assert noncancellation.certificate(reads[:2], {}, Assumptions()) is None
    assert noncancellation.certificate(reads[1:], {}, Assumptions()) == SUPPORT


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
    assert noncancellation.certificate([(first, 0), None], {}, Assumptions()) is None


def executed_parts(split: str, width: int) -> tuple[list, torch.Tensor]:
    """Each slice's executed backward contribution to h's gradient (`GraphModel`), and h's gradient."""
    torch.manual_seed(width)
    (first, second), (fused, a, b) = SPLITS[split]
    g = two_slices(first, second)
    d = derive_for(g, ADAM)
    sizes = {"in": 6, "fused": fused, "half_a": a, "half_b": b, "out_a": 3, "out_b": 3}
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(sizes, {"width": width}, {}))
    (y_a, y_b), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(2, 5, 6)})
    ((y_a * torch.randn_like(y_a)).sum() + (y_b * torch.randn_like(y_b)).sum()).backward()
    h = recorded["h"][0]
    assert h.shape[-1] == fused * width
    whole = h.grad.clone()          # before the per-slice backward passes, whose retained gradient adds to it
    parts = [torch.autograd.grad(recorded[f"part_{side}"][0], h, recorded[f"part_{side}"][0].grad,
                                 retain_graph=True)[0] for side in "ab"]
    assert torch.equal(parts[0] + parts[1], whole)
    assert all(bool(p.ne(0).any()) for p in parts)
    return parts, whole


@pytest.mark.parametrize("split", ["halves", "thirds"])
@pytest.mark.parametrize("width", [1, 2, 3])
def test_the_executed_contributions_have_disjoint_support(split, width):
    """On the executed graph, each certified slice's contribution to h's gradient is supported on its own fraction
    (non-dyadic too): ||sum||^2 = sum of ||each||^2."""
    assert derive_for(two_slices(*SPLITS[split][0]), ADAM).noncancelled == {("grad", "h"): SUPPORT}
    parts, whole = executed_parts(split, width)
    assert not bool((parts[0].ne(0) & parts[1].ne(0)).any())
    assert torch.equal(whole.square(), parts[0].square() + parts[1].square())


@pytest.mark.parametrize("width", [1, 2, 3])
def test_the_executed_overlapping_contributions_share_coordinates(width):
    """The control, executed: [0, 1/2) and [1/4, 3/4) both write h's coordinates in [1/4, 1/2)."""
    parts, _ = executed_parts("overlapping", width)
    shared = parts[0].ne(0) & parts[1].ne(0)
    n = 8 * width
    assert bool(shared[..., n // 4:n // 2].all()) and not bool(shared[..., n // 2:].any())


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


def two_readers(shared: bool = False, zero: bool = False) -> Graph:
    """h = W x read by two hidden maps W_a, W_b, each into its trained readout y_a, y_b (``shared``: W_a and y_a read
    twice; ``zero``: zero-init hidden maps)."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "h")
    out, mid = g.dim("out"), g.dim("mid", width=1)
    for side in "ab":
        tie = shared and side == "b"
        hidden = g.linear(h, mid, f"W_{side}", zero_init=zero, shared="W_a" if tie else None)
        g.loss(g.linear(hidden, out, f"y_{side}", shared="y_a" if tie else None))
    return g


def reads_at(graph: Graph, name: str) -> list:
    """The (consumer, input index) reads of ``name``."""
    t = graph.tensors[name]
    return [(op, op.inputs.index(t)) for op in graph.ops if t in op.inputs]


@pytest.mark.parametrize("make, site", [(two_readers, "h"), (M.attention_block, "ln"), (moe_block, "ln")])
def test_an_init_transposed_use_certifies_the_fan_out(make, site, monkeypatch):
    """At init the transposed uses of untied Gaussian matrices (q / k / v, the experts and the router) read their own
    innovation: tied without the certificate, attained with it; `random backward independence` stays stated, only the
    tie moves (and with it `attained part not cancelled` where it was the only tie upstream); coefficients do not."""
    graph = make()
    certified, plain = derive_for(graph, ADAM, INIT), uncertified(graph, monkeypatch, INIT)
    assert certified.noncancelled == {("grad", site): INNOVATION}
    assert ("grad", site) in gradient_attainment(plain)[1]
    assert ("grad", site) not in gradient_attainment(certified)[1]
    assert gradient_attainment(certified)[1] <= gradient_attainment(plain)[1]
    assert stated(certified, RANDOM_BACKWARD) is not None
    assert {s.name for s in set(plain.stated) ^ set(certified.stated)} <= {UNCANCELLED}
    assert certified.params == plain.params
    rules, plain_rules = parameterize(certified, ADAM), parameterize(plain, ADAM)
    assert {name: replace(rule, assumes=()) for name, rule in rules.items()} == {
        name: replace(rule, assumes=()) for name, rule in plain_rules.items()}


def test_the_only_tie_drops_its_statement(monkeypatch):
    """two_readers' only tie is at h: certified, `attained part not cancelled` leaves the derivation."""
    certified, plain = derive_for(two_readers(), ADAM, INIT), uncertified(two_readers(), monkeypatch, INIT)
    assert "h's gradient" in stated(plain, UNCANCELLED).statement
    assert stated(certified, UNCANCELLED) is None
    assert set(plain.stated) - set(certified.stated) == {stated(plain, UNCANCELLED)}


@pytest.mark.parametrize("make, site", [(two_readers, "h"), (M.attention_block, "ln")])
def test_training_gradient_scale_stays_tied(make, site):
    """After training the ordered bound does not carry over (P48 6.4): the same fan-out stays tied."""
    d = derive_for(make(), ADAM, Assumptions())
    assert d.noncancelled == {}
    assert ("grad", site) in gradient_attainment(d)[1]
    reads = reads_at(d.graph, site)
    assert noncancellation.certificate(reads, d.scales, Assumptions()) is None
    assert noncancellation.certificate(reads, d.scales, INIT) == INNOVATION


def test_a_shared_weight_stays_tied():
    """W_a read by both consumers: two transposed uses of one matrix, no fresh innovation."""
    d = derive_for(two_readers(shared=True), ADAM, INIT)
    assert d.noncancelled == {}
    assert ("grad", "h") in gradient_attainment(d)[1]


def test_a_depth_tied_block_stays_uncertified():
    """A looped block's q / k / v are one draw used at every layer: not certified; the untied block's are."""
    assert derive_for(M.deep_transformer(), ADAM, INIT).noncancelled == {("grad", "ln_attn"): INNOVATION}
    assert derive_for(M.deep_transformer(tied_depth=True), ADAM, INIT).noncancelled == {}


def test_a_zero_init_reader_is_not_an_innovation():
    """Zero-init W_a, W_b have no random part: their reads certify nothing (the random readers' do)."""
    zero, random = (derive_for(two_readers(zero=z), ADAM, INIT) for z in (True, False))
    assert noncancellation.certificate(reads_at(zero.graph, "h"), zero.scales, INIT) is None
    assert noncancellation.certificate(reads_at(random.graph, "h"), random.scales, INIT) == INNOVATION


def contributions(shared: bool, width: int, seed: int) -> list:
    """Each reader's executed backward contribution to h's gradient at init (`GraphModel`), the readouts' gradients
    random (``shared``: the second readout's is the first's negated)."""
    torch.manual_seed(seed)
    g = two_readers(shared=shared)
    d = derive_for(g, ADAM, INIT)
    sizes = {"in": 6, "hidden": 8, "mid": 8, "out": 3}
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(sizes, {"width": width}, {}))
    (y_a, y_b), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(4, 8, 6)})
    seed_a = torch.randn_like(y_a)
    seed_b = -seed_a if shared else torch.randn_like(y_b)
    ((y_a * seed_a).sum() + (y_b * seed_b).sum()).backward(retain_graph=True)
    h = recorded["h"][0]
    return [torch.autograd.grad(recorded[f"W_{side}"][0], h, recorded[f"W_{side}"][0].grad, retain_graph=True)[0]
            for side in "ab"]


# |a + b|^2 / max(|a|^2, |b|^2) >= 1 + 2 <a, b> / max(|a|^2, |b|^2): over n >= 4 x 8 x 8 coordinates the cross term of
# two independent innovations has mean 0 and standard deviation ~ 2 / sqrt(n) per seed (0.13 measured at width 1 over
# 120 seeds), ~ 0.05 pooled over 6: the tolerance is 3 of them
SEEDS, TOLERANCE = range(6), 0.15


@pytest.mark.parametrize("width", [1, 4, 16])
def test_the_executed_innovation_does_not_cancel(width):
    """Certified site, executed at init: summed over seeds, the sum's square norm is at least the largest
    contribution's (the innovation lemma), within a finite-width tolerance (`TOLERANCE`)."""
    parts = [contributions(False, width, seed) for seed in SEEDS]
    whole = sum(float((a + b).square().sum()) for a, b in parts)
    largest = sum(max(float(a.square().sum()), float(b.square().sum())) for a, b in parts)
    assert whole / largest >= 1 - TOLERANCE


def test_a_shared_weight_can_cancel():
    """The contrast: one W (and readout) read twice, opposite backward signals: W^T g - W^T g cancels exactly."""
    a, b = contributions(True, 4, 0)
    assert float(a.square().sum()) > 0
    assert torch.equal(a + b, torch.zeros_like(a))
