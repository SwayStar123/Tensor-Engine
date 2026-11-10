"""Non-cancellation certificates (`noncancellation`): co-leading attained gradient contributions read on disjoint
coordinates of the summed tensor, or init-time transposed uses of Gaussian matrices used once (innovations), their
gradients the loss's through exact maps, whose top is at least every sibling on every ray, cannot cancel, so the
gradient there is attained, not tied (`solve._summed_rest`); coefficients do not move."""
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
from tensor_engine.provenance import kind_of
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
    assert noncancellation.certificate(g, reads[:2], level(reads[:2]), {}, Assumptions()) is None
    assert noncancellation.certificate(g, reads[1:], level(reads[1:]), {}, Assumptions()) == SUPPORT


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
    assert noncancellation.certificate(g, [(first, 0), None], level([(first, 0), None]), {}, Assumptions()) is None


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
    the end. A recorded layout counts positive positions over its executed axes (negative ones too); an unrecorded one
    is known at its trailing features only; an axis growing with width, a position axis or one out of range: unknown."""
    g = two_entries(0, 1)
    op, h = g.tensors["part_a"].producer, g.tensors["h"]
    assert h.physical_layout[0] == "batch" and h.physical_layout[2:] == h.dims      # a linear map's: recorded

    def region(position, index):
        op.attrs["physical_index"] = (position, index)
        return of(op).read_region(op, 0)
    first, second = {-2: (F(0), F(1, 2))}, {-2: (F(1, 2), F(1))}
    assert region(2, 0) == region(-2, 0) == first
    assert region(2, 1) == region(-2, 1) == region(2, -1) == region(-2, -1) == second
    assert region(3, 0) is None and region(-1, 0) is None        # f grows with width: no exact extent
    assert region(1, 0) is None and region(4, 0) is None and region(-5, 0) is None
    h.layout = None
    assert region(-2, 1) == second and region(2, 1) is None     # unrecorded: a positive position names no known axis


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


def level(reads: list) -> list:
    """Equal derived sizes for ``reads``: every one a top on every ray."""
    return [Mono()] * len(reads)


def reads_at(graph: Graph, name: str) -> list:
    """The (consumer, input index) reads of ``name``."""
    t = graph.tensors[name]
    return [(op, op.inputs.index(t)) for op in graph.ops if t in op.inputs]


def test_an_init_transposed_use_certifies_the_fan_out(monkeypatch):
    """At init the transposed uses of untied Gaussian matrices whose gradients come from the loss through exact maps
    read their own innovation: tied without the certificate, attained with it; `random backward independence` stays
    stated, only the tie moves (and with it `attained part not cancelled` where it was the only tie upstream);
    coefficients do not."""
    graph = two_readers()
    certified, plain = derive_for(graph, ADAM, INIT), uncertified(graph, monkeypatch, INIT)
    assert certified.noncancelled == {("grad", "h"): INNOVATION}
    assert ("grad", "h") in gradient_attainment(plain)[1]
    assert ("grad", "h") not in gradient_attainment(certified)[1]
    assert gradient_attainment(certified)[1] <= gradient_attainment(plain)[1]
    assert stated(certified, RANDOM_BACKWARD) is not None
    assert {s.name for s in set(plain.stated) ^ set(certified.stated)} <= {UNCANCELLED}
    assert certified.params == plain.params
    rules, plain_rules = parameterize(certified, ADAM), parameterize(plain, ADAM)
    assert {name: replace(rule, assumes=()) for name, rule in rules.items()} == {
        name: replace(rule, assumes=()) for name, rule in plain_rules.items()}


@pytest.mark.parametrize("make, site", [(M.attention_block, "ln"), (moe_block, "ln"), (M.deep_transformer, "ln_attn")])
def test_a_cotangent_through_a_premised_backward_certifies_nothing(make, site):
    """q / k / v and the experts are fresh transposed uses, but their outputs' gradients pass a backward whose lower
    side rests on a premise (attention's contract or attend, an activation, a further random map) or a stream's sum
    over depth: the innovation's size is read, not proved, so nothing is certified and the tie stays."""
    d = derive_for(make(), ADAM, INIT)
    reads = reads_at(d.graph, site)
    assert any(noncancellation._fresh_transpose(op, i, d.scales, INIT) for op, i in reads)
    assert not any(noncancellation._exact_path(d.graph, op.output, d.scales, INIT) for op, _ in reads)
    assert d.noncancelled == {} and ("grad", site) in gradient_attainment(d)[1]


def test_the_only_tie_drops_its_statement(monkeypatch):
    """two_readers' only tie is at h: certified, `attained part not cancelled` leaves the derivation."""
    certified, plain = derive_for(two_readers(), ADAM, INIT), uncertified(two_readers(), monkeypatch, INIT)
    assert "h's gradient" in stated(plain, UNCANCELLED).statement
    assert stated(certified, UNCANCELLED) is None
    assert set(plain.stated) - set(certified.stated) == {stated(plain, UNCANCELLED)}


def test_training_gradient_scale_stays_tied():
    """After training the ordered bound does not carry over (P48 6.4): the same fan-out stays tied."""
    d = derive_for(two_readers(), ADAM, Assumptions())
    assert d.noncancelled == {}
    assert ("grad", "h") in gradient_attainment(d)[1]
    reads = reads_at(d.graph, "h")
    assert noncancellation.certificate(d.graph, reads, level(reads), d.scales, Assumptions()) is None
    assert noncancellation.certificate(d.graph, reads, level(reads), d.scales, INIT) == INNOVATION


def test_a_shared_weight_stays_tied():
    """W_a read by both consumers: two transposed uses of one matrix, no fresh innovation."""
    d = derive_for(two_readers(shared=True), ADAM, INIT)
    assert d.noncancelled == {}
    assert ("grad", "h") in gradient_attainment(d)[1]


def test_a_depth_tied_block_is_no_innovation():
    """A looped block's q / k / v are one draw used at every layer: no fresh transposed use; the untied block's are
    (neither certifies: `test_a_cotangent_through_a_premised_backward_certifies_nothing`)."""
    for tied, fresh in ((False, True), (True, False)):
        d = derive_for(M.deep_transformer(tied_depth=tied), ADAM, INIT)
        reads = reads_at(d.graph, "ln_attn")
        assert [noncancellation._fresh_transpose(op, i, d.scales, INIT) for op, i in reads] == [fresh] * 3


def fresh_and_readout() -> Graph:
    """h = W x read by a fresh hidden map W_a into its readout, and by a readout W_r of fixed fan-out (no
    innovation)."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "h")
    out = g.dim("out")
    g.loss(g.linear(g.linear(h, g.dim("mid", width=1), "W_a"), out, "y_a"))
    g.loss(g.linear(h, out, "W_r"))
    return g


def test_an_innovation_below_a_sibling_on_some_ray_is_refused():
    """The lemma floors the sum at the certified read's own size: refused where a sibling (a fixed fan-out readout, no
    transposed use) exceeds it on some ray (depth here), certified where it is a top on every ray (break-it regression:
    `test_noncancellation_breakit`)."""
    d = derive_for(fresh_and_readout(), ADAM, INIT)
    reads = {op.output.name: (op, i) for op, i in reads_at(d.graph, "h")}
    pair, below = [reads["W_a"], reads["W_r"]], Mono.of(depth=F(-1, 2))
    assert noncancellation.certificate(d.graph, pair, [below, Mono()], d.scales, INIT) is None
    assert noncancellation.certificate(d.graph, pair, [Mono(), below], d.scales, INIT) == INNOVATION


def test_a_zero_init_reader_is_not_an_innovation():
    """Zero-init W_a, W_b have no random part: their reads certify nothing (the random readers' do)."""
    zero, random = (derive_for(two_readers(zero=z), ADAM, INIT) for z in (True, False))
    for d, found in ((zero, None), (random, INNOVATION)):
        reads = reads_at(d.graph, "h")
        assert noncancellation.certificate(d.graph, reads, level(reads), d.scales, INIT) == found


def two_users(use: str) -> Graph:
    """h = W x read by two uses: "readout", trained readouts of fixed fan-out (out x hidden); "conv", convolutions."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "h")
    out, mid, kernel = g.dim("out"), g.dim("mid", width=1), g.dim("kernel", base_size=3)
    for side in "ab":
        if use == "readout":
            g.loss(g.linear(h, out, f"W_{side}"))
        else:
            g.loss(g.linear(g.conv(h, mid, kernel, f"W_{side}"), out, f"y_{side}"))
    return g


@pytest.mark.parametrize("use", ["readout", "conv"])
def test_a_fixed_fan_out_or_a_convolution_is_no_innovation(use):
    """A fixed fan-out W^T g is a finite sum of W's columns weighted by g, which depends on W: no NETSOR⊤ matrix; a
    convolution repeats its kernel over positions. Neither certifies, at init either (two_readers' hidden maps do)."""
    d = derive_for(two_users(use), ADAM, INIT)
    reads = reads_at(d.graph, "h")
    assert [of(op).matrix_input(op, i) and kind_of(op.param) == "nn" for op, i in reads] == [False, False]
    assert noncancellation.certificate(d.graph, reads, level(reads), d.scales, INIT) is None
    assert d.noncancelled == {} and ("grad", "h") in gradient_attainment(d)[1]


def test_a_lookup_is_no_innovation():
    """A use marked a lookup (``embedding``, as the frontend records it) reads a table row: not a transposed use, the
    same map unmarked is."""
    d = derive_for(two_readers(), ADAM, INIT)
    reads = reads_at(d.graph, "h")
    assert [of(op).matrix_input(op, i) for op, i in reads] == [True, True]
    for op, _ in reads:
        op.attrs["embedding"] = {}
    assert [of(op).matrix_input(op, i) for op, i in reads] == [False, False]
    assert noncancellation.certificate(d.graph, reads, level(reads), d.scales, INIT) is None


@pytest.mark.parametrize("init", ["rescaled", "pretrained"])
def test_a_kept_or_pretrained_weight_is_no_innovation(init):
    """Hidden maps whose traced init is kept as is ("rescaled": not an i.i.d. zero-mean draw) or pretrained: no fresh
    Gaussian draw, not certified."""
    g = two_readers()
    if init == "pretrained":
        g.freeze("W_a", "W_b", pretrained=True)
    else:
        for side in "ab":
            g.params[f"W_{side}"].init_law = init
    d = derive_for(g, ADAM, INIT)
    reads = reads_at(d.graph, "h")
    assert noncancellation.certificate(d.graph, reads, level(reads), d.scales, INIT) is None
    assert d.noncancelled == {}


def test_a_grouped_use_is_a_transposed_use_a_fixed_fan_out_router_is_not():
    """moe_block's ln: the experts' grouped up / gate maps (members growing on both sides) are fresh transposed uses;
    the router (experts x d_model, its fan-out fixed in width) is not."""
    d = derive_for(moe_block(), ADAM, INIT)
    reads = {op.output.name: (op, i) for op, i in reads_at(d.graph, "ln")}
    gate, router = reads["W_gate"], reads["W_router"]
    assert gate[0].param.group_dims and of(gate[0]).matrix_input(*gate) and kind_of(gate[0].param) == "nn"
    assert of(router[0]).matrix_input(*router) and kind_of(router[0].param) != "nn"
    assert [noncancellation._fresh_transpose(*read, d.scales, INIT) for read in (gate, router)] == [True, False]


def contributions(width: int, seeds, opposite: float | None = None) -> list:
    """Per seed, each reader's executed backward contribution to h's gradient at init (`GraphModel`, drawn from that
    seed), the readouts' gradients random (``opposite`` c: two_readers(shared), the second readout's gradient -c times
    the first's)."""
    g = two_readers(shared=opposite is not None)
    d = derive_for(g, ADAM, INIT)
    rules, sizes = parameterize(d, ADAM), {"in": 6, "hidden": 8, "mid": 8, "out": 3}
    out = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = GraphModel(g, d, rules, Shape(sizes, {"width": width}, {}))
        (y_a, y_b), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(4, 8, 6)})
        seed_a = torch.randn_like(y_a)
        seed_b = torch.randn_like(y_b) if opposite is None else -opposite * seed_a
        ((y_a * seed_a).sum() + (y_b * seed_b).sum()).backward(retain_graph=True)
        h = recorded["h"][0]
        out.append([torch.autograd.grad(recorded[f"W_{side}"][0], h, recorded[f"W_{side}"][0].grad,
                                        retain_graph=True)[0] for side in "ab"])
    return out


def energies(parts: list) -> tuple[float, float, float]:
    """Summed over seeds: |a + b|^2, |a|^2 + |b|^2 and max(|a|^2, |b|^2)."""
    norms = [(float((a + b).square().sum()), float(a.square().sum()), float(b.square().sum())) for a, b in parts]
    return sum(w for w, _, _ in norms), sum(x + y for _, x, y in norms), sum(max(x, y) for _, x, y in norms)


# Siblings orthogonal in the limit: |a + b|^2 = (|a|^2 + |b|^2)(1 + c), c = 2 <a, b> / (|a|^2 + |b|^2) of mean 0.
# Calibration (`contributions` on held-out seeds 1000-1191, per width): c's std per seed is 0.056 at width 1, 0.030 at
# 4, 0.015 at 16 (~ 1 / sqrt(n), n = 4 x 8 x 8 x width coordinates); pooled over 6 seeds 0.056 / sqrt(6) = 0.023 at
# width 1 (0.021 measured): the margin is 3 sigma of the narrowest
SEEDS, MARGIN = range(6), 0.07


def uncancelled(parts: list) -> bool:
    """The sum's energy is its contributions' within `MARGIN`, and at least the largest one's (the innovation lemma's
    floor: the certified contribution's)."""
    whole, total, largest = energies(parts)
    return abs(whole / total - 1) <= MARGIN and whole >= largest


@pytest.mark.parametrize("width", [1, 4, 16])
def test_the_executed_innovation_does_not_cancel(width):
    """Certified site, executed at init: summed over seeds the siblings are orthogonal (`uncancelled`)."""
    assert uncancelled(contributions(width, SEEDS))


def test_a_shared_weight_can_cancel():
    """The construction can cancel, so `uncancelled` can fail: one W (and readout) read twice, the second readout's
    gradient the first's negated (W^T g - W^T g = 0) or halved and negated (half of it cancelled). The engine side:
    `test_a_shared_weight_stays_tied`."""
    exact, half = (contributions(4, SEEDS, opposite) for opposite in (1.0, 0.5))
    assert all(float(a.square().sum()) > 0 and torch.equal(a + b, torch.zeros_like(a)) for a, b in exact)
    assert all(torch.equal(2 * b, -a) for a, b in half)
    assert not uncancelled(exact) and not uncancelled(half)


def two_rays() -> Graph:
    """h = W x read by fresh W_a, W_b (hidden -> mid), each scaled down along its own axis (a, c) and added to a fresh
    map of x into its readout: W_a's contribution is the larger along c, W_b's along a, neither on every ray."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, g.dim("hidden", width=1), "h")
    out = g.dim("out")
    for side, axis in (("a", "a"), ("b", "c")):
        mid = g.dim(f"mid_{side}", width=1)
        low = g.scale(g.linear(h, mid, f"W_{side}"), Mono.of(**{axis: -1}), f"low_{side}")
        g.loss(g.linear(g.add(g.linear(x, mid, f"z_{side}"), low, f"sum_{side}"), out, f"y_{side}"))
    return g


def ray_energies(g: Graph, d, ratios: dict) -> tuple[float, list[float]]:
    """Summed over `SEEDS` at init: |h's gradient|^2 and each of W_a's, W_b's contributions' |.|^2."""
    rules, whole, parts = parameterize(d, ADAM), 0.0, [0.0, 0.0]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = GraphModel(g, d, rules, Shape({"in": 6, "hidden": 8, "mid_a": 8, "mid_b": 8, "out": 3}, ratios, {}))
        outs, recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(4, 8, 6)})
        sum((y * torch.randn_like(y)).sum() for y in outs).backward(retain_graph=True)
        h = recorded["h"][0]
        total = h.grad.clone()         # before the per-reader passes, whose retained gradients add to it
        a, b = (torch.autograd.grad(recorded[f"W_{s}"][0], h, recorded[f"W_{s}"][0].grad, retain_graph=True)[0]
                for s in "ab")
        assert torch.allclose(a + b, total, atol=1e-5)
        whole += float(total.square().sum())
        parts = [p + float(c.square().sum()) for p, c in zip(parts, (a, b))]
    return whole, parts


# |a + b|^2 / max(|a|^2, |b|^2) - 1 = the smaller's share + a cross term of mean 0. Calibration (held-out seeds
# 1000-1191, 32 pools of 6) at ratio 16 along a or c: the pooled sd is 0.003 at width 1, 0.002 at 4: 3 sigma
ENVELOPE_MARGIN = 0.01


@pytest.mark.parametrize("width", [1, 4])
def test_innovations_peaking_on_different_rays_certify_their_envelope(width, monkeypatch):
    """Two fresh innovations, each the larger contribution on its own ray: no single one is a top on every ray, their
    envelope is (`_innovation`). Executed along both rays, h's gradient keeps the larger contribution's energy, and the
    larger one is the one the derivation says."""
    sizes = {}

    def spy(graph, reads, found, scales, assumptions):
        sizes.update({op.param.name: size for (op, _), size in zip(reads, found)})
        return certify(graph, reads, found, scales, assumptions)
    certify, g = noncancellation.certificate, two_rays()
    monkeypatch.setattr(noncancellation, "certificate", spy)
    d = derive_for(g, ADAM, INIT)
    assert d.noncancelled == {("grad", "h"): INNOVATION}
    assert not sizes["W_a"].le(sizes["W_b"]) and not sizes["W_b"].le(sizes["W_a"])
    for axis in "ac":
        ratios = {"width": width, "a": 1, "c": 1} | {axis: 16}
        whole, parts = ray_energies(g, d, ratios)
        derived = [sizes[f"W_{s}"].value(ratios) for s in "ab"]
        assert parts.index(max(parts)) == derived.index(max(derived))
        assert whole >= (1 - ENVELOPE_MARGIN) * max(parts)
