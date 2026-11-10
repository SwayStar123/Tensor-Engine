"""Non-cancellation certificates (`noncancellation`): co-leading attained gradient contributions read on disjoint
coordinates of the summed tensor cannot cancel, so the gradient there is attained, not tied (`solve._summed_rest`);
coefficients do not move."""
from dataclasses import replace
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, noncancellation
from tensor_engine.noncancellation import NONCANCEL_DISJOINT_SUPPORT, Certificate
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import of
from tensor_engine.solve import gradient_attainment
from tensor_engine.torch_model import GraphModel, Shape

SUPPORT = Certificate("disjoint support", NONCANCEL_DISJOINT_SUPPORT)
UNCANCELLED = "attained part not cancelled"
FIRST = (F(0), F(1, 2))
SECOND, OVERLAPPING = (F(1, 2), F(1)), (F(1, 4), F(3, 4))
BASE = {"in": 6, "fused": 8, "half_a": 4, "half_b": 4, "out_a": 3, "out_b": 3}


def two_slices(second) -> Graph:
    """h = W x read by two slices (the first half, and ``second``), each through its own trained readout."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("fused", width=1), "h")
    for side, kept in (("a", FIRST), ("b", second)):
        part = g.slice(h, (g.dim(f"half_{side}", width=1),), f"part_{side}", select={0: kept})
        g.loss(g.linear(part, g.dim(f"out_{side}"), f"y_{side}"))
    return g


def uncertified(graph: Graph, monkeypatch):
    """The derivation with no certificate read."""
    with monkeypatch.context() as patch:
        patch.setattr(noncancellation, "certificate", lambda reads: None)
        return derive_for(graph, ADAM)


def stated(d, name: str):
    return next((s for s in d.stated if s.name == name), None)


def test_disjoint_slices_certify_the_sum_and_drop_its_statement(monkeypatch):
    """Two consumers reading disjoint halves of h: tied without the certificate, attained with it; only that
    statement moves."""
    graph = two_slices(SECOND)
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
    d = derive_for(two_slices(OVERLAPPING), ADAM)
    assert d.noncancelled == {}
    assert {("grad", "h"), ("param", "h")} <= gradient_attainment(d)[1]
    assert "h's gradient" in stated(d, UNCANCELLED).statement


def test_regions_are_the_executed_index_maps():
    """`Reshape.read_region` from its attrs: a select keeps its fraction, a slice recording no selection is unknown."""
    g = two_slices(SECOND)
    first, second = (g.tensors[f"part_{side}"].producer for side in "ab")
    assert first.kind == "reshape" and first.inputs[0] is g.tensors["h"]
    regions = [of(op).read_region(op, 0) for op in (first, second)]
    assert regions == [{-1: FIRST}, {-1: SECOND}]
    unknown = Graph()
    part = unknown.slice(unknown.input("x", unknown.dim("a", width=1), encoding="dense"),
                         (unknown.dim("b", width=1),), "part")
    assert of(part.producer).read_region(part.producer, 0) is None
    assert noncancellation.certificate([(first, 0), None]) is None


@pytest.mark.parametrize("width", [1, 2, 3])
def test_the_executed_contributions_have_disjoint_support(width):
    """On the executed graph (`GraphModel`), each slice's backward contribution to h's gradient is supported on its
    own half, and the two add up to h's gradient: ||sum||^2 = sum of ||each||^2."""
    torch.manual_seed(width)
    g = two_slices(SECOND)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE, {"width": width}, {}))
    (y_a, y_b), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(2, 5, 6)})
    ((y_a * torch.randn_like(y_a)).sum() + (y_b * torch.randn_like(y_b)).sum()).backward()
    h = recorded["h"][0]
    whole = h.grad.clone()          # before the per-slice backward passes, whose retained gradient adds to it
    parts = [torch.autograd.grad(recorded[f"part_{side}"][0], h, recorded[f"part_{side}"][0].grad,
                                 retain_graph=True)[0] for side in "ab"]
    assert h.shape[-1] == 8 * width
    assert all(bool(p.ne(0).any()) for p in parts)
    assert not bool((parts[0].ne(0) & parts[1].ne(0)).any())
    assert torch.equal(parts[0] + parts[1], whole)
    assert torch.equal(whole.square(), parts[0].square() + parts[1].square())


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
