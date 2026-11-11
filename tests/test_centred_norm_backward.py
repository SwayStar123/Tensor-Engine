"""Centred (LayerNorm) backward, executed (`GraphModel`, torch autograd) against what the engine derives for it.

A centred norm annihilates an output cotangent constant over the features (and, up to eps, one along its output), so the
rule's reading (`layer_norm_backward`, read only under the stated `bounded centred share`) is exact in exponent only
outside those directions. Negative control: a graph that violates the premise still states it. Positive control: a
fresh random cotangent attains the claim's init formula (`LAYER_NORM_BACKWARD_LOWER_INIT`)."""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize, rules
from tensor_engine.assumptions import BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE
from tensor_engine.claims import LAYER_NORM_BACKWARD, RMS_NORM_BACKWARD
from tensor_engine.claims.attainment import InitStructure, Key, attains_table, gated
from tensor_engine.claims.core import claims_used
from tensor_engine.claims.positivity import LAYER_NORM_BACKWARD_LOWER_INIT, RMS_NORM_BACKWARD_LOWER_INIT
from tensor_engine.exponents import ONE
from tensor_engine.torch_model import GraphModel, Shape

WIDTHS = (64, 128, 256, 512, 1024)
BASE_WIDTH, EPS = 64, 1e-12


def graph_of(kind, head, eps=EPS):
    """x -> embed -> norm (no gain) -> head: a feature mean (constant cotangent), a mean of squares (cotangent along the
    output) or a linear readout (a fresh random cotangent)."""
    g = Graph()
    din, d, one = g.dim("din", base_size=8), g.dim("d", width=1), g.dim("one", base_size=1)
    y = g.norm(g.linear(g.input("x", din, encoding="dense"), d, "embed"), "ln", gain=False, kind=kind, eps=eps)
    if head == "mean":
        out = g.feature_reduce(y, d, one, "m", "mean", (-1,), True)
    elif head == "square":
        out = g.feature_reduce(g.mul(y, y, "sq"), d, one, "m", "mean", (-1,), True)
    else:
        out = g.linear(y, one, "head")
    g.loss(out)
    return g


def derivation_of(graph):
    d = derive_for(graph, ADAM)
    return d, parameterize(d, ADAM)


def measure(graph, width, seed, positions=4):
    """The norm's input h, its input gradient dx and output cotangent u, as executed."""
    d, rule = derivation_of(graph)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rule, Shape({"din": 8, "d": BASE_WIDTH, "one": 1}, {"width": width / BASE_WIDTH}, {}))
    model = model.double()
    (out,), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(2, positions, 8).double()})
    out.sum().backward()
    h, ln = recorded["embed"][0], recorded["ln"][0]
    return h.detach(), h.grad, ln.grad


def centred_ms(h):
    return (h - h.mean(-1, keepdim=True)).pow(2).mean(-1)


def passes_through(kind, head, width):
    """Per position |dx| / (|u| / RMS of the (centred, for LayerNorm) input)."""
    h, dx, u = measure(graph_of(kind, head), width, 0)
    ms = centred_ms(h) if kind == "layer" else h.pow(2).mean(-1)
    return (dx.norm(dim=-1) / (u.norm(dim=-1) / (ms + EPS).sqrt()))


@pytest.mark.parametrize("head", ["mean", "square"])
@pytest.mark.parametrize("width", WIDTHS)
def test_centred_norm_annihilates_a_constant_or_output_parallel_cotangent(head, width):
    assert passes_through("layer", head, width).max() < 1e-8


@pytest.mark.parametrize("head", ["mean", "square"])
def test_the_premise_is_stated_where_it_is_violated(head):
    stated = derivation_of(graph_of("layer", head))[0].stated
    assert BOUNDED_CENTRED_SHARE in stated and BOUNDED_RADIAL_SHARE in stated


@pytest.mark.parametrize("width", WIDTHS)
def test_rms_norm_keeps_a_constant_cotangent(width):
    # an RMS norm annihilates only the radial direction: a constant cotangent keeps ~all of its size at every width
    assert passes_through("rms", "mean", width).min() > 1 / 2


def test_rms_norm_states_the_radial_share_only():
    stated = derivation_of(graph_of("rms", "mean"))[0].stated
    assert BOUNDED_RADIAL_SHARE in stated and BOUNDED_CENTRED_SHARE not in stated


def test_a_random_cotangent_attains_the_claims_init_formula():
    # E ms(dx) (ms_c + eps) / ms(u) = 1 - (1 + r (2 - r)) / n per position, r = ms_c / (ms_c + eps)
    # (LAYER_NORM_BACKWARD_LOWER_INIT). Its deviation per draw is a share of a 2-dim projection: sd <= 2 / n, so the mean
    # over seeds (each averaging its positions) is within 4 sd = 8 / (n sqrt(seeds)).
    seeds, eps = 32, 1.0
    for n in WIDTHS:
        measured, predicted = [], []
        for seed in range(seeds):
            h, dx, u = measure(graph_of("layer", "linear", eps), n, seed)
            ms_c = centred_ms(h)
            r = ms_c / (ms_c + eps)
            measured.append((dx.pow(2).mean(-1) * (ms_c + eps) / u.pow(2).mean(-1)).mean().item())
            predicted.append((1 - (1 + r * (2 - r)) / n).mean().item())
        tolerance = 8 / (n * np.sqrt(seeds))
        assert abs(np.mean(measured) - np.mean(predicted)) < tolerance
        assert np.mean(measured) > 1 - 2 / n - tolerance


def backward_claims(kind):
    graph = graph_of(kind, "mean")
    d = derivation_of(graph)[0]
    op = next(op for op in graph.ops if op.kind == "norm")
    with claims_used() as used:
        rules.backward(op, [ONE], ONE, None, None, d.assumptions)
    return {claim.name for claim in used}


def test_the_backward_rule_reads_the_claim_of_its_norm_kind():
    assert backward_claims("layer") == {LAYER_NORM_BACKWARD.name}
    assert backward_claims("rms") == {RMS_NORM_BACKWARD.name}


@pytest.mark.parametrize("source, lower", [(LAYER_NORM_BACKWARD, LAYER_NORM_BACKWARD_LOWER_INIT),
                                           (RMS_NORM_BACKWARD, RMS_NORM_BACKWARD_LOWER_INIT)])
def test_attainment_of_the_backward_reading_is_its_own_lower_bound(source, lower):
    entries = {how_detail for key, how_detail in attains_table().items() if key[:3] == ("norm", "backward", source.name)}
    assert entries == {("lower", lower.name)}


@pytest.mark.parametrize("entries", [2, 4])
def test_the_init_reading_needs_three_centred_entries(entries):
    """Over two fixed entries span{1, y} is the whole space: the executed gradient is the eps residue and the init
    reading (constant 1 - 2/n = 0) is gated off; over four it holds."""
    g = Graph()
    d = g.dim("d", base_size=entries)
    y = g.norm(g.linear(g.input("x", g.dim("din", base_size=8), encoding="dense"), d, "embed"), "ln", gain=False,
               kind="layer", eps=EPS)
    g.loss(g.linear(y, g.dim("one", base_size=1), "head"))
    op = y.producer
    init = InitStructure(g, frozenset(), {name: False for name in g.tensors})
    key = Key("norm", "backward", "layer_norm_backward", 0, "in0: g-x0")
    how, _ = gated(key, attains_table()[key], lambda: init.met(op))
    assert how == ("lower" if entries >= 3 else "upper_only")
    d_, rule = derivation_of(g)
    torch.manual_seed(0)
    model = GraphModel(g, d_, rule, Shape({"din": 8, "d": entries, "one": 1}, {"width": 1.0}, {})).double()
    (out,), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(2, 4, 8).double()})
    out.sum().backward()
    h, u = recorded["embed"][0], recorded["ln"][0].grad
    ratio = h.grad.norm(dim=-1) / (u.norm(dim=-1) / centred_ms(h.detach()).sqrt())
    assert (ratio.max() < 1e-3) if entries < 3 else (ratio.min() > 0.1)
