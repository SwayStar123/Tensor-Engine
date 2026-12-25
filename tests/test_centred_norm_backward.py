"""Centred (LayerNorm) backward, executed (`GraphModel`, torch autograd) against what the engine derives for it.

A centred norm annihilates an output cotangent constant over the features (one along its output it shrinks to the eps
scale), so the rule's reading (`layer_norm_backward`) is exact in exponent only outside those directions, and its
attainment is conditional on the stated `bounded centred share`, never a proved lower bound. Negative control: a graph
that violates the premise states it and classifies the attainment as conditional. Positive control: a fresh random
cotangent attains the shipped first-step coefficient (`Norm.first_step`, `LAYER_NORM_BACKWARD_LOWER_INIT`)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, constants, derive_for, parameterize, rules, torch_ops
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE,
                                      FIXED_NORM_GROUP_ENTRIES)
from tensor_engine.bounds import UPPER, bounds as one_sided
from tensor_engine.claims import L2_NORM_BACKWARD, LAYER_NORM_BACKWARD, RMS_NORM_BACKWARD
from tensor_engine.claims.attainment import InitStructure, Key, Reading, Symbolic, attains_table, gated, sym
from tensor_engine.claims.core import claims_used
from tensor_engine.exponents import ONE, Mono
from tensor_engine.frontend import trace
from tensor_engine.graph import Count, Reduction
from tensor_engine.nondegeneracy import RowInfo, row_status
from tensor_engine.onset import zero_at_init
from tensor_engine.primitives.base import ANY
from tensor_engine.primitives.norm import Norm
from tensor_engine.solve import resolve_assumptions, unattained_gradients, unattained_paths
from tensor_engine.errors import FirstStepRefused
from tensor_engine.step_constants import Stat, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tests import bands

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


def measure(graph, width, seed, positions=4, derived=None):
    """The norm's input h, its input gradient dx and output cotangent u, as executed."""
    d, rule = derived or derivation_of(graph)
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


def classification(graph):
    """The shipped attainment classification of the graph's norm backward at init (`attains_table`, `gated`)."""
    op = next(op for op in graph.ops if op.kind == "norm")
    init = InitStructure(graph, frozenset(), {name: False for name in graph.tensors}, Assumptions())
    key = Key("norm", "backward", f"{op.attrs['norm_kind']}_norm_backward", 0, "in0: g-x0")
    return gated(key, attains_table()[key], lambda: init.met(op))


@pytest.mark.parametrize("head", ["mean", "square"])
def test_the_violated_premise_is_stated_and_the_attainment_is_only_conditional_on_it(head):
    graph = graph_of("layer", head)
    assert BOUNDED_CENTRED_SHARE in derivation_of(graph)[0].stated
    assert classification(graph) == ("conditional", f"{LAYER_NORM_BACKWARD.name} given {BOUNDED_CENTRED_SHARE.name}")


@pytest.mark.parametrize("width", WIDTHS)
def test_rms_norm_keeps_a_constant_cotangent(width):
    # an RMS norm shrinks only the radial direction (to the eps scale): a constant cotangent keeps ~all of its size
    assert passes_through("rms", "mean", width).min() > 1 / 2


@pytest.mark.parametrize("kind", ["rms", "l2"])
def test_uncentred_norm_states_the_radial_share_in_the_original_order(kind):
    graph = graph_of(kind, "mean")
    op = next(op for op in graph.ops if op.kind == "norm")
    assert Norm.assumes == (BOUNDED_RADIAL_SHARE,)
    assert Norm().stated(op) == (BOUNDED_RADIAL_SHARE, BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE)
    stated = derivation_of(graph)[0].stated
    assert BOUNDED_RADIAL_SHARE in stated and BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE in stated
    assert BOUNDED_CENTRED_SHARE not in stated


def test_centred_norm_states_the_centred_share_only():
    stated = derivation_of(graph_of("layer", "linear"))[0].stated
    assert BOUNDED_CENTRED_SHARE in stated
    assert BOUNDED_RADIAL_SHARE not in stated and BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE not in stated


def first_step_coefficient(graph, h):
    """The shipped first-step backward factor squared (`Norm.first_step`: ms(dx) / ms(u)) at the input's RMS (no row
    law: m read at its mean)."""
    op = next(op for op in graph.ops if op.kind == "norm")
    context = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: h.shape[-1], multiplier=lambda op: 1.0,
                                                  init_scale=lambda op: 1.0), state=lambda assumption: None)
    rule = Norm().first_step(op, [Stat(h.pow(2).mean().sqrt().item())], None, context)
    return rule.backward(Stat(1.0))[0].rms ** 2


@pytest.mark.parametrize("width", [64, 256])
def test_a_random_cotangent_attains_the_shipped_first_step_coefficient(width):
    """At eps >> ms the centred coefficient's removed share is (1 + r (2 - r)) / n ~ 1 / n, the RMS one's r (2 - r) / n
    ~ 0. Over 128 seeds the measured-to-coefficient ratio's band (`bands.ratio_rel`, paired draws) holds the centred
    coefficient and excludes the RMS one, which omits the 1 / n."""
    seeds, eps = 128, 1e3
    graphs = {kind: graph_of(kind, "linear", eps) for kind in ("layer", "rms")}
    derived = derivation_of(graphs["layer"])
    measured, shipped, rms = [], [], []
    for seed in range(seeds):
        h, dx, u = measure(graphs["layer"], width, seed, derived=derived)
        measured.append((dx.pow(2).mean(-1) / u.pow(2).mean(-1)).mean().item())
        shipped.append(first_step_coefficient(graphs["layer"], h))
        rms.append(first_step_coefficient(graphs["rms"], h))
    assert abs(np.mean(measured) / np.mean(shipped) - 1) < bands.ratio_rel(measured, shipped, 1.0, tests=2)
    assert abs(np.mean(measured) / np.mean(rms) - 1) > bands.ratio_rel(measured, rms, 1.0, tests=2)


@pytest.mark.parametrize("width", [64, 256])
def test_the_shipped_first_step_coefficient_removes_the_radial_share(width):
    """At eps << ms, r (2 - r) = 1 - (eps / (ms + eps))^2 is 1 to rounding: the shipped coefficient removes 2 / n, one
    omitting the radial share 1 / n. Per position the measurement is set against `Norm.first_step` at that position's
    RMS (no Jensen gap across positions). The 256 seeds' mean lies within its band of 1; the radial-free coefficient
    misses by ~1 / n, outside it."""
    seeds = 256
    graph = graph_of("layer", "linear")
    derived = derivation_of(graph)
    ratios = []
    for seed in range(seeds):
        h, dx, u = measure(graph, width, seed, derived=derived)
        measured = (dx.pow(2).mean(-1) / u.pow(2).mean(-1)).flatten()
        shipped = torch.tensor([first_step_coefficient(graph, position) for position in h.reshape(-1, width)])
        ratios.append((measured / shipped).mean().item())
    mean, band = np.mean(ratios), bands.mean(ratios, tests=2)
    assert abs(mean - 1) < band
    assert abs(mean * (1 - 2 / width) / (1 - 1 / width) - 1) > band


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


@pytest.mark.parametrize("source, shares", [
    (LAYER_NORM_BACKWARD, (BOUNDED_CENTRED_SHARE,)), (RMS_NORM_BACKWARD, (BOUNDED_RADIAL_SHARE,)),
    (L2_NORM_BACKWARD, (BOUNDED_RADIAL_SHARE,))])
def test_the_backward_reading_is_attained_only_conditionally_on_its_share(source, shares):
    """Basis: the exact-in-exponent claim itself, never the uncorrelated-cotangent init constant (`*_lower_init`)."""
    entries = {how_detail for key, how_detail in attains_table().items() if key[:3] == ("norm", "backward", source.name)}
    assert entries == {("conditional", f"{source.name} given " + "; ".join(share.name for share in shares))}


@pytest.mark.parametrize("entries", [2, 4])
def test_the_conditional_reading_needs_three_centred_entries(entries):
    """Over two fixed entries span{1, y} is the whole space, so the share premise cannot hold and the executed
    gradient is the eps residue; over four entries the reading remains conditional on the centred share."""
    g = Graph()
    d = g.dim("d", base_size=entries)
    y = g.norm(g.linear(g.input("x", g.dim("din", base_size=8), encoding="dense"), d, "embed"), "ln", gain=False,
               kind="layer", eps=EPS)
    g.loss(g.linear(y, g.dim("one", base_size=1), "head"))
    assert classification(g)[0] == ("conditional" if entries >= 3 else "upper_only")
    if entries < 3:
        d_, rule = derivation_of(g)
        torch.manual_seed(0)
        model = GraphModel(g, d_, rule, Shape({"din": 8, "d": entries, "one": 1}, {"width": 1.0}, {})).double()
        (out,), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(2, 4, 8).double()})
        out.sum().backward()
        h, u = recorded["embed"][0], recorded["ln"][0].grad
        assert (h.grad.norm(dim=-1) / (u.norm(dim=-1) / centred_ms(h.detach()).sqrt())).max() < 1e-3


def fixed_norm_graph(kind, entries, groups=1, gain=False, bypass=False, objective=None):
    g = Graph()
    d = g.dim("d", base_size=entries * groups)
    h = g.linear(g.input("x", g.dim("din", base_size=8), encoding="dense"), d, "embed.weight")
    over = Reduction.of(g, (d,), "norm", groups=groups)
    y = g.norm(h, f"{kind}_norm", gain=gain, kind=kind, over=over, eps=EPS)
    head = g.dim("one", base_size=1) if objective is None else g.dim("classes", base_size=2)
    g.loss(g.linear(g.add(h, y, "bypass") if bypass else y, head, "head.weight"), objective)
    return g


def norm_backward_status(graph, a):
    """The real backward rule's symbolic reading classified by the witness-row reader."""
    op = next(op for op in graph.ops if op.kind == "norm")
    params = rules.ParamScales(sym("sigma"), None) if op.param is not None else None
    found = Symbolic().run(op, "backward", None, a, params, (True,))
    assert found
    form = tuple(Reading(tuple(tuple(Key(op.kind, "backward", c, i, f.role) for c, i in factor)
                               for factor in f.factors), f.instances) for f in found)
    init = InitStructure(graph, *zero_at_init(graph), Assumptions())
    row = RowInfo(0, "norm input gradient", "update", "Dshared", op.inputs[0].name, op.output.name, "norm", False,
                  cites=(form,), holds=init.met(op))
    return row_status(row)[0]


@pytest.mark.parametrize("kind, entries, enough", [
    ("layer", 2, False), ("layer", 3, True), ("rms", 1, False), ("rms", 2, True),
    ("l2", 1, False), ("l2", 2, True)])
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("gain", [False, True])
def test_small_norm_statistics_are_upper_bounds_in_both_attainment_readers(kind, entries, enough, groups, gain):
    """Fixed LayerNorm/GroupNorm pairs and RMS/L2 singletons lack a tangent; the next size restores conditional
    attainment. Check the witness row, weak updates, and reported gradient bounds, with and without a gain."""
    graph = fixed_norm_graph(kind, entries, groups, gain)
    d = derive_for(graph, ADAM)
    norm = next(op for op in graph.ops if op.kind == "norm")
    weak, tensors = unattained_gradients(graph, d.assumptions, set())
    assert norm_backward_status(graph, d.assumptions) == ("conditional" if enough else "upper_only")
    assert ("embed.weight" in weak) == (not enough)
    assert (norm.inputs[0] in tensors) == (not enough)
    assert "head.weight" not in weak and norm.output not in tensors
    bounds = one_sided(d, d, "width", None)
    for key in (("param", "embed.weight"), ("grad", norm.inputs[0].name)):
        if enough:
            assert key not in bounds
        else:
            assert bounds[key].side == UPPER
    assert (d.attained_own["embed.weight"] is not None) == enough
    if gain:
        assert norm.param.name not in weak


@pytest.mark.parametrize("kind, entries", [("layer", 2), ("rms", 1), ("l2", 1)])
def test_an_independent_attained_path_keeps_the_upstream_update_attained(kind, entries):
    graph = fixed_norm_graph(kind, entries, bypass=True)
    d = derive_for(graph, ADAM)
    assert norm_backward_status(graph, d.assumptions) == "upper_only"
    assert "embed.weight" not in unattained_gradients(graph, d.assumptions, set())[0]
    assert ("param", "embed.weight") not in one_sided(d, d, "width", None)
    assert d.attained_own["embed.weight"] is not None


@pytest.mark.parametrize("kind", ["layer", "rms", "l2"])
@pytest.mark.parametrize("gain", [False, True])
@pytest.mark.parametrize("groups", [1, 2])
def test_single_entry_centred_norm_is_a_structural_zero(kind, gain, groups):
    graph = fixed_norm_graph(kind, 1, groups=groups, gain=gain)
    op = next(op for op in graph.ops if op.kind == "norm")
    primitive, centred = Norm(), kind == "layer"
    assert primitive.forward_zero(op, [False], False) == centred
    assert primitive.backward_zero(op, [False], False) == ([centred], centred if gain else None)
    assert primitive.changes(op, [True], [False], [False], True, False) == (not centred)
    assert (ANY in primitive.invariance(op, set(), [set()])[0]) == centred
    assert zero_at_init(graph)[1][op.output.name] == centred
    x = torch.full((1, 1, groups), 2.0, dtype=torch.float64, requires_grad=True)
    weight = torch.full((groups,), 1.7, dtype=torch.float64, requires_grad=True) if gain else None
    y = torch_ops.norm(x, (-1,), weight, kind=kind, eps=0.5, split=(2, groups) if groups > 1 else None)
    variables = (x, weight) if gain else (x,)
    grads = torch.autograd.grad(y.sum(), variables)
    assert (torch.count_nonzero(y) == 0).item() == centred
    assert all((torch.count_nonzero(grad) == 0).item() == centred for grad in grads)


@pytest.mark.parametrize("kind", ["layer", "rms", "l2"])
def test_backward_attainment_of_a_growing_statistic_needs_no_count(kind):
    g = Graph()
    x = g.input("x", g.dim("d", width=1))
    g.loss(g.norm(x, "norm", gain=False, kind=kind), CROSS_ENTROPY)
    assert classification(g)[0] == "conditional"
    assert x not in unattained_gradients(g, rules.Assumptions(), set())[1]


@pytest.mark.parametrize("kind", ["layer", "rms", "l2"])
@pytest.mark.parametrize("groups", [1, 2])
def test_a_declared_one_entry_group_stays_unattained_and_states_no_premise(kind, groups):
    """The negative control of the undeclared-extent premise: a known count decides, the premise is never stated."""
    graph = fixed_norm_graph(kind, 1, groups=groups)
    if kind == "layer":
        graph.freeze("head.weight")  # a one-entry LayerNorm is the constant 0: the head's gradient is exactly zero
    d = derive_for(graph, ADAM)
    assert classification(graph)[0] == "upper_only"
    assert FIXED_NORM_GROUP_ENTRIES not in d.stated
    assert all(FIXED_NORM_GROUP_ENTRIES not in stated for stated in d.param_stated.values())


@pytest.mark.parametrize("kind", ["layer", "rms", "l2"])
def test_a_fixed_group_of_undeclared_extent_is_attained_under_a_stated_premise(kind):
    """An undeclared fixed extent (a traced head_dim) is no known small count: the change through it is attained on the
    premise, stated on the parameters upstream of the norm."""
    g = Graph()
    d_model = g.dim("d")
    h = g.linear(g.input("x", g.dim("din", base_size=8), encoding="dense"), d_model, "embed.weight")
    g.loss(g.linear(g.norm(h, "norm", gain=False, kind=kind), g.dim("one", base_size=1), "head.weight"))
    d = derive_for(g, ADAM)
    assert classification(g)[0] == "conditional"
    assert norm_backward_status(g, d.assumptions) == "conditional"
    assert h not in unattained_gradients(g, d.assumptions, set())[1]
    assert "embed.weight" not in unattained_gradients(g, d.assumptions, set())[0]
    assert FIXED_NORM_GROUP_ENTRIES in d.stated
    assert FIXED_NORM_GROUP_ENTRIES in d.param_stated["embed.weight"]
    assert FIXED_NORM_GROUP_ENTRIES not in d.param_stated["head.weight"]


@pytest.mark.parametrize("kind", ["layer", "rms", "l2"])
def test_a_declared_unit_dim_times_an_undeclared_one_is_attained_under_the_premise(kind):
    g = Graph()
    unit, free = g.dim("unit", base_size=1), g.dim("free")
    h = g.linear(g.input("x", g.dim("din", base_size=8), encoding="dense"), (unit, free), "embed.weight")
    over = Reduction.of(g, (unit, free), "norm")
    g.loss(g.linear(g.norm(h, "norm", gain=False, kind=kind, over=over), g.dim("one", base_size=1), "head.weight"))
    d = derive_for(g, ADAM)
    assert classification(g)[0] == "conditional"
    assert h not in unattained_gradients(g, d.assumptions, set())[1]
    assert FIXED_NORM_GROUP_ENTRIES in d.param_stated["embed.weight"]


@pytest.mark.parametrize("kind, positions, enough", [
    ("layer", 1, False), ("layer", 3, True), ("rms", 1, False), ("rms", 2, True),
    ("l2", 1, False), ("l2", 2, True)])
def test_the_count_includes_fixed_positions_inside_each_group(kind, positions, enough):
    g = Graph()
    d = g.dim("channels", base_size=2)
    x = g.input("x", d)
    over = Reduction.of(g, (d, Count(ONE, positions)), "norm", executed=((2, 1), 3), groups=2)
    out = g.norm(x, "norm", gain=False, kind=kind, over=over)
    g.loss(out)
    assert classification(g)[0] == ("conditional" if enough else "upper_only")
    # the backward edge into x (a centred group of one entry is identically zero: x then gets no gradient at all)
    assert ((id(out.producer), 0) in unattained_paths(g, rules.Assumptions(), set()).edges) == (not enough)


@pytest.mark.parametrize("scale", [None, Mono.of(width=1), Mono.of(width=-1)])
def test_a_count_expression_with_unfixed_leaves_is_upper_only(scale):
    g = Graph()
    d = g.dim("channels", base_size=2)
    x = g.input("x", d)
    g.counts.position_extents[("x", 1)] = (4, scale)
    over = Reduction.of(g, (d, Count(ONE, ("input", "x", 1))), "norm", executed=((2, 1), 3), groups=2)
    g.loss(g.norm(x, "norm", gain=False, kind="layer", over=over))
    assert classification(g)[0] == "upper_only"
    assert x in unattained_gradients(g, rules.Assumptions(), set())[1]


class FixedSpatialGroupNorm(torch.nn.Module):
    def __init__(self, width, height, spatial_width):
        super().__init__()
        self.embed = torch.nn.Conv2d(3, width, 1, bias=False)
        self.project = torch.nn.Conv2d(width, 2, 1, bias=False)
        self.norm = torch.nn.GroupNorm(2, 2, affine=False)
        self.head = torch.nn.Linear(2, 3, bias=False)

    def forward(self, image):
        return self.head(torch.relu(self.norm(self.project(self.embed(image)))).mean((2, 3)))


@pytest.mark.parametrize("spatial, enough", [((4, 4), True), ((2, 1), False)])
def test_traced_fixed_spatial_group_norm_gates_both_attainment_readers(spatial, enough):
    """One fixed channel per group: traced position expressions alone decide whether a tangent remains."""
    traced = trace(lambda width: FixedSpatialGroupNorm(width, *spatial),
                   lambda model: (torch.randn(2, 3, *spatial),), (8, 16), {"image": "BCHW"})
    graph = traced.graph
    op = next(op for op in graph.ops if op.kind == "norm")
    over = op.attrs["over"]
    counts = [e for e in over.extents if isinstance(e, Count)]
    assert over.size == ONE and over.groups == 2
    assert len(counts) == 2 and all(e.scale == ONE and isinstance(e.expr, tuple) for e in counts)
    assumptions = resolve_assumptions(graph, rules.Assumptions())
    assert classification(graph)[0] == ("conditional" if enough else "upper_only")
    assert norm_backward_status(graph, assumptions) == ("conditional" if enough else "upper_only")
    assert (op.inputs[0] in unattained_gradients(graph, assumptions, set())[1]) == (not enough)


# ----- a shared mean of the centred entries (`Along.mean`, a `laws.Image`'s) ------------------------------------------
MEAN_WIDTH, MEAN_EPS = 256, 0.5


def mean_model(fn=None, shift=None):
    """tokens -> embed -> W1 -> [fn] -> [+ shift] -> LayerNorm(eps comparable to its statistic) -> head."""
    g = Graph()
    din, d, out = g.dim("din", base_size=16), g.dim("d", width=1), g.dim("out", base_size=4)
    h = g.linear(g.linear(g.input("tokens", din), d, "embed"), d, "W1")
    if fn is not None:
        h = g.act(h, fn, name="phi")
    if shift is not None:
        h = g.offset(h, "shifted", value=shift)
    g.loss(g.linear(g.norm(h, "ln", gain=False, kind="layer", eps=MEAN_EPS), out, "head"), CROSS_ENTROPY)
    derivation, rule = derivation_of(g)
    return GraphModel(g, derivation, rule, Shape({"din": 16, "d": MEAN_WIDTH, "out": 4}, {"width": 1.0}, {}))


def mean_constants(fn=None, shift=None):
    return step_constants(mean_model(fn, shift), ADAM, batch=8, seq_len=1, betas=DEFAULT_BETAS)


@pytest.mark.parametrize("shift", [0.02, 1.0])
def test_layer_norm_first_step_is_invariant_to_a_constant_shift_of_its_input(shift):
    """LayerNorm(x + c) is LayerNorm(x): centring removes the shared mean, so the rule's output statistics and the
    gradient it hands x are those of the unshifted graph."""
    plain, shifted = mean_constants(), mean_constants(shift=shift)
    assert shifted.forward["shifted"][0].along.mean > 0
    a, b = plain.forward["ln"][0], shifted.forward["ln"][0]
    assert (b.rms, b.rho, b.rho_across, b.kurt) == pytest.approx((a.rms, a.rho, a.rho_across, a.kurt), rel=1e-9)
    assert shifted.backward["W1"][0] == pytest.approx(plain.backward["W1"][0], rel=1e-9)


@pytest.mark.parametrize("fn", ["tanh", "sigmoid", "gelu", "softplus", "relu"])
def test_layer_norm_first_step_reads_the_central_moments_of_an_activations_output(fn):
    """phi(z) with E phi != 0: the statistic is phi's variance, the output's kurtosis its central one, and the
    backward's 1 / (m + eps) reads that statistic, all from the Gaussian moments E phi^k (`constants.act_moment`)."""
    constants_ = mean_constants(fn)
    z = constants_.forward["W1"][0].rms
    m1, m2, m3, m4 = (constants.act_moment(fn, k, z) for k in (1, 2, 3, 4))
    variance = (m2 - m1 ** 2) * (1 - 1 / MEAN_WIDTH)
    out = constants_.forward["ln"][0]
    assert out.rms == pytest.approx(math.sqrt(variance / (variance + MEAN_EPS)), rel=1e-9)
    central = m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4
    assert out.kurt == pytest.approx(central / (m2 - m1 ** 2) ** 2, rel=1e-4)
    # the backward keeps all but O(1 / n) (the constant and radial directions) of 1 / (m + eps)
    kept = constants_.backward["phi"][0] / constants_.backward["ln"][0] * (variance + MEAN_EPS)
    assert 1 - 4 / MEAN_WIDTH <= kept <= 1


@pytest.mark.parametrize("fn", ["sigmoid", "gelu", "tanh"])
def test_layer_norm_forward_law_centres_an_activations_mean(fn):
    """The centred mean square of phi(z) is its variance (E phi^2 - (E phi)^2)(1 - 1/n), and two positions correlate by
    the centred kernel, both from the same Gaussian moments the activation's own law reads."""
    laws = mean_model(fn).predicted_rms(4, with_rho=True)
    z, (rms, rho), (out, rho_out) = laws["W1"][0][0], laws["phi"][0], laws["ln"][0]
    mean, second = constants.act_moment(fn, 1, z), constants.act_moment(fn, 2, z)
    assert rms ** 2 == pytest.approx(second, rel=1e-9)
    variance = (second - mean ** 2) * (1 - 1 / MEAN_WIDTH)
    assert out == pytest.approx(math.sqrt(variance / (variance + MEAN_EPS)), rel=1e-9)
    assert rho_out == pytest.approx((rho * second - mean ** 2) / (second - mean ** 2), rel=1e-9, abs=1e-12)


def stream_model(fns=("gelu",), p=None):
    """embed -> x; x + W2 gelu(W1 LayerNorm(x)) [dropped at rate p] -> LayerNorm (a second block's), or the sum of two
    activations' outputs where ``fns`` has two."""
    g = Graph()
    din, d, out = g.dim("din", base_size=16), g.dim("d", width=1), g.dim("out", base_size=4)
    x = g.linear(g.input("tokens", din), d, "embed")
    if len(fns) == 2:
        total = g.add(*(g.act(g.linear(x, d, "W" + fn), fn, name=fn) for fn in fns), "sum")
    else:
        branch = g.linear(g.act(g.linear(g.norm(x, "ln0", kind="layer"), d, "W1"), fns[0], name="phi"), d, "W2")
        total = g.add(x, branch if p is None else g.dropout(branch, p, "drop"), "sum")
    g.loss(g.linear(g.norm(total, "ln", gain=False, kind="layer", eps=MEAN_EPS), out, "head"), CROSS_ENTROPY)
    derivation, rule = derivation_of(g)
    return GraphModel(g, derivation, rule, Shape({"din": 16, "d": MEAN_WIDTH, "out": 4}, {"width": 1.0}, {}))


@pytest.mark.parametrize("p", [None, 0.1])
def test_layer_norm_reads_a_residual_stream_of_zero_mean_writes_as_centred(p):
    """x + [dropout] W2 phi(W1 LN(x)): every summand is odd in a fresh draw, so its mean is exactly 0 though no rule
    carries one, and both readings centre it by 1 - 1/n alone."""
    model = stream_model(p=p)
    laws = model.predicted_rms(4, with_rho=True)
    variance = laws["sum"][0][0] ** 2 * (1 - 1 / MEAN_WIDTH)
    expected = math.sqrt(variance / (variance + MEAN_EPS))
    assert laws["ln"][0][0] == pytest.approx(expected, rel=1e-9)
    if p is None:       # the dropped stream's first step is refused for its atom, as on any norm
        constants_ = step_constants(model, ADAM, batch=8, seq_len=4, betas=DEFAULT_BETAS)
        assert constants_.forward["ln"][0].rms == pytest.approx(expected, rel=1e-9)


def test_a_mask_keeps_its_inputs_mean_and_third_moment():
    """Inverted dropout at keep rate q: E y = E x and E y^3 = E x^3 / q^2 against an RMS grown by 1 / sqrt(q)."""
    g = Graph()
    din, d, out = g.dim("din", base_size=16), g.dim("d", width=1), g.dim("out", base_size=4)
    h = g.act(g.linear(g.input("tokens", din), d, "W1"), "sigmoid", name="phi")
    g.loss(g.linear(g.dropout(h, 0.25, "drop"), out, "head"), CROSS_ENTROPY)
    derivation, rule = derivation_of(g)
    model = GraphModel(g, derivation, rule, Shape({"din": 16, "d": MEAN_WIDTH, "out": 4}, {"width": 1.0}, {}))
    forward = step_constants(model, ADAM, batch=8, seq_len=1, betas=DEFAULT_BETAS).forward
    x, y = forward["phi"][0], forward["drop"][0]
    assert y.along.mean * y.rms == pytest.approx(x.along.mean * x.rms, rel=1e-12)
    assert y.third * y.rms ** 3 == pytest.approx(x.third * x.rms ** 3 / 0.75 ** 2, rel=1e-12)


def test_layer_norm_refuses_a_shared_mean_no_reading_derives():
    """sigmoid(a) + softplus(b): the sum has a mean neither the forward law nor the statistics carry, so both readings
    refuse where they would centre it as zero-mean."""
    model = stream_model(("sigmoid", "softplus"))
    with pytest.raises(FirstStepRefused, match="ln: its entries' shared mean is not derived"):
        model.predicted_rms(4, with_rho=True)
    with pytest.raises(FirstStepRefused, match="ln: its entries' shared mean is not derived"):
        step_constants(model, ADAM, batch=8, seq_len=1, betas=DEFAULT_BETAS)
