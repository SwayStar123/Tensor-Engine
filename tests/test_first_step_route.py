"""`Route.first_step` and the grouped linear's against the executed path: first-step gains
(`validate.measure_first_step`, float64, hashed seeds) of the routed groups of `model_zoo.models.topk_moe` at k / N =
2 / 8 (normalised weights) and 1 / 4 (unnormalised), of `route.moe_block` with a softmax router and of the DeepSeek
replica's MoE block (`experiments.models.deepseek.MoE`, traced); the routed law against the executed route; the
exposure each expert's law carries; the refusals outside the law.
"""
import functools
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, parameterize
from tensor_engine.constants import act_derivative_abs, act_derivative_kurtosis, act_derivative_rms
from tensor_engine.exponents import ONE
from tensor_engine.errors import FirstStepRefused
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import mlp, topk_moe
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import route as route_module
from tensor_engine.primitives.grouped import GROUPED_BASE, grouped_block
from tensor_engine.primitives.route import GAUSSIAN_EXPERTS, MOE_BASE, ROUTED_FIRST_STEP, VALUES_FACTOR, moe_block
from tensor_engine.step_constants import (GradientLaw, PointMass, Stat, dense_columns, expected_l1,
                                          step_constants)
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from experiments.models.deepseek import MoE
from experiments.models.kimi import LatentMoE
from tests import bands
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict, sampling_sds

BATCH, SEQ = 4, 8
SEED_BLOCKS = (21, 22, 23)          # `hashed_seeds` blocks of the conformance claims: three independent seed sets
SEED_BLOCK = 24                     # of this file's other measurements
SEEDS = 64
SEQ_GROUPED = 16
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
# a vocabulary of distinct tokens at batch x seq: `ROUTED_FIRST_STEP`'s tokens are independent (repeats are co-selected)
VOCAB = 8192
# the model error of a gain (`route.ROUTED_FIRST_STEP`, findings 2026-12-08): the router's score gradient reads g
# independent of the selected member's output, which the final norm projects g off (todo R2); the final norm's
# statistic read at its mean (`NORM_STATISTIC_AT_MEAN`, todo R2) over-reads the experts' gradient energy by 6-8%
BUDGET = {"adam": 0.12, "sgd": 0.15}
# the conformance claim: the routed groups (the experts and the router). Below k / N = 1 / 8 the router's gain leaves
# the budget (todo R2), so no lower exposure is claimed for it
ROUTED = {"expert_up", "expert_down", "gate"}
# (top, members, normalised, seeds): 1 / 4 under SGD needs 128 seeds to resolve the router within its budget
VARIANTS = {"2/8 normalised": (2, 8, True, SEEDS), "1/4 unnormalised": (1, 4, False, 2 * SEEDS)}


def moe(variant):
    top, members, normalize, _ = VARIANTS[variant]
    return topk_moe(False, top=top, normalize=normalize, members=members)


def base(variant):
    top, members, _, _ = VARIANTS[variant]
    return {"vocab": VOCAB, "d_model": 32, "ff": 64, "experts": members, "topk": top}


def measure(graph, optimizer, sizes, groups=None, seeds=SEEDS, batch=BATCH, block=SEED_BLOCK, seq=SEQ, buffers=None):
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    return [measure_first_step(graph, optimizer, sizes, {}, batch=batch, seq=seq, seed=s, derivation=derivation,
                               groups=groups, buffers=buffers) for s in hashed_seeds(seeds, block)]


@functools.cache
def measured(optimizer, variant, block=SEED_BLOCKS[0]):
    return measure(moe(variant), OPTIMIZERS[optimizer], base(variant), seeds=VARIANTS[variant][3], block=block)


def predicted(optimizer, variant):
    return predict(moe(variant), OPTIMIZERS[optimizer], base(variant), {}, BATCH, SEQ)


def assert_routed(sc, ms, optimizer, routed=ROUTED):
    assert_gains_within(sc, ms, lambda key: key[0] in routed, lambda key: BUDGET[optimizer])


@pytest.mark.parametrize("block", SEED_BLOCKS)
@pytest.mark.parametrize(("optimizer", "variant"), [(o, v) for o in OPTIMIZERS for v in VARIANTS])
def test_routed_gains_match_the_executed_first_step(optimizer, variant, block):
    sc = predicted(optimizer, variant)
    assert ROUTED <= {name for name, _ in sc.params}
    assert {ROUTED_FIRST_STEP, GAUSSIAN_EXPERTS} <= set(sc.stated)
    assert_routed(sc, measured(optimizer, variant, block), optimizer)


@pytest.mark.parametrize("block", SEED_BLOCKS)
def test_experts_at_low_exposure_match_within_their_sampling_bands(block):
    """At k / N = 1 / 32 an expert keeps about one use per step: the sign step's root counts the uses off the selection
    and off the factors' zero atoms (relu's input and backward), exactly averaged over that count. Adam's experts' gains
    lie inside their calibrated bands, with no model budget."""
    graph, sizes = topk_moe(False, top=1, members=32), {"vocab": VOCAB, "d_model": 32, "ff": 64, "experts": 32,
                                                         "topk": 1}
    sc, ms = predict(graph, ADAM, sizes, {}, BATCH, SEQ), measure(graph, ADAM, sizes, block=block)
    experts = ("expert_up", "expert_down")
    for name in experts:
        gains = np.array([m.gain[(name, 0)] for m in ms])
        predicted_gain = sc.params[(name, 0)].gain
        assert abs(gains.mean() / predicted_gain - 1) <= bands.mean_rel(gains, predicted_gain, len(experts)), name


def test_the_sign_root_counts_the_uses_off_a_zero_atom():
    """E||G||_1 of G = Sum_u delta_u x_u with x = relu(z) (half its entries exactly 0) at a few uses, where the
    Gamma-matched root alone over-reads by 12% at one use: `expected_l1` against the law's own draws."""
    x = Stat(math.sqrt(0.5), abs_mean=1 / math.sqrt(2 * math.pi), kurt=6.0, atom=PointMass(0.5, zero=True))
    rng = np.random.default_rng(SEED_BLOCK)
    for uses in (2, 4, 32):
        law = GradientLaw(1, dense_columns(1, uses, x), 1.0, Stat(1.0), uses, x=x)
        draws = np.abs((rng.standard_normal((200_000, uses)) * np.maximum(rng.standard_normal((200_000, uses)), 0))
                       .sum(1))
        assert abs(draws.mean() / expected_l1(law) - 1) <= bands.mean_rel(draws, expected_l1(law), 3), uses


def test_a_relu_gradient_atom_holds_its_derivative_s_mass_and_a_dense_read_drops_it():
    """relu' is 0 on half its inputs: each hidden weight's gradient signal carries that zero atom (mass 1/2, not a
    union with the next layer's), and a matrix read of it (the input layer's x) none."""
    sc = predict(mlp(depth=3, biases=False), ADAM, {"in": 16, "hidden": 64, "out": 16}, {}, 8, 1)
    for name in ("W_in", "W_h1", "W_h2"):
        assert sc.params[(name, 0)].law.delta.atom.mass == pytest.approx(0.5, abs=1e-12), name
    assert sc.params[("W_out", 0)].law.delta.atom is None
    assert sc.params[("W_h1", 0)].law.x.atom.mass == pytest.approx(0.5, abs=1e-12)


ROUTER_BASE = {**MOE_BASE, "vocab": VOCAB}


@functools.cache
def softmax_router():
    """`moe_block` with a softmax router over the experts (its backward spreads off the selection: the logits' gradient
    is dense), SwiGLU experts and a shared expert."""
    graph = moe_block("softmax", shared_act="silu", normalize=False)
    return graph, measure(graph, ADAM, ROUTER_BASE, block=SEED_BLOCK + 1)


def test_a_softmax_router_matches_the_executed_first_step():
    graph, ms = softmax_router()
    sc = predict(graph, ADAM, ROUTER_BASE, {}, BATCH, SEQ)
    assert sc.params[("W_router", 0)].law.delta.member.over is None     # dense past the softmax
    assert sc.params[("W_down", 0)].law.delta.member.over.name == "experts"
    assert_routed(sc, ms, "adam", {"W_gate", "W_up", "W_down", "W_router"})


class ReplicaLM(nn.Module):
    """A replica's MoE block (``block(width, experts)``) as a pre-norm residual layer between an embedding and a
    readout."""

    def __init__(self, block, width: int, experts: int, vocab: int = VOCAB):
        super().__init__()
        self.embed, self.norm, self.final = nn.Embedding(vocab, width), nn.RMSNorm(width), nn.RMSNorm(width)
        self.moe, self.head = block(width, experts), nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        h = self.embed(idx)
        return self.head(self.final(h + self.moe(self.norm(h))))


@functools.cache
def replica(block):
    """The traced `ReplicaLM` of ``block``, its base sizes and its buffers (each block's zero selection bias)."""
    traced = trace(lambda width, experts: ReplicaLM(block, width, experts), lambda m: (torch.randint(0, VOCAB, (2, 8)),),
                   None, {"idx": "BT"}, axes={"width": (64, 128), "experts": (4, 8)}, objective=CROSS_ENTROPY)
    graph = traced.graph
    sizes = {d.name: d.base_size for d in graph.dims.values()}
    buffers = {op.attrs["buffer"]: torch.zeros(sizes[op.inputs[0].dims[0].name]) for op in graph.ops
               if "buffer" in op.attrs}
    return graph, sizes, buffers


def predict_loaded(graph, optimizer, sizes, buffers):
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    model = GraphModel(graph, d, parameterize(d, optimizer), Shape(sizes, _ratios_of({}), {}))
    for name, value in buffers.items():
        model.load_buffer(name, value)
    return step_constants(model, optimizer, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_the_deepseek_replicas_routed_group_matches_the_executed_first_step(optimizer):
    """DeepSeek's MoE (sqrt(softplus) scores, top-2 of 8 normalised x route_scale 1.5, its zero balancing bias, SwiGLU
    experts beside a shared expert): its experts and router."""
    graph, sizes, buffers = replica(MoE)
    sc = predict_loaded(graph, OPTIMIZERS[optimizer], sizes, buffers)
    ms = measure(graph, OPTIMIZERS[optimizer], sizes, block=SEED_BLOCK + 2, buffers=buffers)
    assert_routed(sc, ms, optimizer, {"moe.w_gate", "moe.w_up", "moe.w_down", "moe.router.weight"})


def test_the_kimi_replicas_routed_group_is_refused_before_its_route():
    """Kimi's LatentMoE: SiTU-GLU's gate a sigmoid(a) multiplies two maps of one tensor, which no first-step rule
    reads (in its experts and its shared experts alike)."""
    graph, sizes, buffers = replica(LatentMoE)
    with pytest.raises(FirstStepRefused, match="mul_1: mul reads mul and sigmoid_1 as independent"):
        predict_loaded(graph, ADAM, sizes, buffers)


def recorded_laws(monkeypatch, mutate=None):
    """Record every `route.routed_law` the rules read (``mutate``: replace it first)."""
    laws, law_of = [], route_module.routed_law

    def spy(op, sc):
        law = law_of(op, sc) if mutate is None else mutate(law_of(op, sc))
        laws.append(law)
        return law
    monkeypatch.setattr(route_module, "routed_law", spy)
    return laws


def test_the_law_selects_each_member_at_its_rules_exposure_off_the_base(monkeypatch):
    """At twice the base width (experts 8 -> 16, k fixed) the law's selection frequency k / N is the rules' `Exposure`
    evaluated there (its constant times its growth), and the experts' laws carry it (`Routed.selected`)."""
    graph = topk_moe(True, top=2, normalize=True, members=8)
    laws = recorded_laws(monkeypatch)
    sc = predict(graph, ADAM, base("2/8 normalised"), {"width": 2}, BATCH, SEQ)
    exposure = parameterize(derive_for(graph, ADAM), ADAM)["expert_down"].exposure
    assert exposure.scale != ONE
    expected = float(exposure.constant) * exposure.scale.value(_ratios_of({"width": 2}))
    assert expected == pytest.approx(1 / 8)
    assert laws[0].exposure == pytest.approx(expected)
    assert sc.params[("expert_down", 0)].law.delta.member.selected == laws[0].exposure


POSITIONS = 1 << 17          # executed positions: the factors' standard errors 0.1-1%
EXECUTED = {"2/8 normalised": lambda: moe("2/8 normalised"), "1/4 unnormalised": lambda: moe("1/4 unnormalised"),
            "softmax": lambda: moe_block("softmax", shared_act="silu", normalize=False),
            "softmax normalised": lambda: moe_block("softmax", shared_act="silu", normalize=True)}
SIZES = {"2/8 normalised": base("2/8 normalised"), "1/4 unnormalised": base("1/4 unnormalised"), "softmax": MOE_BASE,
         "softmax normalised": MOE_BASE}


def executed_factors(graph, ctx, law, rms, rho):
    """Per factor of ``law`` (values' and every path tensor's): per-position samples of sum_e f^2, |f|, f^4 and of
    sum_e f f' at a second position whose ranking entries correlate ``rho`` (the members' outputs shared), from the
    executed maps (`Primitive.run`) and `torch_ops.route` with autograd on Gaussian ranking entries and outputs."""
    from tensor_engine import torch_ops
    from tensor_engine.primitives import of
    from tensor_engine.primitives.route import executed_k, executed_scale
    route = next(op for op in graph.ops if op.kind == "route")
    n, k, scale = ctx.size(route.inputs[0].dims[0]), executed_k(route, ctx), executed_scale(route, ctx)
    gen = torch.Generator().manual_seed(SEED_BLOCK)
    ranking = torch.randn(POSITIONS, 1, n, generator=gen, dtype=torch.float64) * rms
    other = torch.randn(POSITIONS, 1, n, generator=gen, dtype=torch.float64) * rms
    y = torch.randn(POSITIONS, 1, n, 1, generator=gen, dtype=torch.float64)

    def run(r):
        r = r.clone().requires_grad_()
        values = y.clone().requires_grad_()
        tensors, x = {law.ranking: r}, r
        for c in reversed(law.chain):
            x = of(c).run(c, [x], None, ctx)
            x.retain_grad()
            tensors[c.output.name] = x
        torch_ops.route(x, values, k, route.attrs["normalize"], scale).sum().backward()
        grads = {name: t.grad.reshape(POSITIONS, n) for name, t in tensors.items()}
        grads[VALUES_FACTOR] = values.grad.reshape(POSITIONS, n)
        return grads
    first, second = run(ranking), run(rho * ranking + math.sqrt(1 - rho * rho) * other)
    return {name: {"ms": (f * f).mean(-1), "abs": f.abs().mean(-1), "m4": (f ** 4).mean(-1),
                   "cross": (f * second[name]).mean(-1)} for name, f in first.items()}


def z_scores(law, samples, rho, cross=True):
    """(statistic, factor) -> z of the law's value against the executed samples' mean (``cross``: the correlation's
    too)."""
    out = {}
    for name, f in law.factors.items():
        if f.ms == 0.0:
            continue
        s = samples[name]
        values = {"ms": f.ms, "abs": f.abs, "m4": f.kurt * f.ms ** 2}
        if cross:
            values["cross"] = float(f.correlation(np.array(rho))) * f.ms
        for stat, value in values.items():
            x = s[stat].numpy()
            se = max(x.std() / math.sqrt(len(x)), 1e-9 * abs(x.mean()))      # floor: a statistic exact per position
            out[stat, name] = (value - x.mean()) / se
    return out


@pytest.mark.parametrize("variant", EXECUTED)
def test_the_routed_law_matches_the_executed_route(monkeypatch, variant):
    """Every factor's E f^2, E|f|, E f^4 and its correlation at the rules' ranking correlation against the executed
    route over 2^17 positions (|z| < 4.5 over about 16 statistics); negative control: the values' factor of the other
    normalisation, which the same samples reject."""
    reads, law_of = [], route_module.routed_law

    def spy(op, sc):
        law = law_of(op, sc)
        reads.append((law, sc.ctx, sc.forward[law.ranking].rms))
        return law
    monkeypatch.setattr(route_module, "routed_law", spy)
    graph = EXECUTED[variant]()
    predict(graph, ADAM, SIZES[variant], {}, BATCH, SEQ)
    law, ctx, rms = reads[-1]
    rho = 1 / SIZES[variant]["vocab"]           # the ranking tensors' correlation between two positions the rules read
    samples = executed_factors(graph, ctx, law, rms, rho)
    z = z_scores(law, samples, rho)
    assert max(map(abs, z.values())) < 4.5, z
    route = next(op for op in graph.ops if op.kind == "route")
    entrywise, softmax = route_module._shape(route, list(law.chain), ctx)
    n, k = ctx.size(route.inputs[0].dims[0]), route_module.executed_k(route, ctx)
    other = route_module._exact(n, k, rms, not route.attrs["normalize"], entrywise, softmax, ctx, "flipped")
    scale = route_module.executed_scale(route, ctx)
    flipped = replace(law, factors={VALUES_FACTOR: route_module._scaled(other[0], scale)})
    assert max(map(abs, z_scores(flipped, samples, rho, cross=False).values())) > 20


def test_the_gain_gate_catches_expert_uses_read_as_every_position(monkeypatch):
    """Mutant: each expert used at all batch x seq positions with its selected weights' law (the factor's mean square
    over its selected positions only): the experts' gains rise by sqrt(N / k)."""
    def everywhere(law):
        f = law.factors[VALUES_FACTOR]
        return replace(law, factors={**law.factors, VALUES_FACTOR: replace(f, ms=f.ms / law.exposure)})
    recorded_laws(monkeypatch, everywhere)
    with pytest.raises(AssertionError, match="expert_(up|down)"):
        assert_routed(predicted("adam", "2/8 normalised"), measured("adam", "2/8 normalised"), "adam")


def test_the_gain_gate_catches_the_router_derivative_read_unselected(monkeypatch):
    """Mutant: the scores' path read off the law (`Routed.chain` empty), so the sigmoid's backward reads E sigma'(l)^2
    over all logits, not at the selected (largest) ones: the router's gain rises."""
    recorded_laws(monkeypatch, lambda law: replace(law, chain=()))
    with pytest.raises(AssertionError, match="gate"):
        assert_routed(predicted("adam", "1/4 unnormalised"), measured("adam", "1/4 unnormalised"), "adam")


def predict_biased(bias):
    """`routed_variant`'s first step with a selection bias whose executed buffer is ``bias``."""
    graph = routed_variant(selection_bias=True)
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(base("2/8 normalised"), _ratios_of({}), {}))
    model.load_buffer("balance", bias)
    return step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)


def test_a_selection_bias_equal_across_the_members_selects_as_the_scores():
    """Aux-free balancing's bias at init (zeros, or any constant) leaves the selection the scores': the first step is
    the unbiased one; a bias that differs across the members is refused."""
    plain = predict(routed_variant(), ADAM, base("2/8 normalised"), {}, BATCH, SEQ)
    for bias in (torch.zeros(8), torch.full((8,), 0.3)):
        assert {key: p.gain for key, p in predict_biased(bias).params.items()} == pytest.approx(
            {key: p.gain for key, p in plain.params.items()}, rel=1e-12)
    with pytest.raises(FirstStepRefused, match="selection bias differs across the members"):
        predict_biased(torch.linspace(-0.1, 0.1, 8))


def test_a_rank_reading_step_on_a_routed_gradient_is_refused():
    with pytest.raises(FirstStepRefused, match="misses its members' masks"):
        predict(moe("2/8 normalised"), MUON, base("2/8 normalised"), {}, BATCH, SEQ)


def routed_variant(bias=False, dropout=False, selection_bias=False):
    """`topk_moe` at 2 / 8 normalised with a per-member bias on the router's logits, a dropout on the experts' hidden
    units, or a selection bias (the buffer ``balance``)."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=8), g.dim("topk", base_size=2)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    logits = g.linear(x, experts, "gate")
    scores = g.act(g.bias(logits, "b_gate") if bias else logits, "sigmoid", "scores")
    hidden = g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "hidden")
    hidden = g.dropout(hidden, 0.1, "drop") if dropout else hidden
    h = g.add(h, g.route(scores, g.grouped(hidden, experts, d, "expert_down"), experts, topk, "routed",
                         normalize=True, selection_bias=selection_bias,
                         buffer="balance" if selection_bias else None), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize(("variant", "reason"), [
    ({"bias": True}, "not a random map's own rows"),        # the ranking tensor is not i.i.d. across the members
    ({"dropout": True}, "dropout.*declares no map of a gradient a route's selection supports"),
])
def test_a_route_outside_the_rules_is_refused(variant, reason):
    with pytest.raises(FirstStepRefused, match=reason):
        predict(routed_variant(**variant), ADAM, base("2/8 normalised"), {}, BATCH, SEQ)


# ----- a sum of routed paths, and grouped weights without a route -----------------------------------------------------

def two_paths():
    """One member-private map read by two paths whose sum the route weights: up -> relu -> down1 plus up -> tanh ->
    down2."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=8), g.dim("topk", base_size=2)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "gate"), "sigmoid", "scores")
    up = g.grouped(x, experts, ff, "up")
    values = g.add(g.grouped(g.act(up, "relu", "r1"), experts, d, "down1"),
                   g.grouped(g.act(up, "tanh", "r2"), experts, d, "down2"), "values")
    h = g.add(h, g.route(scores, values, experts, topk, "routed", normalize=True), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


def test_a_sum_of_routed_paths_keeps_its_member_factor():
    """The two paths' gradients at ``up`` carry one factor per member and use: their sum keeps it (heavy-tailed, not a
    Gaussian's kurtosis 3), so a rank-reading step on it is refused, not drawn as dense."""
    sc = predict(two_paths(), ADAM, base("2/8 normalised"), {}, BATCH, SEQ)
    delta = sc.params[("up", 0)].law.delta
    assert delta.member.over.name == "experts" and delta.kurt > 3 * 3
    with pytest.raises(FirstStepRefused, match="misses its members' masks"):
        predict(two_paths(), MUON, base("2/8 normalised"), {}, BATCH, SEQ)


def factor_moments(law):
    """The law's values' factor r: (kurtosis, E|r| / sqrt(E r^2))."""
    f = law.factors[VALUES_FACTOR]
    return f.kurt, f.abs / math.sqrt(f.ms)


def test_a_batched_group_and_a_sum_of_paths_keep_the_member_factor_moments(monkeypatch):
    """`within_member` against the law: a batched group's backward (topk_moe's expert_down, then the relu to
    expert_up's signal) and a sum of two such paths (`two_paths`' up) are the law's factor r times a Gaussian sum:
    kurtosis 3 E r^4 / (E r^2)^2 and E|.| / RMS = sqrt(2 / pi) E|r| / sqrt(E r^2), times the relu's derivative
    moments (`constants.act_derivative_*`) where one follows."""
    laws = recorded_laws(monkeypatch)
    sc = predicted("adam", "1/4 unnormalised")
    kurt, ratio = factor_moments(laws[-1])
    delta, hidden = sc.params[("expert_up", 0)].law.delta, sc.forward["expert_up"][0]
    relu = (act_derivative_kurtosis("relu", hidden.rms),
            act_derivative_abs("relu", hidden.rms) / act_derivative_rms("relu", hidden.rms))
    assert delta.kurt == pytest.approx(3 * kurt * relu[0], rel=1e-9)
    assert delta.abs / delta.rms == pytest.approx(math.sqrt(2 / math.pi) * ratio * relu[1], rel=1e-9)
    sc = predict(two_paths(), ADAM, base("2/8 normalised"), {}, BATCH, SEQ)
    kurt, ratio = factor_moments(laws[-1])
    delta = sc.params[("up", 0)].law.delta
    assert delta.kurt == pytest.approx(3 * kurt, rel=1e-9)
    assert delta.abs / delta.rms == pytest.approx(math.sqrt(2 / math.pi) * ratio, rel=1e-9)


def stacked(grouped: bool):
    """x -> heads x head_dim -> silu -> merged -> W_out: a broadcast grouped weight merged, or one linear map onto the
    merged dims (the same function at init: a stacked matrix)."""
    g = Graph()
    heads, head_dim, merged = g.dim("heads"), g.dim("head_dim", width=1), g.dim("merged", width=1)
    x = g.norm(g.linear(g.input("tokens", g.dim("vocab")), g.dim("d_model", width=1), "embed"), "ln")
    if grouped:
        h = g.reshape(g.act(g.grouped(x, heads, head_dim, "W"), "silu", "a"), (merged,), "merge")
    else:
        h = g.act(g.linear(x, merged, "W"), "silu", "a")
    g.loss(g.linear(h, g.dim("vocab_out"), "W_out"), CROSS_ENTROPY)
    return g


STACKED = {"vocab": 64, "d_model": 32, "heads": 4, "head_dim": 16, "merged": 64, "vocab_out": 64}


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_a_broadcast_grouped_weight_steps_as_its_stacked_matrix(optimizer):
    """Under an entrywise step a broadcast group of 4 members is its stacked (4 x 16) x 32 matrix: the gain, the step's
    size and the function-space step are the plain linear map's (`GradientLaw.members` in `ParamStep` and in
    `function_space`'s Jacobian fluctuation over the members' rows)."""
    opt = OPTIMIZERS[optimizer]
    a, b = (predict(stacked(grouped), opt, STACKED, {}, BATCH, SEQ) for grouped in (True, False))
    assert a.params[("W", 0)].law.members == 4 and b.params[("W", 0)].law.members == 1
    assert a.params[("W", 0)].gain == pytest.approx(b.params[("W", 0)].gain, rel=1e-9)
    assert a.params[("W", 0)].step_fro == pytest.approx(b.params[("W", 0)].step_fro, rel=1e-9)
    for name in ({"W"}, None):
        assert a.function_space(name) == pytest.approx(b.function_space(name), rel=1e-9)


GROUPED_SEEDS = 32
STEP_BUDGET = 0.02      # the model error of a grouped step's size: one member's law times the member count
GROUPED_BUDGET = {"adam": 0.12, "muon": 0.15}          # the step_constants convention for Adam / Muon gains


@functools.cache
def grouped_measured(optimizer):
    opt = {"adam": ADAM, "muon": MUON}[optimizer]
    groups = {name: [name] for name in ("W_q", "W_block")}
    return measure(grouped_block(), opt, GROUPED_BASE, groups, seeds=GROUPED_SEEDS, batch=2, block=SEED_BLOCK + 4,
                   seq=SEQ_GROUPED)


@pytest.mark.parametrize("optimizer", ["adam", "muon"])
def test_grouped_block_steps_match_the_executed_first_step(optimizer):
    """`grouped.grouped_block` (per-head broadcast and batched groups, no route): gains within the budget, the step's
    size within 2%. Its function-space rms over-reads (Adam 1.17-1.19, Muon 1.30-1.33; the dense W_o 0.93), the
    module docstring's lower bound failing for grouped weights (findings 2026-11-12): pinned, failing when it closes."""
    opt = {"adam": ADAM, "muon": MUON}[optimizer]
    sc, ms = predict(grouped_block(), opt, GROUPED_BASE, {}, 2, SEQ_GROUPED), grouped_measured(optimizer)
    assert_gains_within(sc, ms, lambda key: key[0] in ("W_q", "W_block"), lambda key: GROUPED_BUDGET[optimizer])
    k = sampling_sds(GROUPED_SEEDS, 2)
    failures = []
    for name in ("W_q", "W_block"):
        fro = np.array([m.step_fro[(name, 0)] for m in ms])
        ratio, se = sc.params[(name, 0)].step_fro / fro.mean(), fro.std() / fro.mean() / np.sqrt(len(fro))
        if k * se > STEP_BUDGET:
            failures.append((name, "underpowered", se))
        elif abs(ratio - 1) > STEP_BUDGET + k * se:
            failures.append((name, "off", ratio, se))
    assert not failures, failures
    for name in ("W_q", "W_block"):
        rms = np.array([m.rms[name] for m in ms])
        assert sc.function_space({name})["rms"] / rms.mean() > 1.1, name
