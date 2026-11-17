"""`Route.first_step` and the grouped linear's against the executed path: first-step gains
(`validate.measure_first_step`, float64, hashed seeds) of `model_zoo.models.topk_moe` at k / N = 2 / 8 (normalised
weights) and 1 / 4 (unnormalised), and of `route.moe_block` with a softmax router; the exposure each expert's law
carries; and `architecture_part` on a dense MLP against its routed twin, whose kappa ratio is Theorem S's
sqrt(exposure) (Adam) and exposure (SGD) once the uses are many and incoherent.
"""
import functools
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, architecture_part, derive_for, parameterize
from tensor_engine.constants import act_derivative_abs, act_derivative_kurtosis, act_derivative_rms
from tensor_engine.exponents import ONE
from tensor_engine.errors import FirstStepRefused
from tensor_engine.model_zoo.models import topk_moe
from tensor_engine.primitives import route as route_module
from tensor_engine.primitives.grouped import GROUPED_BASE, grouped_block
from tensor_engine.primitives.route import GAUSSIAN_EXPERTS, MOE_BASE, ROUTED_FIRST_STEP, VALUES_FACTOR, moe_block
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict, sampling_sds
from tests.test_cross_arch import _dense_twin

BATCH, SEQ = 4, 8
SEED_BLOCK = 21                     # `hashed_seeds` block of this file
SEEDS = 64
SEQ_GROUPED = 16
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
# the model error of a gain: the router's score gradient <g, v_e> reads g independent of the selected member's own
# output, which the final norm projects g off (unnormalised weights: -9%, findings 2026-11-12); the Gamma-matched root
# of a member's masked, relu-sparse energies over-reads (+4% to +7%); SGD's dense parts read up to 10% low here, as on
# the dense twin
BUDGET = {"adam": 0.12, "sgd": 0.15}
# a norm gain's (the vector class, `step_constants` docstring: 0.5-0.94 of the measurement), as on the dense twin
GAPS = {("ln_f", 0)}
VARIANTS = {"2/8 normalised": (2, 8, True), "1/4 unnormalised": (1, 4, False), "1/32 unnormalised": (1, 32, False)}
# the low-exposure gaps (`route.ROUTED_FIRST_STEP`): at k / N = 1 / 32 on 32 positions the experts read +18-21% and the router
# +26% (the Gamma-matched root over few kept uses of a relu-sparse input; the router's own-output share)
LOW_EXPOSURE = {"1/32 unnormalised": {("expert_up", 0), ("expert_down", 0), ("gate", 0)}}


def moe(variant):
    top, members, normalize = VARIANTS[variant]
    return topk_moe(False, top=top, normalize=normalize, members=members)


def base(variant):
    top, members, _ = VARIANTS[variant]
    return {"vocab": 64, "d_model": 32, "ff": 64, "experts": members, "topk": top}


def measure(graph, optimizer, sizes, groups=None, seeds=SEEDS, batch=BATCH, block=SEED_BLOCK, seq=SEQ):
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    return [measure_first_step(graph, optimizer, sizes, {}, batch=batch, seq=seq, seed=s, derivation=derivation,
                               groups=groups) for s in hashed_seeds(seeds, block)]


@functools.cache
def measured(optimizer, variant):
    return measure(moe(variant), OPTIMIZERS[optimizer], base(variant))


def predicted(optimizer, variant):
    return predict(moe(variant), OPTIMIZERS[optimizer], base(variant), {}, BATCH, SEQ)


def assert_moe(sc, ms, optimizer, variant=None):
    gaps = GAPS | LOW_EXPOSURE.get(variant, set())
    assert_gains_within(sc, ms, lambda key: True, lambda key: BUDGET[optimizer], gaps=gaps)


@pytest.mark.parametrize(("optimizer", "variant"), [(o, v) for o in OPTIMIZERS for v in VARIANTS
                                                   if v not in LOW_EXPOSURE or o == "adam"])
def test_routed_gains_match_the_executed_first_step(optimizer, variant):
    sc = predicted(optimizer, variant)
    assert {("expert_up", 0), ("expert_down", 0), ("gate", 0)} <= set(sc.params)
    assert {ROUTED_FIRST_STEP, GAUSSIAN_EXPERTS} <= set(sc.stated)
    assert_moe(sc, measured(optimizer, variant), optimizer, variant)


@functools.cache
def measured_long(variant):
    return measure(moe(variant), ADAM, base(variant), seeds=24, batch=32, block=SEED_BLOCK + 5)


@pytest.mark.parametrize("variant", ["2/8 normalised", "1/32 unnormalised"])
def test_low_exposure_excess_grows_with_the_batch(variant):
    """At 256 positions the k / N = 1 / 32 experts and router over-read further (+40% / +45%: a token-read router keeps
    a member's uses on its few tokens, which the kept-use count misses): pinned as gaps, while 2 / 8 holds."""
    sc = predict(moe(variant), ADAM, base(variant), {}, 32, SEQ)
    assert_moe(sc, measured_long(variant), "adam", variant)


@functools.cache
def softmax_router():
    """`moe_block` with a softmax router over the experts (its backward spreads off the selection: the logits' gradient
    is dense), SwiGLU experts and a shared expert."""
    graph = moe_block("softmax", shared_act="silu", normalize=False)
    return graph, measure(graph, ADAM, MOE_BASE, block=SEED_BLOCK + 1)


def test_a_softmax_router_matches_the_executed_first_step():
    graph, ms = softmax_router()
    sc = predict(graph, ADAM, MOE_BASE, {}, BATCH, SEQ)
    assert sc.params[("W_router", 0)].law.delta.member.over is None     # dense past the softmax
    assert sc.params[("W_down", 0)].law.delta.member.over.name == "experts"
    assert_moe(sc, ms, "adam")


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
    assert laws[0].exposure == pytest.approx(expected) == 1 / 8
    assert sc.params[("expert_down", 0)].law.delta.member.selected == laws[0].exposure


POSITIONS = 1 << 17          # executed positions: the factors' standard errors 0.1-1%
EXECUTED = {"2/8 normalised": lambda: moe("2/8 normalised"), "1/4 unnormalised": lambda: moe("1/4 unnormalised"),
            "softmax": lambda: moe_block("softmax", shared_act="silu", normalize=False),
            "softmax normalised": lambda: moe_block("softmax", shared_act="silu", normalize=True)}
SIZES = {"2/8 normalised": base("2/8 normalised"), "1/4 unnormalised": base("1/4 unnormalised"), "softmax": MOE_BASE,
         "softmax normalised": MOE_BASE}
RHO = 1 / 64                 # the ranking tensors' correlation between two positions the rules read (1 / vocab)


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
    samples = executed_factors(graph, ctx, law, rms, RHO)
    z = z_scores(law, samples, RHO)
    assert max(map(abs, z.values())) < 4.5, z
    route = next(op for op in graph.ops if op.kind == "route")
    entrywise, softmax = route_module._shape(route, list(law.chain), ctx)
    n, k = ctx.size(route.inputs[0].dims[0]), route_module.executed_k(route, ctx)
    other = route_module._exact(n, k, rms, not route.attrs["normalize"], entrywise, softmax, ctx, "flipped")
    scale = route_module.executed_scale(route, ctx)
    flipped = replace(law, factors={VALUES_FACTOR: route_module._scaled(other[0], scale)})
    assert max(map(abs, z_scores(flipped, samples, RHO, cross=False).values())) > 20


def test_the_gain_gate_catches_expert_uses_read_as_every_position(monkeypatch):
    """Mutant: each expert used at all batch x seq positions with its selected weights' law (the factor's mean square
    over its selected positions only): the experts' gains rise by sqrt(N / k)."""
    def everywhere(law):
        f = law.factors[VALUES_FACTOR]
        return replace(law, factors={**law.factors, VALUES_FACTOR: replace(f, ms=f.ms / law.exposure)})
    recorded_laws(monkeypatch, everywhere)
    with pytest.raises(AssertionError, match="expert_(up|down)"):
        assert_moe(predicted("adam", "2/8 normalised"), measured("adam", "2/8 normalised"), "adam")


def test_the_gain_gate_catches_the_router_derivative_read_unselected(monkeypatch):
    """Mutant: the scores' path read off the law (`Routed.chain` empty), so the sigmoid's backward reads E sigma'(l)^2
    over all logits, not at the selected (largest) ones: the router's gain rises."""
    recorded_laws(monkeypatch, lambda law: replace(law, chain=()))
    with pytest.raises(AssertionError, match="gate"):
        assert_moe(predicted("adam", "1/4 unnormalised"), measured("adam", "1/4 unnormalised"), "adam")


def test_a_selection_bias_is_read_at_zero_and_stated():
    """The executed route takes no bias and aux-free balancing starts at zero: the first step is the unbiased one."""
    def biased(graph):
        next(op for op in graph.ops if op.kind == "route").attrs["selection_bias"] = True
        return graph
    plain = predicted("adam", "2/8 normalised")
    sc = predict(biased(moe("2/8 normalised")), ADAM, base("2/8 normalised"), {}, BATCH, SEQ)
    assert route_module.ZERO_SELECTION_BIAS in sc.stated and route_module.ZERO_SELECTION_BIAS not in plain.stated
    assert {key: p.gain for key, p in sc.params.items()} == {key: p.gain for key, p in plain.params.items()}


def test_a_rank_reading_step_on_a_routed_gradient_is_refused():
    with pytest.raises(FirstStepRefused, match="misses its members' masks"):
        predict(moe("2/8 normalised"), MUON, base("2/8 normalised"), {}, BATCH, SEQ)


def routed_variant(bias=False, dropout=False):
    """`topk_moe` at 2 / 8 normalised with a per-member bias on the router's logits, or a dropout on the experts'
    hidden units."""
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
                         normalize=True), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    return g


@pytest.mark.parametrize(("variant", "reason"), [
    ({"bias": True}, "not a random map's own rows"),        # the ranking tensor is not i.i.d. across the members
    ({"dropout": True}, "dropout.*declares no map of a gradient a route's selection supports"),
])
def test_a_route_outside_the_rules_is_refused(variant, reason):
    with pytest.raises(FirstStepRefused, match=reason):
        predict(routed_variant(**variant), ADAM, base("2/8 normalised"), {}, BATCH, SEQ)


# ----- Theorem S: a dense MLP against its routed twin -----------------------------------------------------------------

def _model(graph, optimizer, sizes):
    derivation = derive_for(graph, optimizer)
    return GraphModel(graph, derivation, parameterize(derivation, optimizer),
                      Shape(sizes, _ratios_of({"width": 1.0}), {}))


TWIN = {"vocab": 64, "d_model": 32, "ff": 64, "experts": 4, "topk": 1}
PAIRS = {"expert_up": "W_up", "expert_down": "W_down"}


def twin():
    """k = 1 of N = 4 normalised: each position's selected expert has weight 1, so a member's Jacobian at the positions
    it is selected at is the dense layer's (Theorem S's s_h = 1 per member)."""
    return topk_moe(False, top=1, normalize=True, members=4)


def kappa_ratios(optimizer, sizes, batch):
    """Per expert group, its kappa over its dense match's over the members (`architecture_part`)."""
    part = architecture_part(_model(_dense_twin(stream=False), optimizer, sizes), _model(twin(), optimizer, sizes),
                             optimizer, betas=DEFAULT_BETAS, batch=batch, seq_len=SEQ)
    out = {}
    for routed, dense in PAIRS.items():
        group = part.groups[routed]
        assert [m.name for m in group.matches] == [dense] and isinstance(group.kappa, float)
        out[routed] = group.kappa / group.matches[0].kappa / sizes["experts"]
    return out


@functools.cache
def measured_twins(optimizer):
    return (measure(twin(), OPTIMIZERS[optimizer], TWIN, {name: [name] for name in PAIRS}, block=SEED_BLOCK + 2),
            measure(_dense_twin(stream=False), OPTIMIZERS[optimizer], TWIN, {name: [name] for name in PAIRS.values()},
                    block=SEED_BLOCK + 3))


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_the_architecture_part_kappa_ratio_matches_the_executed_first_steps(optimizer):
    """kappa is determined on the routed twin, and its ratio to the dense match's is the measured aligned steps'
    within twice the gain budget (a ratio of two) and the sampling margin."""
    routed, dense = measured_twins(optimizer)
    k = sampling_sds(SEEDS, 2 * len(PAIRS))
    for name, ratio in kappa_ratios(OPTIMIZERS[optimizer], TWIN, BATCH).items():
        a, b = (np.array([m.aligned[n] for m in ms]) for n, ms in ((name, routed), (PAIRS[name], dense)))
        se = np.hypot(a.std() / a.mean(), b.std() / b.mean()) / np.sqrt(SEEDS)
        assert abs(ratio * TWIN["experts"] * b.mean() / a.mean() - 1) <= 2 * BUDGET[optimizer] + k * se, name


@pytest.mark.parametrize(("optimizer", "power"), [("adam", 0.5), ("sgd", 1.0)])
def test_the_routed_kappa_carries_theorem_s_exposure(optimizer, power):
    """With s_h = 1 per member, kappa_h / (N kappa_g) is e^(1/2) for Adam's sign step and e for SGD (Theorem S, the
    sqrt(B_g) in Adam's kappa) once the uses are many and incoherent: a vocabulary of 4096 (few repeated tokens, whose
    shared part adds coherently over K / V pairs for the dense layer and K e / V for a member) and K e = 128 selected
    uses (Adam's root mean over them at 1 - O(1 / (K e)) of its square root)."""
    exposure = TWIN["topk"] / TWIN["experts"]
    for name, ratio in kappa_ratios(OPTIMIZERS[optimizer], {**TWIN, "vocab": 4096}, 64).items():
        assert ratio == pytest.approx(exposure ** power, rel=0.01), name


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
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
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
    g.loss(g.linear(h, g.dim("vocab_out"), "W_out"))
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
    for name in ("W_q", "W_block"):
        fro = np.array([m.step_fro[(name, 0)] for m in ms])
        se = fro.std() / fro.mean() / np.sqrt(len(fro))
        assert abs(sc.params[(name, 0)].step_fro / fro.mean() - 1) <= 0.02 + k * se
        rms = np.array([m.rms[name] for m in ms])
        assert sc.function_space({name})["rms"] / rms.mean() > 1.1, name
