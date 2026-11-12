"""`Route.first_step` and the grouped linear's against the executed path: first-step gains
(`validate.measure_first_step`, float64, hashed seeds) of `model_zoo.models.topk_moe` at k / N = 2 / 8 (normalised
weights) and 1 / 4 (unnormalised), and of `route.moe_block` with a softmax router; the exposure each expert's law
carries; and `architecture_part` on a dense MLP against its routed twin, whose kappa ratio is Theorem S's
sqrt(exposure) (Adam) and exposure (SGD) once the uses are many and incoherent.
"""
import functools
from dataclasses import replace

import numpy as np
import pytest

from tensor_engine import ADAM, MUON, SGD, Graph, architecture_part, derive_for, parameterize
from tensor_engine.errors import FirstStepRefused
from tensor_engine.model_zoo.models import topk_moe
from tensor_engine.primitives import route as route_module
from tensor_engine.primitives.route import MOE_BASE, ROUTED_DRAW, WEIGHTS, moe_block
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict, sampling_sds
from tests.test_cross_arch import _dense_twin

BATCH, SEQ = 4, 8
SEED_BLOCK = 21                     # `hashed_seeds` block of this file
SEEDS = 64
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
# the model error of a gain: the router's score gradient <g, v_e> reads g independent of the selected member's own
# output, which the final norm projects g off (unnormalised weights: -9%, findings 2026-11-12); the Gamma-matched root
# of a member's masked, relu-sparse energies over-reads (+4% to +7%); SGD's dense parts read up to 10% low here, as on
# the dense twin
BUDGET = {"adam": 0.12, "sgd": 0.15}
# a norm gain's (the vector class, `step_constants` docstring: 0.5-0.94 of the measurement), as on the dense twin
GAPS = {("ln_f", 0)}
VARIANTS = {"2/8 normalised": (2, 8, True), "1/4 unnormalised": (1, 4, False)}


def moe(variant):
    top, members, normalize = VARIANTS[variant]
    return topk_moe(False, top=top, normalize=normalize, members=members)


def base(variant):
    top, members, _ = VARIANTS[variant]
    return {"vocab": 64, "d_model": 32, "ff": 64, "experts": members, "topk": top}


def measure(graph, optimizer, sizes, groups=None, seeds=SEEDS, batch=BATCH, block=SEED_BLOCK):
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    return [measure_first_step(graph, optimizer, sizes, {}, batch=batch, seq=SEQ, seed=s, derivation=derivation,
                               groups=groups) for s in hashed_seeds(seeds, block)]


@functools.cache
def measured(optimizer, variant):
    return measure(moe(variant), OPTIMIZERS[optimizer], base(variant))


def predicted(optimizer, variant):
    return predict(moe(variant), OPTIMIZERS[optimizer], base(variant), {}, BATCH, SEQ)


def assert_moe(sc, ms, optimizer):
    assert_gains_within(sc, ms, lambda key: True, lambda key: BUDGET[optimizer], gaps=GAPS)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_routed_gains_match_the_executed_first_step(optimizer, variant):
    sc = predicted(optimizer, variant)
    assert {("expert_up", 0), ("expert_down", 0), ("gate", 0)} <= set(sc.params)
    assert ROUTED_DRAW in sc.stated
    assert_moe(sc, measured(optimizer, variant), optimizer)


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


def drawn_laws(monkeypatch, mutate=None):
    """Record every `route.routed_law` the rules read (``mutate``: replace it first)."""
    laws, law_of = [], route_module.routed_law

    def spy(op, sc):
        law = law_of(op, sc) if mutate is None else mutate(law_of(op, sc))
        laws.append(law)
        return law
    monkeypatch.setattr(route_module, "routed_law", spy)
    return laws


@pytest.mark.parametrize("variant", VARIANTS)
def test_each_expert_is_exposed_at_the_rules_exposure(monkeypatch, variant):
    """The draw selects each member at the fraction its rules' `Exposure` gives (k / N at the base), and the expert
    signal's mean square carries it: ROUTE_BACKWARD_VALUES's c^2 E[sum_S w^2] / N of the routed output's."""
    laws = drawn_laws(monkeypatch)
    sc = predicted("adam", variant)
    assert len(laws) == 1
    derivation = derive_for(moe(variant), ADAM)
    exposure = parameterize(derivation, ADAM)["expert_down"].exposure
    assert exposure.constant == laws[0].exposure          # the base shape: the exposure's growth is 1
    top, members, _ = VARIANTS[variant]
    assert laws[0].exposure == top / members
    signal = sc.params[("expert_down", 0)].law.delta.rms ** 2 / sc.backward["routed"][0]
    assert signal == pytest.approx(laws[0].factors[WEIGHTS].ms)


def test_the_gain_gate_catches_expert_uses_read_as_every_position(monkeypatch):
    """Mutant: each expert used at all batch x seq positions with its selected weights' law (the factor's mean square
    over its selected positions only): the experts' gains rise by sqrt(N / k)."""
    def everywhere(law):
        f = law.factors[WEIGHTS]
        return replace(law, factors={**law.factors, WEIGHTS: replace(f, ms=f.ms / law.exposure)})
    drawn_laws(monkeypatch, everywhere)
    with pytest.raises(AssertionError, match="expert_(up|down)"):
        assert_moe(predicted("adam", "2/8 normalised"), measured("adam", "2/8 normalised"), "adam")


def test_the_gain_gate_catches_the_router_derivative_read_unselected(monkeypatch):
    """Mutant: the scores' path read off the draw (`Routed.chain` empty), so the sigmoid's backward reads E sigma'(l)^2
    over all logits, not at the selected (largest) ones: the router's gain rises."""
    drawn_laws(monkeypatch, lambda law: replace(law, chain=()))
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
