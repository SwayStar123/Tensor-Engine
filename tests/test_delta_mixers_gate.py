"""Delta-rule mixers' decay gates along width against the Tensor Programs limit (task 133): Gated DeltaNet's per-head
gate (width -> heads, heads grow) and Kimi Delta Attention's per-channel decay through a fixed-rank bottleneck,
f_up(f_down(h)) with f_down: width -> rank and f_up: rank -> heads x dk (heads grow, head dims and rank fixed).

KDA's code c = f_down h is fixed-size, so #174's cut (`solve._backward_sweep`) stops at c any change built through a
weight's transpose. It removes nothing here: f_up reads c itself (fixed fan-in), W_out's input change is also built
around c (through q, k, v), and h is upstream of c, so h's change is built through f_down^T (share 1). f_down takes
the readout's rule (muP's n^-1), f_up the input layer's. The cut's reading of f_down (nothing built through its
transpose: the CLT init n^-1/2) takes the limit out of its bounded domain."""
from tensor_engine.objectives import CROSS_ENTROPY
from dataclasses import replace
from fractions import Fraction as F

import pytest

from experiments.tp_engine_check import base_lr
from tensor_engine import (ADAFACTOR, ADAM, MUON, SGD, SHAMPOO, SOAP, Assumptions, Graph, Mono, Propagation, derive_for,
                           limit_reference, parameterize)
from tensor_engine.assumptions import EPS_DAMPED_ONSET, GradientScale
from tensor_engine.exponents import ONE
from tensor_engine.onset import orders
from tensor_engine.provenance import built_parts
from tensor_engine.solve import above_somewhere, evaluate_resolved
from tests.cached import cache
from tests.delta_mixer_helpers import coefficients

BASE = {"in": 8, "d": 16, "heads": 4, "dk": 8, "dv": 4, "hv": 16, "out": 8, "rank": 4}
STEPS = 3
DECAY_PATH = {"f_down", "f_up", "decay"}
W = Mono.of(width=1)


def mixer(channel: bool, clamp: bool = False) -> Graph:
    """`DeltaRule.conformance_graph`'s read with heads growing at fixed head dims; the decay through KDA's fixed-rank
    bottleneck (``channel``) or GDN's per-head projection; q and k clamped as `F.normalize` (``clamp``)."""
    g = Graph()
    d_in, d, heads = g.dim("in"), g.dim("d", width=1), g.dim("heads", width=1)
    dk, dv, hv, out, rank = g.dim("dk"), g.dim("dv"), g.dim("hv", width=1), g.dim("out"), g.dim("rank")
    h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), d, "W_in"), "h")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2", clamp=clamp)
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2", clamp=clamp)
    v = g.linear(h, (heads, dv), "W_v")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    pre = g.linear(g.linear(h, rank, "f_down"), (heads, dk), "f_up") if channel else g.linear(h, (heads,), "a_proj")
    o = g.delta_rule(q, k, v, g.act(pre, "bounded_decay", "decay"), beta, "o")
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), out, "W_out"), CROSS_ENTROPY)
    return g


def limit(d, opt, rules=None, steps=STEPS):
    """The limit's rows of ``d`` (trained under ``rules``, default its own)."""
    return limit_reference(d, BASE, lr=base_lr(d.graph, opt), rules=rules, steps=steps, robust=0, virtual=32,
                           sample=128).rows


@cache
def derived(channel: bool, opt):
    return derive_for(mixer(channel), opt)


@cache
def engine_rows(channel: bool, opt):
    return limit(derived(channel, opt), opt)


def real(rows) -> list:
    return [(r.quantity, r.name, r.step, r.engine, r.tp) for r in rows if r.kind == "real"]


def stated(d) -> set[str]:
    return {name for name, items in d.param_stated.items() if EPS_DAMPED_ONSET in items}


def eps_readings(d, opt) -> dict:
    """Each parameter with an eps: (its training-scale gradient, every other reading of its run), read apart from
    `solve.eps_readings`: the init scale (evaluated at ``d``'s rules) and each step of the undamped and damped onset
    recurrences, aligned and not (no fused slices here). The recurrences are `onset.orders`' memoised on ``d``."""
    training = d.assumptions.gradient_scale is GradientScale.TRAINING
    scale = GradientScale.INIT if training else GradientScale.TRAINING
    other = evaluate_resolved(d.graph, d.scales, replace(d.assumptions, gradient_scale=scale), d.evaluated_factors)
    runs = (orders(d, opt, damping=False), orders(d, opt))
    return {n: (r.grad if training else other.params[n].grad,
                [other.params[n].grad if training else r.grad,
                 *(step[n] for run in runs for step in (*run.grad, *run.lower.grad) if step[n] is not None)])
            for n, r in d.params.items()
            if r.mu is not None and opt.eps(r, ONE) is not None}


def check_eps_sizes(d, opt) -> set[str]:
    """`solve.size_eps`'s rule on ``d``: each eps at or below its training-scale gradient and its damped recurrence's
    aligned fixed point, `EPS_DAMPED_ONSET` stated exactly where a reading is below it. Returns those below their
    training-scale gradient."""
    read, fixed = eps_readings(d, opt), orders(d, opt).grad[-1]
    eps = {n: d.params[n].eps_gradient for n in read}
    assert read and all(eps[n].le(trained) and (fixed.get(n) is None or eps[n].le(fixed[n]))
                        for n, (trained, _) in read.items())
    assert stated(d) == {n for n, (_, others) in read.items() if any(not eps[n].le(g) for g in others if g is not None)}
    return {n for n, (trained, _) in read.items() if eps[n] != trained}


@pytest.mark.parametrize("opt", [SGD, ADAM], ids=lambda o: o.name)
def test_the_kda_bottleneck_takes_the_readouts_and_the_input_layers_rules(opt):
    """f_down's input change is built through f_down^T (share 1: the cut removes nothing a weight reads along width),
    so f_down's rule is the readout W_out's (muP's n^-1 init) and f_up's the input layer W_in's. Both steps' step-1
    gradients are below their trained ones by n^-1/2: under SGD an onset, the peak the trained gradient (no issue);
    under Adam the damped loop they close stays there (`solve.size_eps`), so their eps alone differs from the matched
    layers'."""
    d = derived(True, opt)
    assert d.unresolved == []
    run = orders(d, opt)
    for n in ("f_down", "f_up"):
        r = d.params[n]
        assert above_somewhere(r.grad, run.at("grad", n, 1)) and opt.step_gradient(r) == r.grad, n
    assert d.issues == []
    assert d.assumptions.propagation == Propagation()
    assert {p.use: p.share for p in built_parts(d)}["f_down"] == ONE
    rules = {n: replace(r, eps=None) for n, r in parameterize(d, opt).items()}
    assert coefficients(rules["f_down"]) == coefficients(rules["W_out"])
    assert coefficients(rules["f_up"]) == coefficients(rules["W_in"])


def test_the_cuts_reading_of_the_bottleneck_input_saturates_the_limit():
    """The separating check: f_down at the rule the cut's reading derives (nothing built through f_down^T: the CLT init
    n^1/2 above the engine's), every other rule the engine's. h's change, built through f_down^T, is then read by
    f_down coherently at an n^1/2-too-large init: the decay's pre-activation grows and the limit leaves the bounded
    maps' domain at step 1. Under the engine's own rules it does not over three steps."""
    d = derived(True, ADAM)
    cut = derive_for(mixer(True), ADAM, Assumptions(propagation=Propagation((("f_down", None),))))
    assert cut.params["f_down"].sigma == d.params["f_down"].sigma + (W * F(1, 2))
    rules = parameterize(d, ADAM) | {"f_down": parameterize(cut, ADAM)["f_down"]}
    assert [r.step for r in limit(d, ADAM, rules) if r.name == "saturation"] == [1]
    assert [r for r in engine_rows(True, ADAM) if r.name == "saturation"] == []


def owner(graph: Graph, name: str) -> str:
    """The parameter a limit row is read on: its own, else the nearest one upstream of its tensor (decay: f_up)."""
    op = graph.tensors[name].producer
    while op.param is None:
        op = op.inputs[0].producer
    return op.param.name


@pytest.mark.parametrize("channel", [True, False], ids=["kda", "gdn"])
def test_every_row_of_the_limit_agrees_under_the_engines_rules(channel):
    """Adam's eps at each parameter's trained gradient, KDA's damped bottleneck loop at its fixed point
    (`solve.size_eps`): every real row of the limit agrees over three steps, KDA's fixed-rank decay path included."""
    assert real(engine_rows(channel, ADAM)) == []


@cache
def training_sized_rows(channel: bool) -> list:
    """The limit's real rows with each Adam eps re-sized at its training-scale gradient (`solve.size_eps` without its
    fixed-point lowering), the rest of the engine's rules kept."""
    d = derived(channel, ADAM)
    rules = parameterize(d, ADAM)
    resized = {n: replace(rule, eps=ADAM.eps(replace(d.params[n], eps_gradient=None), rule.multiplier))
               for n, rule in rules.items() if rule.eps is not None}
    return real(limit(d, ADAM, rules | resized))


def test_eps_at_the_training_gradient_leaves_the_kda_decay_short():
    """The negative control: with eps at the training gradient the bottleneck's first steps are eps-damped, and the
    deficit sustains itself (f_up never aligns with the decay's gradient at a fixed step). Every real row is on the
    decay path, short of the engine by its parameter's training gradient over its eps size."""
    d = derived(True, ADAM)
    rows = training_sized_rows(True)
    assert rows and {owner(d.graph, name) for _, name, *_ in rows} <= DECAY_PATH
    gap = {n: r.grad - r.eps_gradient for n, r in d.params.items() if r.eps_gradient is not None}
    assert all(W * (engine - tp) == gap[owner(d.graph, name)] for _, name, _, engine, tp in rows)


@pytest.mark.parametrize("opt", [ADAM, MUON, SHAMPOO, SOAP, ADAFACTOR], ids=lambda o: o.name)
def test_every_damped_optimizer_sizes_eps_at_the_trained_gradient(opt):
    """Adam's eps, Muon's orthogonal, Shampoo's Kronecker, SOAP's rotated and Adafactor's factored damping all read the
    gradient's entry scale: each is sized by `check_eps_sizes`' rule. The parameters it lowers below their training
    gradient are those whose training-sized eps leaves the Adam limit short (KDA's bottleneck; none on GDN's gate)."""
    for channel in (True, False):
        d = derived(channel, opt)
        lowered = check_eps_sizes(d, opt)
        assert lowered == {owner(d.graph, name) for _, name, *_ in training_sized_rows(channel)}


def test_the_gdn_gate_is_hidden_class():
    """GDN's a_proj (width -> heads) takes the hidden rule (a growing fan-out)."""
    d = derived(False, ADAM)
    rules = parameterize(d, ADAM)
    assert d.unresolved == [] and d.issues == []
    assert coefficients(rules["a_proj"]) == coefficients(rules["W_q"])


def test_the_gdn_mixer_with_f_normalize_has_the_unclamped_limit_rows():
    """q and k clamped at Theta(1) (`F.normalize`, `norm._clamped_l2`): the limit runs (`norm._tail_guard`: dk > 4)
    and every row is the added-eps mixer's, the two maps one above the clamp, those after a step too: there the clamp's
    branch reads the updated W_q's and W_k's untracked particle noise, and is continuous across its threshold
    (`CLAMP_BRANCH_PARTICLES`), so nothing is refused."""
    rows = limit(derive_for(mixer(False, clamp=True), ADAM), ADAM)
    assert [r for r in rows if r.kind == "refused"] == []
    def row(r):
        return r.quantity, r.name, r.step, r.kind, r.engine, r.tp
    assert [row(r) for r in rows if r.quantity != "limit"] == \
        [row(r) for r in engine_rows(False, ADAM) if r.quantity != "limit"]
