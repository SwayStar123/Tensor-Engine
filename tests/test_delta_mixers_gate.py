"""Delta-rule mixers' decay gates along width against the Tensor Programs limit (task 133): Gated DeltaNet's per-head
gate (width -> heads, heads grow) and Kimi Delta Attention's per-channel decay through a fixed-rank bottleneck,
f_up(f_down(h)) with f_down: width -> rank and f_up: rank -> heads x dk (heads grow, head dims and rank fixed).

KDA's code c = f_down h is fixed-size, so #174's cut (`solve._backward_sweep`) stops at c any change built through a
weight's transpose. It removes nothing here: f_up reads c itself (fixed fan-in), W_out's input change is also built
around c (through q, k, v), and h is upstream of c, so h's change is built through f_down^T (share 1). f_down takes
the readout's rule (muP's n^-1), f_up the input layer's. The cut's reading of f_down (nothing built through its
transpose: the CLT init n^-1/2) takes the limit out of its bounded domain."""
from dataclasses import replace
from fractions import Fraction as F
from functools import cache

import pytest

from experiments.tp_engine_check import base_lr
from tensor_engine import (ADAM, MUON, SGD, SHAMPOO, Assumptions, Graph, Mono, Propagation, derive_for, limit_reference,
                           parameterize)
from tensor_engine.assumptions import EPS_DAMPED_ONSET
from tensor_engine.exponents import ONE, mono_min
from tensor_engine.onset import orders
from tensor_engine.provenance import built_parts
from tensor_engine.solve import peak_sized_step
from tensor_engine.tp.select import UNTRACKED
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
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), out, "W_out"))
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


@pytest.mark.parametrize("opt", [SGD, ADAM], ids=lambda o: o.name)
def test_the_kda_bottleneck_takes_the_readouts_and_the_input_layers_rules(opt):
    """f_down's input change is built through f_down^T (share 1: the cut removes nothing a weight reads along width),
    so f_down's rule is the readout W_out's (muP's n^-1 init) and f_up's the input layer W_in's. Both steps are below
    their derived updates at init by n^-1/2: under SGD an issue (`peak_sized_step`), under Adam (eps-damped) the
    stated `EPS_DAMPED_ONSET` on exactly those two."""
    d = derived(True, opt)
    assert d.unresolved == []
    if opt is SGD:
        assert d.issues == [peak_sized_step(n, r, opt.noise_powers(r.param, r.geometry)[0])
                            for n, r in d.params.items() if n in ("f_down", "f_up")]
    else:
        assert d.issues == []
        assert [n for n, items in d.param_stated.items() if EPS_DAMPED_ONSET in items] == ["f_down", "f_up"]
    assert d.assumptions.propagation == Propagation()
    assert {p.use: p.share for p in built_parts(d)}["f_down"] == ONE
    rules = parameterize(d, opt)
    assert coefficients(rules["f_down"]) == coefficients(rules["W_out"])
    assert coefficients(rules["f_up"]) == coefficients(rules["W_in"])


def test_the_cuts_reading_of_the_bottleneck_input_saturates_the_limit():
    """The separating check: f_down at the rule the cut's reading derives (nothing built through f_down^T: the CLT init
    n^1/2 above the engine's), every other rule the engine's. h's change, built through f_down^T, is then read by
    f_down coherently at an n^1/2-too-large init: the decay's pre-activation grows and the limit leaves the bounded
    maps' domain at step 1. Under the engine's own rules it does not over three steps, and every row off the decay path
    agrees (the decay path's own rows: the test below)."""
    d = derived(True, ADAM)
    cut = derive_for(mixer(True), ADAM, Assumptions(propagation=Propagation((("f_down", None),))))
    assert cut.params["f_down"].sigma == d.params["f_down"].sigma + (W * F(1, 2))
    rules = parameterize(d, ADAM) | {"f_down": parameterize(cut, ADAM)["f_down"]}
    assert [r.step for r in limit(d, ADAM, rules) if r.name == "saturation"] == [1]
    assert [r for r in real(engine_rows(True, ADAM)) if r[1] not in DECAY_PATH] == []


def owner(graph: Graph, name: str) -> str:
    """The parameter a limit row is read on: its own, else the nearest one upstream of its tensor (decay: f_up)."""
    op = graph.tensors[name].producer
    while op.param is None:
        op = op.inputs[0].producer
    return op.param.name


def onset_gaps(d) -> dict:
    """Each parameter's trained gradient over the smallest of the undamped onset recurrence (`onset.orders`)."""
    onset = orders(d, ADAM, damping=False)
    return {n: onset.steady["grad"][n] - mono_min([s[n] for s in onset.grad]) for n in onset.steady["grad"]}


def test_the_kda_decay_stays_damped_at_every_step_in_the_limit():
    """The miss `EPS_DAMPED_ONSET` states: the bottleneck's init gradients are n^-1/2 below its trained ones (f_down's a
    CLT sum through the random f_up; f_up's input c = f_down h is n^-1/2 at init), Adam's eps at the trained ones damps
    the first steps by that much, and the deficit sustains itself (f_up never aligns with the decay's gradient at a
    fixed step). Each real row of the limit is short of the engine by its parameter's derived onset gap; the set of
    rows is a pinned observation of the limit, not derived."""
    d = derived(True, ADAM)
    rows, gaps = real(engine_rows(True, ADAM)), onset_gaps(d)
    assert {(quantity, name, step) for quantity, name, step, _, _ in rows} == (
        {("delta", name, step) for name in DECAY_PATH for step in range(1, STEPS + 1)}
        | {("grad", "f_down", 2), ("update", "f_up", 2), ("update", "f_up", 3), ("update", "f_down", 3)})
    assert all(W * (engine - tp) == gaps[owner(d.graph, name)] for _, name, _, engine, tp in rows)


@pytest.mark.parametrize("opt", [ADAM, MUON, SHAMPOO], ids=lambda o: o.name)
def test_every_damped_optimizer_states_the_bottlenecks_onset(opt):
    """Adam's eps, Muon's orthogonal and Shampoo's Kronecker damping are all eps-dominated below the gradient they are
    sized at: each states exactly the parameters that own the Adam limit's real rows (KDA's f_down and f_up), and
    nothing on GDN's gate, whose limit has none."""
    for channel in (True, False):
        d = derive_for(mixer(channel), opt)
        owners = {owner(d.graph, name) for _, name, *_ in real(engine_rows(channel, ADAM))}
        assert {n for n, items in d.param_stated.items() if EPS_DAMPED_ONSET in items} == owners


def test_eps_at_the_onset_gradients_closes_the_kda_decay_deficit():
    """The miss above is Adam's eps alone: each eps lowered to the smallest parameter-gradient order of the undamped
    onset recurrence (`onset.orders`, damping off: f_down n^-1/2, f_up n^-3/2 at step 1, n^1/2 below the trained
    ones), every row of the limit agrees over three steps."""
    d = derived(True, ADAM)
    gaps, rules = onset_gaps(d), parameterize(d, ADAM)
    lowered = {n: replace(r, eps=r.eps - gaps[n]) for n, r in rules.items() if n in gaps}
    assert {n for n in lowered if lowered[n].eps != rules[n].eps} == {"f_down", "f_up"}
    assert real(limit(d, ADAM, rules | lowered)) == []


def test_the_gdn_gate_is_hidden_class_and_agrees_with_the_limit():
    """GDN's a_proj (width -> heads) takes the hidden rule (a growing fan-out) and every limit row agrees."""
    d = derived(False, ADAM)
    rules = parameterize(d, ADAM)
    assert d.unresolved == [] and d.issues == []
    assert coefficients(rules["a_proj"]) == coefficients(rules["W_q"])
    assert real(engine_rows(False, ADAM)) == []


def test_the_gdn_mixer_with_f_normalize_has_the_unclamped_limit_rows():
    """q and k clamped at Theta(1) (`F.normalize`, `norm._clamped_l2`): the limit runs (`norm._tail_guard`: dk > 4)
    and every row is the added-eps mixer's, the two maps one above the clamp, except those reading the clamp's branch
    after a step: decided from the updated W_q's and W_k's sampled coefficients, whose noise is untracked, they are
    refused (`select.UNTRACKED`)."""
    rows = limit(derive_for(mixer(False, clamp=True), ADAM), ADAM)
    refused = [r for r in rows if r.kind == "refused"]
    assert refused and all(UNTRACKED in r.note for r in refused if r.quantity != "limit")
    assert {r.step for r in refused if r.quantity != "limit"} == set(range(1, STEPS + 1))
    kept = {(r.quantity, r.name, r.step) for r in rows if r.kind != "refused"}
    # the first update is computed before any stepped branch decision
    assert all(r.kind != "refused" for r in rows if r.quantity != "limit" and (r.step == 0 or
                                                                              (r.step, r.quantity) == (1, "update")))
    assert [(r.quantity, r.name, r.step, r.kind, r.engine, r.tp) for r in rows if r.kind != "refused"] == \
        [(r.quantity, r.name, r.step, r.kind, r.engine, r.tp) for r in engine_rows(False, ADAM)
         if (r.quantity, r.name, r.step) in kept]
