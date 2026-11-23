"""Counterexamples to guards that stop the engine from stating an assumption: each graph passes the guard (the
assumption is not stated) while execution through the shipped ops shows it false. Each asserts "stated, or it holds",
measured at two widths; a guard that lets one through fails it."""
from __future__ import annotations

import pytest
import torch

from tensor_engine import Graph, derive_for
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.primitives.base import entry_floor
from tensor_engine.primitives.route import SPREAD_ROUTING, spread_decided
from tensor_engine.torch_model import GraphModel, Shape
from tests.derivation_grid import OPTIMIZERS
from tests.test_measurable import build

EXPERTS, TOP = 4, 2


def test_unit_scaling_refuses_to_invalidate_routing_score_bounds():
    g = Graph()
    e, d = g.dim("experts", base_size=4), g.dim("features", base_size=1)
    x = g.input("logits", e, encoding="dense")
    v = g.input("values", (e, d), encoding="dense")
    small = g.scale(x, ONE, "small", base_factor=1 / 128)
    scores = g.act(g.act(small, "tanh"), "sigmoid")
    routed = g.route(scores, v, e, ONE, "route", top_base_size=2)
    g.loss(routed)
    assert spread_decided(routed.producer)
    with pytest.raises(DerivationError, match="route: execution multipliers invalidate the entry bounds"):
        GraphModel(g, None, {}, Shape({"experts": 4, "features": 1}, {}), unit=True, seq_len=1)


def _positive_floor_plus_growing_relu():
    """Scores sigmoid(tanh(W_r1 x)) + relu(u) over a FIXED expert count, u_e the sum over ff of a gain-less norm of a
    grouped map (sum_f z_f / rms(z): Theta(sqrt(ff)), no parameter can rescale it). Floor sigmoid(-1) > 0,
    so `route.spreads` drops SPREAD_ROUTING; but when fewer than k of the N relu parts are positive (5/16 of tokens at
    N=4, k=2) the selected scores are ~0.5 and ~sqrt(ff), and when none is (1/16) S ~ 1 while the scores' RMS is
    ~sqrt(ff): the ratio b/a and scores' RMS / S grow like sqrt(width)."""
    g = Graph()
    d, ff = g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=EXPERTS), g.dim("topk", base_size=TOP)
    x = g.norm(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), d, "embed"), "ln")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "W_up"), "relu", "h"), experts, d, "W_down")
    floor = g.act(g.act(g.linear(x, experts, "W_r1"), "tanh", "t"), "sigmoid", "floor")
    z = g.norm(g.grouped(x, experts, ff, "W_r2"), "zn", over=(ff,))
    u = g.feature_reduce(z, (ff,), (experts,), "u", "sum", (-1,), False)
    scores = g.add(floor, g.act(u, "relu", "ru"), "scores")
    g.loss(g.linear(g.norm(g.route(scores, values, experts, topk, "routed"), "lnf"), g.dim("vocab"), "unembed"))
    return g


def _route_statistics(graph, width: int) -> tuple[float, float]:
    """At ``width``: the fraction of tokens whose smaller selected normalised weight is below 1 / (4 k), and the
    smallest selected-score sum S over the scores' RMS, from the executed scores."""
    base = {"in": 8, "d_model": width, "ff": width, "experts": EXPERTS, "topk": TOP, "vocab": 8}
    model, inputs = build(graph, base, batch=64, seq=16)
    with torch.no_grad():
        scores = model(None, record=True, inputs=inputs)[1]["scores"][0].reshape(-1, EXPERTS)
    top = scores.topk(TOP, -1).values
    sums = top.sum(-1)
    small = (top[:, -1] / sums < 1 / (4 * TOP)).double().mean().item()
    return small, (sums / scores.pow(2).mean().sqrt()).min().item()


def test_a_positive_floor_plus_a_growing_relu_keeps_spread_routing_stated():
    """A floor alone cannot decide spread routing without a cap."""
    g = _positive_floor_plus_growing_relu()
    assert entry_floor(g.tensors["scores"]).lower > 0
    stated = {name: SPREAD_ROUTING in derive_for(g, opt).stated for name, opt in OPTIMIZERS.items()}
    (small_lo, gap_lo), (small_hi, gap_hi) = _route_statistics(g, 16), _route_statistics(g, 256)
    print(f"stated {stated}; P(w_min < 1/4k): width 16 {small_lo:.3f}, 256 {small_hi:.3f}; "
          f"min S / rms(scores): width 16 {gap_lo:.3f}, 256 {gap_hi:.3f}")
    holds = small_hi <= small_lo + 0.02 and gap_hi >= gap_lo / 2
    assert all(stated.values()) or holds, (stated, small_lo, small_hi, gap_lo, gap_hi)


def _sigmoid_of_a_growing_signed_sum():
    """Scores sigmoid(u) over a FIXED expert count, u_e the signed sum over ff of a gain-less norm (Theta(sqrt(ff))):
    capped (b = 1) and strictly positive, but with no floor at a positive constant: the selected ratio s_max / s_min
    grows with width (233 -> 3.8e8 at its 99th percentile, width 16 -> 256)."""
    g = Graph()
    d, ff = g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=EXPERTS), g.dim("topk", base_size=TOP)
    x = g.norm(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), d, "embed"), "ln")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "W_up"), "relu", "h"), experts, d, "W_down")
    z = g.norm(g.grouped(x, experts, ff, "W_r"), "zn", over=(ff,))
    scores = g.act(g.feature_reduce(z, (ff,), (experts,), "u", "sum", (-1,), False), "sigmoid", "scores")
    g.loss(g.linear(g.norm(g.route(scores, values, experts, topk, "routed"), "lnf"), g.dim("vocab"), "unembed"))
    return g


def test_a_sigmoid_of_unbounded_logits_keeps_spread_routing_stated():
    """A strictly positive, capped score with no positive floor (a counterexample to accepting nonnegative
    noncancelling scores) keeps spread routing stated."""
    g = _sigmoid_of_a_growing_signed_sum()
    assert entry_floor(g.tensors["scores"]).lower == 0
    stated = {name: SPREAD_ROUTING in derive_for(g, opt).stated for name, opt in OPTIMIZERS.items()}
    (small_lo, gap_lo), (small_hi, gap_hi) = _route_statistics(g, 16), _route_statistics(g, 256)
    holds = small_hi <= small_lo + 0.02 and gap_hi >= gap_lo / 2
    assert all(stated.values()) or holds, (stated, small_lo, small_hi, gap_lo, gap_hi)
