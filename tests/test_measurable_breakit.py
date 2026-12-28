"""Counterexamples to guards that stop the engine from stating an assumption: execution shows each graph's assumption
false, so it must be stated."""
from __future__ import annotations

import pytest

from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.primitives.base import POSITIVE, entry_floor
from tensor_engine.primitives.route import SPREAD_ROUTING

EXPERTS, TOP = 4, 2


def _positive_floor_plus_growing_relu():
    """Scores sigmoid(tanh(W_r1 x)) + relu(u) over a FIXED expert count, u_e the sum over ff of a gain-less norm of a
    grouped map (sum_f z_f / rms(z): Theta(sqrt(ff)), no parameter can rescale it). Floor sigmoid(-1) > 0 (`POSITIVE`),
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


def test_a_positive_floor_plus_a_growing_relu_keeps_spread_routing_stated():
    """Was a counterexample to the positive-floor guard; `route.spreads` now also needs a cap (`act.capped`)."""
    g = _positive_floor_plus_growing_relu()
    assert entry_floor(g.tensors["scores"]) == POSITIVE
    assert SPREAD_ROUTING in derive_for(g, ADAM).stated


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
    assert entry_floor(g.tensors["scores"]) != POSITIVE
    assert SPREAD_ROUTING in derive_for(g, ADAM).stated
