"""Area Routing: the claims in tensor_engine/claims/routing.py (stacked matrices, top-k routing, router scores).

(a) the rules compute from the claims: patch a claim, the grouped / route / act rules change with it;
(b) the selected-rows bound on the executed polar router step;
(c) the Lean templates fill without a missing placeholder. The identities and scalings are proved in Lean.
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction

import pytest
import torch

from tensor_engine import Assumptions, Graph, Mono, rules
from tensor_engine.claims.route_flips import ROUTE_FLIP
from tensor_engine.claims.routing import (ACT_SOFTPLUS_BACKWARD, ACT_SOFTPLUS_FORWARD, ACT_SOFTPLUS_LIPSCHITZ, CLAIMS,
                                          ROUTE_BACKWARD_VALUES, ROUTE_FORWARD, ROUTE_NORMALIZER,
                                          ROUTE_WEIGHT_CHANGE, SPARSE_ALIGNED_SUM, SPARSE_RMS)
from tensor_engine.newton_schulz import polar
from tests.patching import patch_claim

F = Fraction
S, W, G, V, K, N = (Mono.of(**{a: F(1, 3)}) for a in ("s", "w", "g", "v", "k", "n"))


def _with_terms(claim, terms):
    return dataclasses.replace(claim, terms=terms)



# ---------------------------------------------------------------- (a) the rules compute from the claims

def _route_op(normalize=True):
    g = Graph()
    e, d = g.dim("experts", base_size=1, experts=1, k=1), g.dim("d", width=1)
    k = g.dim("topk", base_size=1, k=1)    # k may not outgrow the group (`Graph.route` checks)
    s = g.input("s", e, encoding="dense")
    v = g.input("v", (e, d), encoding="dense")
    return g.route(s, v, e, k, "out", normalize=normalize).producer


class _Ctx:
    channel = "shared"

    def __init__(self, a=Assumptions()):
        self.assumptions = a

    def factor(self, op):
        return S

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass

    def saturate(self, op, x, cap):
        return x.min(cap)


def test_route_forward_reads_its_claims(monkeypatch):
    op = _route_op()
    top = op.attrs["top"]
    assert rules.forward(op, [W, V], None, _Ctx()) == [S - top / 2 + V]
    patch_claim(monkeypatch, rules, "ROUTE_FORWARD", _with_terms(ROUTE_FORWARD, (
        (("scale", F(1)), ("weight", F(1)), ("top", F(1, 3)), ("value", F(1))),)))
    assert rules.forward(op, [W, V], None, _Ctx()) == [S - top * F(2, 3) + V]


def test_route_normalizer_drives_the_weights(monkeypatch):
    op = _route_op()
    patch_claim(monkeypatch, rules, "ROUTE_NORMALIZER", _with_terms(ROUTE_NORMALIZER, (
        (("top", F(1, 2)), ("score", F(1))),)))
    assert rules.forward(op, [W, V], None, _Ctx()) == [S + V]          # weight = -top / 2: top / 2 cancels


def test_route_backward_reads_its_claims(monkeypatch):
    op = _route_op()
    top, over = op.attrs["top"], op.inputs[0].size
    a = Assumptions(gradient_scale="init")
    d_scores, d_values = rules.backward(op, [W, V], G, None, S, a)
    assert d_values == S + G - (top + over) / 2
    D = op.output.size
    assert d_scores == S + G + V + D / 2 - top - W + (top - over) / 2
    patch_claim(monkeypatch, rules, "ROUTE_BACKWARD_VALUES", _with_terms(ROUTE_BACKWARD_VALUES, (
        (("scale", F(1)), ("weight", F(1)), ("g", F(1)), ("top", F(1, 2)), ("over", F(-1))),)))
    patch_claim(monkeypatch, rules, "SPARSE_RMS", _with_terms(SPARSE_RMS, (
        (("x", F(1)), ("active", F(1, 2)), ("total", F(-1))),)))
    d_scores2, d_values2 = rules.backward(op, [W, V], G, None, S, a)
    assert d_values2 == d_values - over / 2 and d_scores2 == d_scores - over / 2


def test_route_delta_reads_the_weight_change(monkeypatch):
    op = _route_op()
    top = op.attrs["top"]
    dscore = Mono.of(ds=1)
    assert rules.operands(op) == (*op.inputs, op.inputs[0])          # the scores are where their ranking forms
    terms = rules.delta(op, [W, V, W], [dscore, None, None], None, _Ctx())
    assert terms == [dscore - top - W + V + top + S]                  # aligned over the k selected
    patch_claim(monkeypatch, rules, "ROUTE_WEIGHT_CHANGE", _with_terms(ROUTE_WEIGHT_CHANGE, (
        (("dscore", F(1)), ("normalizer", F(-1, 2))),)))
    assert rules.delta(op, [W, V, W], [dscore, None, None], None, _Ctx()) == [dscore - (top + W) / 2 + V + top + S]


def test_route_delta_reads_the_flip(monkeypatch):
    op = _route_op()
    top, step = op.attrs["top"], Mono.of(ds=1)
    forward = S - top / 2 + V
    # a re-selection: the routed sum times the root of min(1, step / margin) at the ranking operand
    assert rules.delta(op, [W, V, W], [None, None, step], None, _Ctx()) == [forward + (step - W).min(Mono()) / 2]
    patch_claim(monkeypatch, rules, "ROUTE_FLIP", _with_terms(ROUTE_FLIP, (
        (("jump", F(1)), ("excess", F(1, 3))),)))
    assert rules.delta(op, [W, V, W], [None, None, step], None, _Ctx()) == [forward + (step - W).min(Mono()) / 3]


@pytest.mark.parametrize("beta", [Fraction(1), Fraction(2), Fraction(1, 2)])
def test_route_flip_reads_the_margin_laws_beta(beta):
    """A flip fraction min(1, (step / margin)^beta) (`Assumptions.route_margin_exponent`): the flip term is the jump
    times its root, beta / 2 of step - margin below the margin (beta = 2: all of it), the jump alone above it."""
    op = _route_op()
    forward = S - op.attrs["top"] / 2 + V
    ctx = _Ctx(Assumptions(route_margin_exponent=beta))
    for step, swapped in ((Mono.of(ds=1), (Mono.of(ds=1) - W).min(Mono())), (W - Mono.of(width=1), -Mono.of(width=1)),
                          (W + Mono.of(width=1), Mono())):
        assert rules.delta(op, [W, V, W], [None, None, step], None, ctx) == [forward + swapped * beta / 2]


def test_ranking_passes_order_preserving_maps():
    g = Graph()
    e, d = g.dim("experts", base_size=1, experts=1), g.dim("d", width=1)
    logits = g.linear(g.input("x", d, encoding="dense"), e, "W_router")
    for scores in (g.act(logits, "sigmoid", "sig"), g.feature_softmax(logits, e, "soft"),
                   g.act(g.act(logits, "softplus", "sp"), "tanh", "th")):
        assert rules.ranking_tensor(scores) is logits
    assert rules.ranking_tensor(g.act(logits, "relu", "relu")).name == "relu"     # ties below zero: not strict


def test_grouped_backward_reads_the_sparse_sum(monkeypatch):
    g = Graph()
    d, e, f = g.dim("d"), g.dim("groups", groups=1), g.dim("f")
    op = g.grouped(g.input("x", d), e, f, "W").producer
    k = Mono.of(groups=F(1, 2))
    op.attrs.update(support_over=e, support=k)
    grown = Mono.of(width=-1)
    p = rules.ParamScales(None, None, grown)
    assert rules.backward(op, [Mono()], G, p, Mono(), Assumptions()) == [grown + (k + e.size) / 2 + G]
    patch_claim(monkeypatch, rules, "SPARSE_ALIGNED_SUM", _with_terms(SPARSE_ALIGNED_SUM, (
        (("active", F(1)), ("total", F(0)), ("x", F(1))),)))
    assert rules.backward(op, [Mono()], G, p, Mono(), Assumptions()) == [grown + k + G]


def test_a_routed_linear_reads_the_sparse_sum():
    """A linear map whose output dim is routed (the router) sums its sparse gradient over the active members only."""
    g = Graph()
    d, e = g.dim("d", width=1), g.dim("experts", experts=1)
    op = g.linear(g.input("x", d), e, "W_r").producer
    grown = Mono.of(width=-1)
    p = rules.ParamScales(None, None, grown)
    dense = rules.backward(op, [Mono()], G, p, Mono(), Assumptions())
    assert dense == [grown + e.size + G]
    op.attrs.update(support_over=e, support=Mono())
    assert rules.backward(op, [Mono()], G, p, Mono(), Assumptions()) == [grown + e.size / 2 + G]


def test_softplus_activations_read_their_claims(monkeypatch):
    g = Graph()
    h = g.act(g.input("x", g.dim("d", width=1), encoding="dense"), "sqrt_softplus", "h")
    op = h.producer
    patch_claim(monkeypatch, rules, "ACT_SOFTPLUS_BACKWARD", _with_terms(ACT_SOFTPLUS_BACKWARD, ((("g", F(2)),),)))
    patch_claim(monkeypatch, rules, "ACT_SOFTPLUS_LIPSCHITZ", _with_terms(ACT_SOFTPLUS_LIPSCHITZ, ((("dx", F(3)),),)))
    patch_claim(monkeypatch, rules, "ACT_SOFTPLUS_FORWARD", _with_terms(ACT_SOFTPLUS_FORWARD, ((("x", F(1)),),)))
    assert rules.backward(op, [Mono()], G, None, None, Assumptions()) == [G * 2]
    assert rules.delta(op, [Mono()], [G], None, _Ctx()) == [G * 3]
    assert rules.forward(op, [G], None, _Ctx()) == [G]


# ---------------------------------------------------------------- (b) the executed bound


@pytest.mark.parametrize("disjoint", [True, False], ids=["attained", "reused-members"])
def test_selected_rms_bounds_the_executed_polar_router_step(disjoint):
    """SELECTED_RMS on the executed polar router step: the selected rows' RMS is at most sqrt(N / k) the RMS over all
    N rows at every position, with equality (all energy selected) for orthogonal inputs on disjoint selections, where
    the step is each position's own descent direction; reused members leave energy on other rows."""
    members, width, positions, top = (256, 64, 16, 2) if disjoint else (64, 64, 512, 4)
    rng = torch.Generator().manual_seed(0)
    inputs = torch.randn(positions, width, generator=rng, dtype=torch.float64)
    if disjoint:
        inputs = torch.linalg.qr(inputs.T).Q.T * width ** 0.5      # orthogonal rows: X X^T = D I
        selected = torch.randperm(members, generator=rng)[:positions * top].reshape(positions, top)
    else:
        selected = torch.rand(positions, members, generator=rng).topk(top, dim=1).indices
    cotangents = torch.randn(positions, top, generator=rng, dtype=inputs.dtype)
    sparse = inputs.new_zeros(positions, members).scatter_(1, selected, cotangents)
    changes = inputs @ polar(sparse.T @ inputs).T
    selected_ms = changes.square().gather(1, selected).mean(1)
    bound = (members / top) * changes.square().mean(1)      # the claim's (n / k) ms over all, squared RMS
    assert torch.all(selected_ms <= bound * (1 + 1e-12))
    if disjoint:
        assert torch.allclose(selected_ms, bound, rtol=1e-9)
    else:
        assert torch.all(selected_ms < bound * (1 - 1e-6))


# ---------------------------------------------------------------- (c) Lean templates

@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_templates_fill(claim):
    templates = [claim.lean_identity] + ([claim.lean_scaling] if claim.lean_scaling is not None else [])
    for template in templates:
        filled = claim._fill(template)
        assert "{c" not in filled and "{k_" not in filled
    assert claim.lean_identity.count("(") == claim.lean_identity.count(")")
    if claim.lean_scaling is not None:
        for i, term in enumerate(claim.terms):
            for name, _ in term:
                assert f"{{c{i}_{name}}}" in claim.lean_scaling
    text = claim.lean()
    assert f"def {claim.name}_identity : Prop" in text
