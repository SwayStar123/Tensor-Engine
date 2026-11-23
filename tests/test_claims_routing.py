"""Area Routing: the claims in tensor_engine/claims/routing.py (stacked matrices, top-k routing, router scores).

(a) the claims' exponent readings;
(b) the rules compute from the claims: patch a claim, the grouped / route / act rules change with it;
(c) the identities, numerically (exact finite sums, a Monte Carlo second moment);
(d) the Lean templates fill without a missing placeholder and the scaling templates are exact power identities.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest
import torch

from tensor_engine import Assumptions, Graph, Mono, rules
from tensor_engine.claims.route_flips import ROUTE_FLIP
from tensor_engine.claims.routing import (ACT_SOFTPLUS_BACKWARD, ACT_SOFTPLUS_FORWARD, ACT_SOFTPLUS_LIPSCHITZ, AREA,
                                          CLAIMS, ROUTE_BACKWARD_VALUES, ROUTE_FORWARD, ROUTE_NORMALIZER,
                                          ROUTE_WEIGHT_CHANGE, ROUTE_WEIGHTS_SPLIT, ROUTER_SOURCE_ACTION, SELECTED_RMS,
                                          SPARSE_ALIGNED_SUM, SPARSE_RMS)
from tensor_engine.newton_schulz import polar
from tests.patching import patch_claim

F = Fraction
S, W, G, V, K, N = (Mono.of(**{a: F(1, 3)}) for a in ("s", "w", "g", "v", "k", "n"))


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


# ---------------------------------------------------------------- (a) exponent readings

def test_area_and_claim_names():
    assert AREA == "Routing"
    assert [c.name for c in CLAIMS] == ["route_normalizer", "route_forward", "route_backward_values",
                                        "route_weight_change", "route_weights_split", "sparse_rms", "selected_rms",
                                        "router_source_action", "sparse_aligned_sum", "routed_effective_positions",
                                        "routed_position_mean", "act_softplus_forward",
                                        "act_softplus_lipschitz", "act_softplus_backward"]


def test_readings():
    top, score = Mono.of(k=1), Mono.of(width=F(-1, 2))
    assert ROUTE_NORMALIZER.exponent(top=top, score=score) == [top + score]
    assert ROUTE_FORWARD.exponent(scale=S, weight=-top, top=top, value=V) == [S - top / 2 + V]
    over = Mono.of(experts=1)
    assert ROUTE_BACKWARD_VALUES.exponent(scale=S, weight=-top, g=G, top=top, over=over) == [S + G - (top + over) / 2]
    assert ROUTE_WEIGHT_CHANGE.exponent(dscore=G, normalizer=top + score) == [G - top - score]
    assert ROUTE_WEIGHTS_SPLIT.exponent(term=G, top=top, size=V) == [G + top - V / 2, G + top / 2]
    assert SPARSE_RMS.exponent(x=G, active=top, total=over) == [G + (top - over) / 2]
    assert SPARSE_ALIGNED_SUM.exponent(active=top, total=over, x=G) == [G + (top + over) / 2]
    # a dense aligned sum (active = total) is the law of large numbers
    assert SPARSE_ALIGNED_SUM.exponent(active=over, total=over, x=G) == [G + over]
    # declared sources under the members occupy one direction each: the source term is `selected_rms`' bound; over
    # them, every row direction: n N / (k V) of a unit input's energy, above a floor of occupied / fan_in
    fan, sources = Mono.of(width=1), Mono.of(v=1)
    args = dict(x=G, fan_in=fan, members=over, top=top, sources=sources)
    assert ROUTER_SOURCE_ACTION.exponent(occupied=sources, **args) == [
        G + (sources - fan) / 2, *SELECTED_RMS.exponent(x=G, total=over, active=top)]
    assert ROUTER_SOURCE_ACTION.exponent(occupied=over, **args) == [G + (over - fan) / 2,
                                                                    G + over - (top + sources) / 2]
    assert ACT_SOFTPLUS_FORWARD.exponent(x=G) == [Mono()]
    assert ACT_SOFTPLUS_LIPSCHITZ.exponent(dx=G) == [G] and ACT_SOFTPLUS_BACKWARD.exponent(g=G) == [G]


# ---------------------------------------------------------------- (b) the rules compute from the claims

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


# ---------------------------------------------------------------- (c) the identities, numerically

def test_normalizer_identity():
    rng = random.Random(0)
    for _ in range(50):
        k = rng.randint(1, 9)
        a, b = rng.uniform(0.1, 1), rng.uniform(1, 3)
        s = [rng.uniform(a, b) for _ in range(k)]
        total = sum(s)
        assert k * a <= total <= k * b
        assert math.isclose(sum(1.7 * x / total for x in s), 1.7)
        assert all(a / (k * b) <= x / total <= b / (k * a) for x in s)


def test_weight_change_identity():
    rng = random.Random(1)
    for _ in range(50):
        k = rng.randint(1, 8)
        s, s2 = [rng.uniform(0.1, 2) for _ in range(k)], [rng.uniform(0.1, 2) for _ in range(k)]
        v = [rng.gauss(0, 1) for _ in range(k)]
        u = sum(x / sum(s) * y for x, y in zip(s, v))
        lhs = sum(x / sum(s2) * y for x, y in zip(s2, v)) - u
        rhs = sum((b - a) * (y - u) for a, b, y in zip(s, s2, v)) / sum(s2)
        assert math.isclose(lhs, rhs, abs_tol=1e-12)


def test_weights_split_identity_and_reading():
    """Pythagoras along a unit u, exactly; and with x_e = a_e u sqrt(D) + r_e, a common a_e and independent r_e of unit
    entries (a part along u of a member's size times D^-1/2), the two terms' squares are k^2 a^2 and k D (the reading's
    term + top - size / 2 and term + top / 2, at unit constants)."""
    torch.manual_seed(3)
    k, D = 6, 40
    x, u = torch.randn(k, D, dtype=torch.float64), torch.randn(D, dtype=torch.float64)
    u /= u.norm()
    along = x @ u
    assert math.isclose(x.sum(0).pow(2).sum().item(),
                        along.sum().item() ** 2 + (x - along[:, None] * u).sum(0).pow(2).sum().item(), rel_tol=1e-12)
    samples, a = 20000, 0.5
    r = torch.randn(samples, k, D, dtype=torch.float64)
    r -= (r @ u)[..., None] * u                             # the rest, off u
    xs = a * u * math.sqrt(D) + r
    along = (xs @ u).sum(1)
    assert math.isclose(along.pow(2).mean().item(), (k * a * math.sqrt(D)) ** 2, rel_tol=1e-9)
    assert math.isclose((xs.sum(1) - along[:, None] * u).pow(2).sum(-1).mean().item(), k * (D - 1), rel_tol=0.02)


def test_backward_values_identity():
    torch.manual_seed(0)
    n, D, c = 7, 5, 1.3
    T = [1, 4, 5]
    w, g, v = torch.randn(n, dtype=torch.float64), torch.randn(D, dtype=torch.float64), torch.randn(n, D, dtype=torch.float64)
    mask = torch.zeros(n, dtype=torch.float64)
    mask[T] = 1
    coef = mask[:, None] * c * w[:, None] * g[None, :]
    assert math.isclose((g * (c * (w[T, None] * v[T]).sum(0))).sum().item(), (coef * v).sum().item(), rel_tol=1e-12)
    assert math.isclose(coef.pow(2).mean().item(), c ** 2 * w[T].pow(2).sum().item() / n * g.pow(2).mean().item(),
                        rel_tol=1e-12)


def test_sparse_identities():
    torch.manual_seed(1)
    n, T = 9, [0, 3, 7]
    u = torch.zeros(n, dtype=torch.float64)
    u[T] = torch.randn(3, dtype=torch.float64)
    assert math.isclose(u.pow(2).mean().item(), len(T) / n * u[T].pow(2).mean().item(), rel_tol=1e-12)
    assert u.sum().item() ** 2 <= len(T) * u.pow(2).sum().item() + 1e-12
    u[T] = 0.7                                                # aligned: equality
    assert math.isclose(u.sum().item() ** 2, len(T) * u.pow(2).sum().item(), rel_tol=1e-12)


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


def test_router_source_action_identity():
    """ROUTER_SOURCE_ACTION's deterministic part on the polar factor of D = E Y, 3 blocks of 4 rows with 2 directions
    each in width 16: the selected block reads its 2 directions (2 over the inputs' basis); at row j of Y its energy
    lies between the row's squared distance from the other rows and its squared norm, strictly; a token
    lam Y_j + beta xi averages to lam^2 times it plus 2 beta^2; a type's leverages sum to the occupied directions."""
    rng = torch.Generator().manual_seed(0)
    blocks, rows, per, width = 3, 4, 2, 16
    rank = blocks * per
    E = torch.zeros(blocks * rows, rank, dtype=torch.float64)
    for b in range(blocks):
        E[b * rows:(b + 1) * rows, b * per:(b + 1) * per] = torch.linalg.qr(
            torch.randn(rows, per, generator=rng, dtype=torch.float64)).Q
    Y = torch.randn(rank, width, generator=rng, dtype=torch.float64)
    u, s, vh = torch.linalg.svd(Y, full_matrices=False)
    M, P = (u * s) @ u.T, u @ vh
    left, _, right = torch.linalg.svd(E @ Y, full_matrices=False)
    T = E @ P
    assert torch.allclose(T, left[:, :rank] @ right[:rank], atol=1e-12) and torch.allclose(M @ P, Y, atol=1e-12)
    selected, held, j = slice(rows, 2 * rows), slice(per, 2 * per), per       # block 1's rows, directions, one of them

    def energy(v):
        return (T @ v)[selected].square().sum().item()
    x = torch.randn(width, generator=rng, dtype=torch.float64)
    basis = torch.eye(width, dtype=torch.float64)
    assert math.isclose(energy(x), (P @ x)[held].square().sum().item(), rel_tol=1e-12)
    assert math.isclose(sum(energy(e) for e in basis), per, rel_tol=1e-12)
    source = M[j, held].square().sum().item()
    assert math.isclose(energy(Y[j]), source, rel_tol=1e-12)
    others = torch.cat([Y[:j], Y[j + 1:]])
    Q = torch.linalg.svd(others).Vh[rank - 1:].T              # the width - rank + 1 directions off the other rows
    assert Q.shape[1] == width - rank + 1 and (others @ Q).abs().max() < 1e-12
    assert (Y[j] @ Q).square().sum().item() < source * (1 - 1e-3)
    assert source < Y[j].square().sum().item() * (1 - 1e-3)
    lam, beta = 0.7, 1.3
    tokens = [lam * Y[j] + sign * beta * math.sqrt(width) * e for e in basis for sign in (1, -1)]
    assert math.isclose(sum(map(energy, tokens)) / len(tokens), lam ** 2 * source + beta ** 2 * per, rel_tol=1e-12)
    taps, direction = torch.tensor([1.0, 2.0, 0.5, 3.0, 0.0], dtype=torch.float64), [0, 0, 2, 2, 3]
    totals = torch.zeros(4, dtype=torch.float64).index_add(0, torch.tensor(direction), taps.square())
    assert math.isclose(sum((taps[i] ** 2 / totals[d]).item() for i, d in enumerate(direction) if totals[d] > 0), 2)


def test_forward_identity_monte_carlo():
    """E[(c sum_j w_j y_j)^2] = c^2 sum_j w_j^2 E[y_j^2] for uncorrelated mean-zero y_j of different scales."""
    torch.manual_seed(2)
    k, c, samples = 5, 1.5, 400000
    w = torch.tensor([0.1, 0.3, 0.2, 0.25, 0.15], dtype=torch.float64)
    scales = torch.tensor([1.0, 2.0, 0.5, 1.5, 1.0], dtype=torch.float64)
    y = torch.randn(samples, k, dtype=torch.float64) * scales
    got = (c * (y * w).sum(1)).pow(2).mean().item()
    want = c ** 2 * (w.pow(2) * scales.pow(2)).sum().item()
    assert math.isclose(got, want, rel_tol=0.01)


def test_softplus_identities():
    torch.manual_seed(3)
    for R in (0.5, 2.0, 6.0):
        x = (torch.rand(1000, dtype=torch.float64) * 2 - 1) * R
        sp = torch.nn.functional.softplus(x)
        lo, hi = math.log1p(math.exp(-R)), math.log1p(math.exp(R))
        assert lo ** 2 <= sp.pow(2).mean().item() <= hi ** 2
        assert lo <= sp.sqrt().pow(2).mean().item() <= hi
    a, b = torch.randn(1000, dtype=torch.float64) * 3, torch.randn(1000, dtype=torch.float64) * 3
    spa, spb = torch.nn.functional.softplus(a), torch.nn.functional.softplus(b)
    assert ((spa - spb).abs() <= (a - b).abs() + 1e-12).all()
    assert ((spa.sqrt() - spb.sqrt()).abs() <= 0.5 * (a - b).abs() + 1e-12).all()


# ---------------------------------------------------------------- (d) Lean templates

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


def test_scaling_templates_are_exact_power_identities():
    rng = random.Random(4)
    for _ in range(20):
        Nb = rng.uniform(1.5, 9.0)
        s, w, gam, t, nu = (rng.uniform(-1.5, 1.5) for _ in range(5))
        assert math.isclose(Nb ** t * Nb ** s, Nb ** (t + s))                                     # normalizer
        assert math.isclose(Nb ** (2 * s) * Nb ** t * Nb ** (2 * w) * Nb ** (2 * nu),
                            Nb ** (2 * (s + w + t / 2 + nu)))                                      # forward
        assert math.isclose(Nb ** (2 * s) * (Nb ** t * Nb ** (2 * w) / Nb ** nu) * Nb ** (2 * gam),
                            Nb ** (2 * (s + w + gam + t / 2 - nu / 2)))                            # backward values
        assert math.isclose(Nb ** gam / Nb ** s, Nb ** (gam - s))                                  # weight change
        assert math.isclose(Nb ** (2 * gam) * (Nb ** (2 * t) / Nb ** nu + Nb ** t),
                            Nb ** (2 * (gam + t - nu / 2)) + Nb ** (2 * (gam + t / 2)))            # weights split
        assert math.isclose(Nb ** (2 * gam) * Nb ** t / Nb ** nu, Nb ** (2 * (gam + t / 2 - nu / 2)))   # sparse rms
        assert math.isclose(Nb ** t * Nb ** nu * Nb ** (2 * gam), Nb ** (2 * (t / 2 + nu / 2 + gam)))  # aligned
        o, f = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)                                        # router sources
        assert math.isclose(Nb ** (2 * gam) * (Nb ** o / Nb ** f + Nb ** nu / Nb ** t * (Nb ** o / Nb ** s)),
                            Nb ** (2 * (gam - f / 2 + o / 2)) + Nb ** (2 * (gam + nu / 2 - t / 2 + o / 2 - s / 2)))
