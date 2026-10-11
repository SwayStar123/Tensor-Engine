"""Area StreamMix: the claims in tensor_engine/claims/streammix.py (weighted sums, Sinkhorn, doubly-stochastic mixing,
the multi-stream residual's depth reading).

(a) the claims' exponent readings;
(b) the identities, numerically (exact deterministic checks, finite differences, Monte Carlo with fixed seeds);
(c) the rules compute from the claims: patching a claim changes the rule (mix, sinkhorn, hyper_residual);
(d) the Lean templates fill and render.
"""
from __future__ import annotations

import math
import random
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import Assumptions, Graph, Mono, rules
from tensor_engine.claims.streammix import (AREA, ATTAINS_ENTRIES, CLAIMS, COEFFICIENT_GRADIENT,
                                            DOUBLY_STOCHASTIC_CONTRACTION, FIXED_SUM_ANNIHILATION, HYPER_DEPTH_BOUND,
                                            HYPER_STREAM_DEVIATION,
                                            HYPER_STREAM_FORWARD, SINKHORN_ENTRIES, SINKHORN_STEP_DERIVATIVE,
                                            WEIGHTED_SUM_COHERENT, WEIGHTED_SUM_ORTHOGONAL, WEIGHTED_SUM_VJP)
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import sinkhorn_project
from tests.patching import patch_claim

F = Fraction
DT = torch.float64
N = Mono.of(width=1)
X, G, FACTOR = Mono.of(width=F(-1, 3)), Mono.of(width=F(-1, 2), depth=F(1, 5)), Mono.of(width=F(-1, 4))


def _with_terms(claim, terms):
    return replace(claim, terms=terms)


class _Ctx:
    channel = rules.Channel.SHARED
    deviation_axis = None

    def __init__(self, assumptions=Assumptions()):
        self.assumptions = assumptions
        self.required = []
        self.devs = {}

    def deviation(self, t, axis):
        return [self.devs[t]] if t in self.devs else None

    def factor(self, op):
        return FACTOR

    def require_le(self, expr, bound, why):
        self.required.append(expr)


# ----- (a) readings ------------------------------------------------------------------------------------------------

def test_area_and_claim_names():
    assert AREA == "StreamMix"
    assert len({c.name for c in CLAIMS}) == len(CLAIMS) == 13


def test_weighted_sum_readings():
    size, w, x = Mono.of(width=1), Mono.of(width=-1), Mono.of(depth=F(1, 2))
    assert WEIGHTED_SUM_COHERENT.exponent(size=size, weight=w, x=x, factor=FACTOR) == [size + w + x + FACTOR]
    assert WEIGHTED_SUM_ORTHOGONAL.exponent(size=size, weight=w, x=x, factor=FACTOR) == [size / 2 + w + x + FACTOR]
    assert COEFFICIENT_GRADIENT.exponent(grad=G, count=size, mean=x, noise=x, factor=FACTOR) == [
        G + size + x + FACTOR, G + size / 2 + x + FACTOR]
    assert WEIGHTED_SUM_VJP.exponent(grad=G, weight=w, factor=FACTOR) == [G + w + FACTOR]


def test_stream_readings():
    s, k, d, c, b = Mono(), Mono.of(depth=-1), Mono.of(depth=1), Mono(), Mono.of(width=F(-1, 2))
    assert HYPER_STREAM_FORWARD.exponent(stream=s, factor=k, depth=d, write=c, branch=b) == [s, k + d / 2 + c + b]
    assert HYPER_DEPTH_BOUND.exponent(factor=k, depth=d, write=c, branch=b, stream=s) == [k + d / 2 + c + b - s]
    assert HYPER_STREAM_DEVIATION.exponent(start=s, factor=k, write=c) == [s, k + c]     # one block's write: no depth
    assert FIXED_SUM_ANNIHILATION.exponent(change=k, deviation=b) == [k + b]
    assert SINKHORN_ENTRIES.exponent(size=N) == [N * -1]
    assert SINKHORN_STEP_DERIVATIVE.exponent(v=G, size=N) == [G - N]
    assert DOUBLY_STOCHASTIC_CONTRACTION.exponent(x=X) == [X]


# ----- (b) identities ------------------------------------------------------------------------------------------------

def test_weighted_sum_coherent_bound_and_equality():
    rng = random.Random(0)
    for n in (1, 3, 7):
        w = [rng.uniform(-2, 2) for _ in range(n)]
        x = [rng.uniform(-2, 2) for _ in range(n)]
        s = rng.uniform(-3, 3)
        lhs = (s * sum(a * b for a, b in zip(w, x))) ** 2
        assert lhs <= n * s ** 2 * sum((a * b) ** 2 for a, b in zip(w, x)) + 1e-12
        u = rng.uniform(-1, 1)
        assert math.isclose((s * n * u) ** 2, n * s ** 2 * n * u ** 2)


def test_weighted_sum_orthogonal_monte_carlo():
    """Orthogonal but dependent terms (u_i = S_i Z with independent signs, one shared Z): exactly s^2 sum E[u_i^2]."""
    g = torch.Generator().manual_seed(0)
    M, n, s = 400_000, 5, 1.7
    signs = torch.randint(0, 2, (M, n), generator=g, dtype=DT) * 2 - 1
    z = torch.randn(M, 1, generator=g, dtype=DT)
    scale = torch.arange(1, n + 1, dtype=DT)
    u = signs * z * scale
    got = (s * u.sum(1)).pow(2).mean().item()
    want = s ** 2 * scale.pow(2).sum().item()
    assert abs(got - want) < 0.02 * want


def test_coefficient_gradient_monte_carlo():
    g = torch.Generator().manual_seed(1)
    M, K, s, sigma = 400_000, 6, 0.8, 1.3
    grad = torch.tensor([1.0, -2.0, 0.5, 3.0, -1.0, 0.25], dtype=DT)
    mu = torch.tensor([0.3, 0.1, -0.4, 0.2, 0.0, 1.0], dtype=DT)
    xi = torch.randn(M, K, generator=g, dtype=DT) * sigma
    got = (s * (grad * (mu + xi)).sum(1)).pow(2).mean().item()
    want = s ** 2 * ((grad * mu).sum().item() ** 2 + grad.pow(2).sum().item() * sigma ** 2)
    assert abs(got - want) < 0.02 * want


def test_weighted_sum_vjp_by_autograd():
    torch.manual_seed(2)
    n, m, s = 4, 5, 0.7
    w = torch.randn(n, dtype=DT, requires_grad=True)
    x = torch.randn(n, m, dtype=DT, requires_grad=True)
    g = torch.randn(m, dtype=DT)
    (g * (s * (w[:, None] * x).sum(0))).sum().backward()
    assert torch.allclose(x.grad, s * w[:, None].detach() * g)
    assert torch.allclose(w.grad, s * (g * x.detach()).sum(1))


def test_sinkhorn_entries_cross_ratio_bounds():
    """Every iterate after a column step: unit column sums, entries in [1/(n kappa^2), kappa^2/n] (eps = 0)."""
    torch.manual_seed(3)
    for n, spread in ((3, 0.5), (4, 1.5), (8, 1.0)):
        logits = torch.rand(20, n, n, dtype=DT) * spread
        kappa = (logits.amax((-1, -2)) - logits.amin((-1, -2))).exp()[:, None, None]
        for iters in (1, 2, 5, 20):
            p = sinkhorn_project(logits, iters=iters, eps=0.0)
            assert torch.allclose(p.sum(-2), torch.ones(20, n, dtype=DT))
            assert (p >= 1 / (n * kappa ** 2) - 1e-12).all() and (p <= kappa ** 2 / n + 1e-12).all()


def test_sinkhorn_step_derivative():
    torch.manual_seed(4)
    n = 6
    x = torch.rand(n, dtype=DT) + 0.1
    w = torch.randn(n, dtype=DT)
    y = x / x.sum()
    want = y * (w - (y * w).sum())
    h = 1e-6
    fd = ((x * (1 + h * w)) / (x * (1 + h * w)).sum() - (x * (1 - h * w)) / (x * (1 - h * w)).sum()) / (2 * h)
    assert torch.allclose(fd, want, atol=1e-8)
    ymax = y.max().item()
    m = (y * w).sum()
    assert (w - m).pow(2).sum() <= 2 * (1 + n * ymax) * w.pow(2).sum()
    assert (y * (w - m)).pow(2).sum() <= ymax ** 2 * 2 * (1 + n * ymax) * w.pow(2).sum()


def _doubly_stochastic(batch, n, seed):
    torch.manual_seed(seed)
    return sinkhorn_project(torch.randn(batch, n, n, dtype=DT) * 2, iters=200, eps=0.0)


def test_doubly_stochastic_contraction_product_mean():
    P, Q = _doubly_stochastic(50, 5, 5), _doubly_stochastic(50, 5, 6)
    X = torch.randn(50, 5, 7, dtype=DT)
    assert ((P @ X).pow(2).sum((-1, -2)) <= X.pow(2).sum((-1, -2)) + 1e-9).all()
    assert ((P.transpose(-1, -2) @ X).pow(2).sum((-1, -2)) <= X.pow(2).sum((-1, -2)) + 1e-9).all()
    R = P @ Q
    assert (R >= 0).all() and torch.allclose(R.sum(-1), torch.ones(50, 5, dtype=DT), atol=1e-8)
    assert torch.allclose(R.sum(-2), torch.ones(50, 5, dtype=DT), atol=1e-8)
    copies = torch.randn(50, 1, 7, dtype=DT).expand(50, 5, 7)
    assert torch.allclose(P @ copies, copies, atol=1e-8)
    assert torch.allclose((P @ X).sum(-2), X.sum(-2), atol=1e-8)


def test_hyper_stream_forward_and_deviation_monte_carlo():
    """X_L = P_0 X_0 + sum_l P_l V_l with independent mean-zero writes: E||X_L||^2 <= ||X_0||^2 + sum E||V_l||^2, and
    >= (||sum_j X_0j||^2 + sum E||sum_j V_lj||^2)/n; for copies the deviation from the mean <= sum E||V_l||^2."""
    g = torch.Generator().manual_seed(7)
    M, L, n, d = 20_000, 4, 4, 3
    P0, P = _doubly_stochastic(1, n, 8)[0], _doubly_stochastic(L, n, 9)
    X0 = torch.randn(n, d, dtype=DT, generator=g)
    c = torch.rand(L, n, 1, dtype=DT, generator=g) + 0.5             # positive write vectors
    V = c * torch.randn(M, L, 1, d, dtype=DT, generator=g)           # V_l = c_l (x) b_l, b_l independent per block
    Z = P0 @ X0 + torch.einsum("lij,mljr->mir", P, V)
    second = Z.pow(2).sum((-1, -2)).mean().item()
    writes = V.pow(2).sum((-1, -2)).mean(0).sum().item()
    upper = X0.pow(2).sum().item() + writes
    lower = (X0.sum(0).pow(2).sum().item() + V.sum(-2).pow(2).sum(-1).mean(0).sum().item()) / n
    assert lower * 0.97 <= second <= upper * 1.03
    copies = X0[:1].expand(n, d)
    Zc = P0 @ copies + torch.einsum("lij,mljr->mir", P, V)
    deviation = (Zc - Zc.mean(-2, keepdim=True)).pow(2).sum((-1, -2)).mean().item()
    assert deviation <= writes * 1.03
    # a change with rows summing to 0 annihilates copies
    D = _doubly_stochastic(1, n, 10)[0] - P0
    assert torch.allclose(D @ copies, torch.zeros(n, d, dtype=DT), atol=1e-8)


def test_hyper_depth_bound_arithmetic():
    for alpha in (0.5, 0.75, 1.0):
        for L in (1, 4, 64, 1024):
            assert L * (1.3 * L ** -alpha) ** 2 * 0.7 ** 2 <= 1.3 ** 2 * 0.7 ** 2 + 1e-12
    assert 1024 * (1.3 * 1024 ** -0.25) ** 2 > 30 * 1.3 ** 2


# ----- (c) the rules compute from the claims -----------------------------------------------------------------------

def _op(graph, kind, index=0):
    return [op for op in graph.ops if op.kind == kind][index]


def _mix_op():
    g = Graph()
    n, m = g.dim("n", width=1), g.dim("m", width=1)
    return g.mix(g.input("w", (n,), encoding="dense"), g.input("x", (n, m), encoding="dense"), n, "y").producer


def test_mix_forward_drives_rule(monkeypatch):
    op = _mix_op()
    patch_claim(monkeypatch, rules, "WEIGHTED_SUM_ORTHOGONAL", _with_terms(
        WEIGHTED_SUM_ORTHOGONAL, ((("size", F(1, 3)), ("weight", F(1)), ("x", F(1)), ("factor", F(1))),)))
    assert rules.forward(op, [G, X], None, _Ctx(Assumptions(init_coherent=()))) == [N / 3 + G + X + FACTOR]
    patch_claim(monkeypatch, rules, "WEIGHTED_SUM_COHERENT", _with_terms(
        WEIGHTED_SUM_COHERENT, ((("size", F(2)), ("weight", F(1)), ("x", F(1)), ("factor", F(1))),)))
    assert rules.forward(op, [G, X], None, _Ctx(Assumptions(init_coherent=(op.output,)))) == [N * 2 + G + X + FACTOR]


def test_mix_backward_drives_rule(monkeypatch):
    op = _mix_op()
    patch_claim(monkeypatch, rules, "WEIGHTED_SUM_VJP", _with_terms(
        WEIGHTED_SUM_VJP, ((("grad", F(1)), ("weight", F(2)), ("factor", F(1))),)))
    patch_claim(monkeypatch, rules, "COEFFICIENT_GRADIENT", _with_terms(
        COEFFICIENT_GRADIENT, ((("grad", F(1)), ("count", F(2)), ("mean", F(1)), ("factor", F(1))),
                               COEFFICIENT_GRADIENT.terms[1])))
    dw, dx = rules.backward(op, [G, X], G, None, FACTOR, Assumptions())
    assert dx == G + G * 2 + FACTOR and dw == G + N * 2 + X + FACTOR


def test_sinkhorn_drives_rule(monkeypatch):
    g = Graph()
    n = g.dim("n", width=1)
    op = g.sinkhorn(g.input("z", (n, n), encoding="dense"), n, n, "B").producer
    patch_claim(monkeypatch, rules, "SINKHORN_ENTRIES", _with_terms(SINKHORN_ENTRIES, ((("size", F(-2)),),)))
    patch_claim(monkeypatch, rules, "SINKHORN_STEP_DERIVATIVE", _with_terms(
        SINKHORN_STEP_DERIVATIVE, ((("v", F(1)), ("size", F(-3))),)))
    ctx = _Ctx()
    assert rules.forward(op, [Mono()], None, ctx) == [N * -2]
    assert rules.delta(op, [Mono()], [X], None, ctx) == [X - N * 3]
    assert rules.backward(op, [Mono()], G, None, None, Assumptions()) == [G - N * 3]


def test_hyper_residual_drives_rule(monkeypatch):
    g = conformance_graph()
    op = _op(g, "hyper_residual")
    depth = op.attrs["depth"]
    stream, mixing, write, branch = Mono(), Mono(), Mono(), X
    patch_claim(monkeypatch, rules, "HYPER_STREAM_FORWARD", _with_terms(
        HYPER_STREAM_FORWARD, ((("stream", F(2)),), HYPER_STREAM_FORWARD.terms[1])))
    patch_claim(monkeypatch, rules, "HYPER_DEPTH_BOUND", _with_terms(
        HYPER_DEPTH_BOUND, ((("factor", F(1)), ("depth", F(1)), ("write", F(1)), ("branch", F(1)),
                             ("stream", F(-1))),)))
    ctx = _Ctx()
    assert rules.forward(op, [G, mixing, write, branch], None, ctx) == [G * 2]
    assert ctx.required == [FACTOR + depth + branch - G]
    patch_claim(monkeypatch, rules, "DOUBLY_STOCHASTIC_CONTRACTION", _with_terms(
        DOUBLY_STOCHASTIC_CONTRACTION, ((("x", F(3)),),)))
    assert rules.backward(op, [stream, mixing, write, branch], G, None, FACTOR, Assumptions())[0] == G * 3
    terms = rules.delta(op, [stream, mixing, write, branch], [X, None, None, None], None, ctx)
    assert terms == [X * 3]
    # the mixing's change acts on the trained stream's deviation (`copies`, ctx.deviation) through
    # claims.FIXED_SUM_ANNIHILATION, summed coherently over depth in the shared channel (n fixed: no gain over it)
    dm, dev = Mono.of(width=-1), Mono.of(depth=-1)
    ctx.devs = {op.inputs[0]: dev}
    assert rules.delta(op, [stream, mixing, write, branch], [None, dm, None, None], None, ctx) == [dm + dev + depth]
    patch_claim(monkeypatch, rules, "FIXED_SUM_ANNIHILATION", _with_terms(
        FIXED_SUM_ANNIHILATION, ((("change", F(1)), ("deviation", F(2))),)))
    assert rules.delta(op, [stream, mixing, write, branch], [None, dm, None, None], None, ctx) == [dm + dev * 2 + depth]
    # the deviation along the streams: one block's write, not summed over depth (claims.HYPER_STREAM_DEVIATION)
    ctx.channel, ctx.deviation_axis = rules.Channel.DEVIATION, op.inputs[0].dims[0].name
    dc = Mono.of(width=F(-1, 2))
    assert rules.delta(op, [stream, mixing, write, branch], [None, None, dc, None], None, ctx) == [FACTOR + dc + branch]
    patch_claim(monkeypatch, rules, "HYPER_STREAM_DEVIATION", _with_terms(
        HYPER_STREAM_DEVIATION, (HYPER_STREAM_DEVIATION.terms[0], ((("factor", F(1)), ("write", F(2)))))))
    assert rules.delta(op, [stream, mixing, write, branch], [None, None, dc, None], None, ctx) == [
        FACTOR + (dc + branch) * 2]


def test_rules_read_these_claims():
    from tensor_engine.primitives import PRIMITIVES
    used = set(PRIMITIVES["mix"].claims) | set(PRIMITIVES["sinkhorn"].claims) | set(PRIMITIVES["hyper_residual"].claims)
    assert used == {c.name.upper() for c in CLAIMS} - {"DOUBLY_STOCHASTIC_PRODUCT", "DOUBLY_STOCHASTIC_MEAN"}


def test_attains_entries_name_known_claims():
    from tensor_engine.claims import CLAIMS as ALL
    for (kind, direction, source, term, role), value in ATTAINS_ENTRIES.items():
        assert source in ALL and 0 <= term < len(ALL[source].terms)
        how, _, detail = value.partition(":")
        assert how in ("exact", "lower", "upper_only")


# ----- (d) Lean templates -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_templates_fill(claim):
    templates = [claim.lean_identity] + ([claim.lean_scaling] if claim.lean_scaling is not None else [])
    for template in templates:
        filled = claim._fill(template)
        assert "{c" not in filled and "{k_" not in filled
    assert "Ops." not in claim.lean_identity
    assert claim.lean_identity.count("(") == claim.lean_identity.count(")")
    if claim.lean_scaling is not None:
        for i, term in enumerate(claim.terms):
            for name, _ in term:
                assert f"{{c{i}_{name}}}" in claim.lean_scaling


@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_renders(claim):
    text = claim.lean()
    assert f"def {claim.name}_identity : Prop" in text
    assert (f"def {claim.name}_scaling : Prop" in text) == (claim.lean_scaling is not None)
