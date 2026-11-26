"""Area StreamMix: the claims in tensor_engine/claims/streammix.py (weighted sums, the executed Sinkhorn, stream
mixing, the multi-stream residual's depth reading).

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
from tensor_engine.claims.streammix import (AREA, CLAIMS, COEFFICIENT_GRADIENT,
                                            COLUMN_SUBSTOCHASTIC_TRANSPORT, FIXED_SUM_ANNIHILATION, HYPER_DEPTH_BOUND,
                                            HYPER_DEPTH_SUM_COHERENT, HYPER_STREAM_DEVIATION, SINKHORN_EXECUTED,
                                            SINKHORN_STEP_DERIVATIVE, WEIGHTED_SUM_COHERENT,
                                            WEIGHTED_SUM_NONNEGATIVE, WEIGHTED_SUM_ORTHOGONAL, WEIGHTED_SUM_VJP)
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.torch_ops import sinkhorn
from tests import bands
from tests.patching import patch_claim, without_facts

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

    def regime(self, *args):
        pass


# ----- (a) readings ------------------------------------------------------------------------------------------------

def test_area_and_claim_names():
    assert AREA == "StreamMix"
    assert [c.name for c in CLAIMS] == [
        "weighted_sum_coherent", "weighted_sum_orthogonal", "weighted_sum_nonnegative", "coefficient_gradient",
        "weighted_sum_vjp", "sinkhorn_step_derivative", "sinkhorn_executed", "fixed_sum_annihilation",
        "hyper_stream_deviation", "column_substochastic_transport", "hyper_depth_bound", "hyper_depth_sum_coherent"]


def test_weighted_sum_readings():
    size, w, x = Mono.of(width=1), Mono.of(width=-1), Mono.of(depth=F(1, 2))
    assert WEIGHTED_SUM_COHERENT.exponent(size=size, weight=w, x=x, factor=FACTOR) == [size + w + x + FACTOR]
    assert WEIGHTED_SUM_ORTHOGONAL.exponent(size=size, weight=w, x=x, factor=FACTOR) == [size / 2 + w + x + FACTOR]
    assert WEIGHTED_SUM_NONNEGATIVE.exponent(weight=w, x=x, factor=FACTOR) == [w + x + FACTOR]
    assert COEFFICIENT_GRADIENT.exponent(grad=G, count=size, mean=x, noise=x, factor=FACTOR) == [
        G + size + x + FACTOR, G + size / 2 + x + FACTOR]
    assert WEIGHTED_SUM_VJP.exponent(grad=G, weight=w, factor=FACTOR) == [G + w + FACTOR]


def test_stream_readings():
    s, k, d, c, b = Mono(), Mono.of(depth=-1), Mono.of(depth=1), Mono(), Mono.of(width=F(-1, 2))
    assert HYPER_DEPTH_BOUND.exponent(factor=k, depth=d, write=c, branch=b, stream=s) == [k + d / 2 + c + b - s]
    assert HYPER_DEPTH_SUM_COHERENT.exponent(factor=k, depth=d, write=c, branch=b, stream=s) == [k + d + c + b - s]
    assert HYPER_STREAM_DEVIATION.exponent(eps=k, change=c, mean=b) == [k + c + b]
    assert SINKHORN_EXECUTED.exponent(eps=k, change=G, size=N) == [k + G, N * -1]
    assert FIXED_SUM_ANNIHILATION.exponent(change=k, deviation=b) == [k + b]
    assert SINKHORN_STEP_DERIVATIVE.exponent(v=G, size=N) == [G - N]
    assert COLUMN_SUBSTOCHASTIC_TRANSPORT.exponent(x=X) == [X]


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
    squares = (s * u.sum(1)).pow(2)
    want = s ** 2 * scale.pow(2).sum().item()
    assert abs(squares.mean().item() - want) < bands.mean(squares.numpy())


def _moments(u):
    """(E[y^2] / sum_i E[u_i^2] at s = 1, the summed raw cross moments, the summed correlations) of terms ``u``
    (outcomes x terms, equiprobable outcomes), exactly."""
    gram = u.T @ u / u.shape[0]
    diag = gram.diagonal()
    cross = gram.sum() - diag.sum()
    corr = (gram / (diag[:, None] * diag[None, :]).sqrt()).sum() - u.shape[1]
    return (gram.sum() / diag.sum()).item(), cross.item(), corr.item()


def test_weighted_sum_nonnegative_endpoints():
    """Equal copies reach the upper end n, orthogonal terms the lower end 1 (summed cross moment 0); (Z, Z, Z, Z, -4Z)
    has positive summed correlations but a negative summed cross moment: outside the hypothesis, the lower side
    fails (y = 0)."""
    z = torch.tensor([[1.0], [-1.0]], dtype=DT)
    copies = z.expand(2, 4)
    signs = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=DT)  # orthogonal
    cancelling = z * torch.tensor([1.0, 1.0, 1.0, 1.0, -4.0], dtype=DT)
    assert _moments(copies) == (4.0, 12.0, 12.0)
    assert _moments(signs) == (1.0, 0.0, 0.0)
    assert _moments(cancelling) == (0.0, -20.0, 4.0)


def test_coefficient_gradient_monte_carlo():
    g = torch.Generator().manual_seed(1)
    M, K, s, sigma = 400_000, 6, 0.8, 1.3
    grad = torch.tensor([1.0, -2.0, 0.5, 3.0, -1.0, 0.25], dtype=DT)
    mu = torch.tensor([0.3, 0.1, -0.4, 0.2, 0.0, 1.0], dtype=DT)
    xi = torch.randn(M, K, generator=g, dtype=DT) * sigma
    squares = (s * (grad * (mu + xi)).sum(1)).pow(2)
    want = s ** 2 * ((grad * mu).sum().item() ** 2 + grad.pow(2).sum().item() * sigma ** 2)
    assert abs(squares.mean().item() - want) < bands.mean(squares.numpy())


def test_weighted_sum_vjp_by_autograd():
    torch.manual_seed(2)
    n, m, s = 4, 5, 0.7
    w = torch.randn(n, dtype=DT, requires_grad=True)
    x = torch.randn(n, m, dtype=DT, requires_grad=True)
    g = torch.randn(m, dtype=DT)
    (g * (s * (w[:, None] * x).sum(0))).sum().backward()
    assert torch.allclose(x.grad, s * w[:, None].detach() * g)
    assert torch.allclose(w.grad, s * (g * x.detach()).sum(1))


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


EPS = (0.0, 1e-6, 0.05)


def _executed(batch, n, seed, eps, iters=5, spread=2.0):
    """Shipped Sinkhorn outputs and their logits' range kappa."""
    torch.manual_seed(seed)
    logits = torch.rand(batch, n, n, dtype=DT) * spread
    kappa = (logits.amax((-1, -2)) - logits.amin((-1, -2))).exp()
    return sinkhorn(logits, iters=iters, eps=eps), kappa


@pytest.mark.parametrize("eps", EPS)
@pytest.mark.parametrize("iters", (1, 2, 20))
def test_sinkhorn_executed_floor_and_defects(eps, iters):
    """The last column step's y is read back from the shipped output (y_ik = M_ik (s_k + eps), s_k = eps c_k / (1 - c_k));
    its row sums give the floor, and the column defects are at least eps / (n (1 + n eps) + eps)."""
    n = 4
    M, kappa = _executed(30, n, 11, eps, iters)
    cols = M.sum(-2)
    assert (M > 0).all() and (cols <= 1 + 1e-12).all()
    assert (1 - cols >= eps / (n * (1 + n * eps) + eps) - 1e-12).all()
    if eps == 0:
        assert torch.allclose(cols, torch.ones_like(cols))
        rho_ratio = torch.ones(30, dtype=DT)
    else:
        y = M * (eps * cols / (1 - cols) + eps)[:, None, :]
        rows = y.sum(-1)
        assert iters == 1 or (rows < 1).all()
        rho_ratio = rows.amin(-1) / rows.amax(-1)
    floor = cols[:, None, :] * (rho_ratio / (n * kappa ** 2))[:, None, None]
    assert (M >= floor - 1e-12).all()


@pytest.mark.parametrize("eps", EPS)
def test_column_substochastic_transport(eps):
    P, _ = _executed(40, 5, 12, eps)
    Q, _ = _executed(40, 5, 13, eps)
    torch.manual_seed(14)
    v, g = torch.randn(40, 5, 7, dtype=DT), torch.randn(40, 5, 7, dtype=DT)
    bound = v.abs().amax(-2, keepdim=True)
    assert ((P.transpose(-1, -2) @ v).abs() <= bound + 1e-12).all()                 # max over streams, forward
    assert ((P @ g).abs().sum(-2) <= g.abs().sum(-2) + 1e-12).all()                 # sum over streams, backward
    R = P @ Q
    a, b = P.sum(-2).amax(-1), Q.sum(-2).amax(-1)
    assert (R >= 0).all() and (R.sum(-2) <= (a * b)[:, None] + 1e-12).all()
    x = torch.randn(40, 1, 7, dtype=DT)
    assert torch.allclose(P.transpose(-1, -2) @ x.expand(40, 5, 7), P.sum(-2)[..., None] * x)


@pytest.mark.parametrize("eps", EPS)
def test_hyper_stream_deviation_one_step(eps):
    M, _ = _executed(50, 4, 15, eps)
    torch.manual_seed(16)
    v, m = torch.randn(50, 4, 6, dtype=DT), torch.randn(50, 1, 6, dtype=DT)
    delta = M.amin((-1, -2))[:, None, None]
    cols = M.sum(-2)
    lo, hi = (1 - cols.amax(-1))[:, None, None], (1 - cols.amin(-1))[:, None, None]
    R = (v - m).abs().amax((-1, -2), keepdim=True)
    rate = 1 - 4 * delta - lo
    centre = delta * v.sum(-2, keepdim=True) + rate * m
    assert ((M.transpose(-1, -2) @ v - centre).abs() <= rate * R + (hi - lo) * m.abs() + 1e-12).all()


def test_hyper_stream_deviation_over_depth_forcing_and_leak():
    """Copies through L executed blocks without writes: exact column sums keep them copies; eps > 0 forces a deviation
    that stays within the geometric bound sup((eta_hi - eta_lo) |m|) / (n delta + eta_lo) at every depth, grows
    linearly with small eps, and leaks the mean by at least (1 - eta_lo)^L."""
    n, d, L = 4, 6, 256
    torch.manual_seed(17)
    x = torch.randn(1, d, dtype=DT)
    floors = {}
    for eps in (*EPS, 1e-3):
        M, _ = _executed(L, n, 18, eps)
        state, deviations, gaps, forcing = x.expand(n, d), [], [], []
        for layer in range(L):
            cols = M[layer].sum(-2)
            mean = state.mean(-2, keepdim=True)
            gaps.append(n * M[layer].min() + 1 - cols.max())
            forcing.append((cols.max() - cols.min()) * mean.abs().max())
            state = M[layer].T @ state
            deviations.append((state - state.mean(-2, keepdim=True)).abs().max())
        bound = max(forcing) / min(gaps)
        assert all(dev <= bound + 1e-12 for dev in deviations)
        floors[eps] = max(deviations)
        eta_lo = 1 - max(M[layer].sum(-2).max() for layer in range(L))
        assert state.mean(-2).abs().max() <= (1 - eta_lo) ** L * x.abs().max() + 1e-12
    assert floors[0.0] < 1e-14                      # roundoff only
    assert floors[1e-6] > 0 and 0.5 < floors[1e-3] / floors[1e-6] / 1e3 < 2


def test_hyper_depth_bound_arithmetic():
    for alpha in (0.5, 0.75, 1.0):
        for L in (1, 4, 64, 1024):
            assert L * (1.3 * L ** -alpha) ** 2 * 0.7 ** 2 <= 1.3 ** 2 * 0.7 ** 2 + 1e-12
    assert 1024 * (1.3 * 1024 ** -0.25) ** 2 > 30 * 1.3 ** 2


def test_hyper_depth_sum_coherent_identity():
    """The executed stack (`hyper_update`, executed Sinkhorn mixings): its writes' part is within n L s^2 sum_l
    ||c_l||^2 ||b_l||^2 for random writes and branches; at eps = 0 one write c = 1, b in every block gives s L b on
    every stream."""
    from tensor_engine.torch_ops import hyper_update
    gen = torch.Generator().manual_seed(0)
    for L, n, d, s in ((1, 1, 3, 0.7), (5, 4, 7, -1.3), (32, 3, 2, 0.2)):
        x = y = torch.randn(n, d, generator=gen, dtype=DT)
        budget = 0.0
        for _ in range(L):
            m = sinkhorn(torch.randn(n, n, generator=gen, dtype=DT))
            c, b = torch.randn(n, generator=gen, dtype=DT), torch.randn(d, generator=gen, dtype=DT)
            x, y = hyper_update(x, m, c, b, s), hyper_update(y, m, c, b, 0.0)
            budget += c.pow(2).sum().item() * b.pow(2).sum().item()
        assert (x - y).pow(2).sum() <= n * L * s ** 2 * budget * (1 + 1e-12)
        x = y = torch.randn(n, d, generator=gen, dtype=DT)
        b = torch.randn(d, generator=gen, dtype=DT)
        for _ in range(L):
            m = sinkhorn(torch.randn(n, n, generator=gen, dtype=DT), eps=0.0)
            x, y = hyper_update(x, m, torch.ones(n, dtype=DT), b, s), hyper_update(y, m, torch.ones(n, dtype=DT), b, 0.0)
        assert torch.allclose(x - y, (s * L * b).expand(n, d))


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
    every = Assumptions(init_coherent=((op.output, tuple(d.name for d in op.attrs["over"])),))
    assert rules.forward(op, [G, X], None, _Ctx(every)) == [N * 2 + G + X + FACTOR]


def test_a_fixed_size_mix_forward_drives_the_nonnegative_rule(monkeypatch):
    """Over a fixed n, coherent or not, the forward reads `weighted_sum_nonnegative`."""
    g = Graph()
    n, m = g.dim("n"), g.dim("m", width=1)
    op = g.mix(g.input("w", (n,), encoding="dense"), g.input("x", (n, m), encoding="dense"), n, "y").producer
    patch_claim(monkeypatch, rules, "WEIGHTED_SUM_NONNEGATIVE", _with_terms(
        WEIGHTED_SUM_NONNEGATIVE, ((("weight", F(2)), ("x", F(1)), ("factor", F(1))),)))
    every = Assumptions(init_coherent=((op.output, ("n",)),))
    for assumptions in (Assumptions(init_coherent=()), every):
        assert rules.forward(op, [G, X], None, _Ctx(assumptions)) == [G * 2 + X + FACTOR]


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
    exact = g.sinkhorn(g.input("z", (n, n), encoding="dense"), n, n, "B", eps=0).producer
    positive = g.sinkhorn(g.input("z_positive", (n, n), encoding="dense"), n, n, "B_positive").producer
    patch_claim(monkeypatch, rules, "SINKHORN_EXECUTED", _with_terms(
        SINKHORN_EXECUTED, SINKHORN_EXECUTED.terms[:1] + ((("size", F(-5)),),)))
    patch_claim(monkeypatch, rules, "SINKHORN_STEP_DERIVATIVE", _with_terms(
        SINKHORN_STEP_DERIVATIVE, ((("v", F(1)), ("size", F(-3))),)))
    ctx = _Ctx()
    for op in (exact, positive):
        assert rules.forward(op, [Mono()], None, ctx) == [N * -5]
    assert rules.delta(exact, [Mono()], [X], None, ctx) == [X - N * 3]
    assert rules.backward(exact, [Mono()], G, None, None, Assumptions()) == [G - N * 3]


def test_sinkhorn_fixed_sums_reads_executed_claim(monkeypatch):
    """The fixed-sum rule is justified by the executed map, not only by an abstract normalization."""
    from tensor_engine.primitives import of

    graph = Graph()
    rows, cols = graph.dim("rows", width=1), graph.dim("cols", width=1)
    op = graph.sinkhorn(graph.input("z", (rows, cols), encoding="dense"), rows, cols, "B", eps=0).producer
    assert of(op).fixed_sums(op) == frozenset({op.output.dims.index(rows)})
    patch_claim(monkeypatch, rules, "SINKHORN_EXECUTED", without_facts(SINKHORN_EXECUTED, "eps_zero_column_sums_one"))
    assert of(op).fixed_sums(op) == frozenset()


def test_hyper_residual_drives_rule(monkeypatch):
    stream, mixing, write, branch = Mono(), Mono(), Mono(), X
    xs = [stream, mixing, write, branch]
    exact, executed = (_op(conformance_graph(eps=eps), "hyper_residual") for eps in (0.0, 1e-6))
    depth, eps = executed.attrs["depth"], executed.attrs["defect"]
    assert exact.attrs["defect"] is None and eps == -depth
    patch_claim(monkeypatch, rules, "HYPER_DEPTH_BOUND", _with_terms(
        HYPER_DEPTH_BOUND, ((("factor", F(1)), ("depth", F(1)), ("write", F(1)), ("branch", F(1)),
                             ("stream", F(-1))),)))
    ctx = _Ctx()
    assert rules.forward(executed, [G, mixing, write, branch], None, ctx) == [G]
    ctx = _Ctx()
    assert rules.forward(exact, [G, mixing, write, branch], None, ctx) == [G]
    assert ctx.required == [FACTOR + depth + branch - G]
    # writes read as one vector (`Assumptions.depth_tied`) take the coherent bound
    patch_claim(monkeypatch, rules, "HYPER_DEPTH_SUM_COHERENT", _with_terms(
        HYPER_DEPTH_SUM_COHERENT, ((("factor", F(1)), ("depth", F(3)), ("write", F(1)), ("branch", F(1)),
                                    ("stream", F(-1))),)))
    ctx = _Ctx(Assumptions(depth_tied=(exact.output.name,)))
    assert rules.forward(exact, [G, mixing, write, branch], None, ctx) == [G]
    assert ctx.required == [FACTOR + depth * 3 + branch - G]
    ctx = _Ctx()
    patch_claim(monkeypatch, rules, "COLUMN_SUBSTOCHASTIC_TRANSPORT", _with_terms(
        COLUMN_SUBSTOCHASTIC_TRANSPORT, ((("x", F(2)),),)))
    assert rules.backward(executed, xs, G, None, FACTOR, Assumptions())[0] == G * 2
    assert rules.delta(executed, xs, [X, None, None, None], None, ctx) == [X * 2]
    # a mixing change acts on the trained stream's deviation (`copies`, ctx.deviation: FIXED_SUM_ANNIHILATION) and,
    # for eps > 0, on the mean through its column sums (HYPER_STREAM_DEVIATION), summed coherently over depth
    dm, dev = Mono.of(width=-1), Mono.of(depth=-1)
    ctx.devs = {op.inputs[0]: dev for op in (exact, executed)}
    assert rules.delta(exact, xs, [None, dm, None, None], None, ctx) == [dm + dev + depth]
    patch_claim(monkeypatch, rules, "FIXED_SUM_ANNIHILATION", _with_terms(
        FIXED_SUM_ANNIHILATION, ((("change", F(1)), ("deviation", F(2))),)))
    patch_claim(monkeypatch, rules, "HYPER_STREAM_DEVIATION", _with_terms(
        HYPER_STREAM_DEVIATION, ((("eps", F(3)), ("change", F(1)), ("mean", F(1))),)))
    assert rules.delta(exact, xs, [None, dm, None, None], None, ctx) == [dm + dev * 2 + depth]
    # the deviation along the streams: one block's write and the mixing's deviation on the deviation and the mean
    ctx.channel, ctx.deviation_axis = rules.Channel.DEVIATION, executed.inputs[0].dims[0].name
    dc = Mono.of(width=F(-1, 2))
    assert rules.delta(executed, xs, [None, None, dc, None], None, ctx) == [dc + branch + FACTOR]
    assert rules.delta(exact, xs, [X, dm, None, None], None, ctx) == [X * 2, dm + X * 2]


def test_rules_read_these_claims():
    from tensor_engine.primitives import PRIMITIVES
    used = set(PRIMITIVES["mix"].claims) | set(PRIMITIVES["sinkhorn"].claims) | set(PRIMITIVES["hyper_residual"].claims)
    from tensor_engine.claims.sinkhorn_sensitivity import CLAIMS as SENSITIVITY
    area = {c.name.upper() for c in CLAIMS + SENSITIVITY}
    # what they read outside the area and its Sinkhorn sensitivity: the product change (Elementwise) and the sum gains
    # (Sums), through shared helpers
    outside = used - area
    assert outside == {"MUL_DELTA", "EQUICORRELATED_SUM"}
    assert used - outside == area


# ----- (d) Lean templates -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_templates_fill(claim):
    templates = [claim.lean_identity] + ([claim.lean_scaling] if claim.lean_scaling is not None else [])
    for template in templates:
        filled = claim._fill(template)
        assert "{c" not in filled and "{k_" not in filled
    # the executed-map claims read the Lean executed ops checked against `torch_ops` (`Ops.sinkhorn`, `Ops.hyperUpdate`)
    executed = {SINKHORN_EXECUTED: "Ops.sinkhorn", HYPER_DEPTH_SUM_COHERENT: "Ops.hyperUpdate"}
    assert ("Ops." in claim.lean_identity) == (claim in executed)
    assert "Ops." not in claim.lean_identity.replace(executed.get(claim, "Ops."), "")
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
