"""Area StreamMix: the claims in tensor_engine/claims/streammix.py (weighted sums, the executed Sinkhorn, stream
mixing, the multi-stream residual's depth reading).

(a) the Sinkhorn step derivative's premise link and the executed Sinkhorn's floor and column defects;
(b) the rules compute from the claims: patching a claim changes the rule (mix, sinkhorn, hyper_residual);
(c) the Lean templates fill.
The identities themselves are proved in Lean (`Proofs/StreamMix`).
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from tensor_engine import Assumptions, Graph, Mono, rules
from tensor_engine.claims.streammix import (AREA, CLAIMS, COEFFICIENT_GRADIENT, COLUMN_SUBSTOCHASTIC_TRANSPORT,
                                            FIXED_SUM_ANNIHILATION, HYPER_DEPTH_BOUND, HYPER_DEPTH_SUM_COHERENT,
                                            HYPER_STREAM_DEVIATION, SINKHORN_EXECUTED, SINKHORN_STEP_DERIVATIVE,
                                            WEIGHTED_SUM_COHERENT, WEIGHTED_SUM_ORTHOGONAL, WEIGHTED_SUM_VJP)
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.torch_ops import sinkhorn
from tests.patching import patch_claim, without_facts

ROOT = Path(__file__).resolve().parents[1]
F = Fraction
DT = torch.float64
N = Mono.of(width=1)
X, G, FACTOR = Mono.of(width=F(-1, 3)), Mono.of(width=F(-1, 2), depth=F(1, 5)), Mono.of(width=F(-1, 4))


def _with_terms(claim, terms):
    return replace(claim, terms=terms)


class _Ctx:
    channel = rules.Channel.SHARED
    deviation_axis = None
    tied = False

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


# ----- (a) executed Sinkhorn ------------------------------------------------------------------------------------------------

def test_area_and_claim_names():
    assert AREA == "StreamMix"
    assert [c.name for c in CLAIMS] == [
        "weighted_sum_coherent", "coherent_sum", "weighted_sum_orthogonal", "coefficient_gradient", "weighted_sum_vjp",
        "sinkhorn_step_derivative", "sinkhorn_executed", "fixed_sum_annihilation",
        "hyper_stream_deviation", "hyper_deviation_sum",
        "column_substochastic_transport", "hyper_depth_bound", "hyper_depth_sum_coherent"]



def test_sinkhorn_step_derivative_rests_on_bounded_logits():
    """The Stated that decides the iterates' entries links the claim."""
    from tensor_engine.primitives.sinkhorn import BOUNDED_LOGITS
    from tensor_engine.claims import CLAIMS as ALL_CLAIMS
    assert BOUNDED_LOGITS in ALL_CLAIMS["sinkhorn_step_derivative"].rests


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


# ----- (b) the rules compute from the claims -----------------------------------------------------------------------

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
    from tensor_engine.defn import fold
    from tensor_engine.primitives import PRIMITIVES
    used = set(PRIMITIVES["mix"].claims) | set(PRIMITIVES["sinkhorn"].claims) | set(PRIMITIVES["hyper_residual"].claims)
    used.update(fold.CLAIMS)  # accumulation across blocks, not the one-step rules
    from tensor_engine.claims.sinkhorn_sensitivity import CLAIMS as SENSITIVITY
    area = {c.name.upper() for c in CLAIMS + SENSITIVITY}
    # what they read outside the area and its Sinkhorn sensitivity: the product change (Elementwise) and the sum gains
    # (Sums), through shared helpers
    outside = used - area
    assert outside == {"MUL_DELTA", "EQUICORRELATED_SUM"}
    # the rest of the area is the certificate checker's: each such claim names it, and the verified core names the claim
    checker = {c.name for c in CLAIMS if "derivation certificate checker" in c.used_by}
    assert area - used == {name.upper() for name in checker}
    core = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "formal/TensorEngine/Core").glob("*.lean"))
    assert all(f'"{name}"' in core for name in checker)


# ----- (c) Lean templates -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_templates_fill(claim):
    templates = [claim.lean_identity] + ([claim.lean_scaling] if claim.lean_scaling is not None else [])
    for template in templates:
        filled = claim._fill(template)
        assert "{c" not in filled and "{k_" not in filled
    # the executed-map claims read the Lean executed ops checked against `torch_ops` (`Ops.sinkhorn`, `Ops.hyperUpdate`)
    executed = {SINKHORN_EXECUTED: "Ops.sinkhorn", HYPER_DEPTH_SUM_COHERENT: "Ops.hyperUpdate"}
    assert executed.get(claim, "") in claim.lean_identity
    if claim.lean_scaling is not None:
        for i, term in enumerate(claim.terms):
            for name, _ in term:
                assert f"{{c{i}_{name}}}" in claim.lean_scaling
