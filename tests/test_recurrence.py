"""The recurrence primitives: the gated delta-rule scan (`primitives.delta_rule`), the short causal convolution
(`primitives.shortconv`) and the bounded decay gate (`activations.bounded_decay`).


* executors against independent references: a per-step matrix recurrence and the unrolled sum over positions (the
  claims' closed form) for the scan; a loop over taps for the convolution; the one-step gradients against autograd;
* rules on small graphs: the read's scale, the memory as an axis, the stability requirement on beta ||k||^2;
* the frontend: a Kimi-Delta-Attention block traced along width and depth, derived with Adam, Muon and HyperP;
* conformance in the K3 regime (heads grow, head dim fixed) and along the sequence length.
"""
import math
from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest
import torch
import torch.nn.functional as F
from scipy import stats
from torch import nn

from tensor_engine import ADAM, MUON, Assumptions, Graph, Mono, derive, derive_for, parameterize, validate
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.solve import resolve_assumptions
from tensor_engine.activations import (ACTIVATIONS, DECAY_FLOAT32_GAP, DECAY_LOG_FLOOR, Float32Contraction,
                                       bounded_decay)
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.exponents import ONE, mono_min
from tensor_engine.graph import AVERAGED, SUMMED, Dim
from tensor_engine.solve import ORDER_SELECTION, evaluate_resolved
from tensor_engine.frontend import trace
from tensor_engine.geometry import HYPERP
from tensor_engine.lipschitz import layout_of
from tensor_engine.torch_ops import delta_rule
from tensor_engine.primitives.shortconv import _depthwise_conv1d, short_conv
from tensor_engine.primitives import of
from tensor_engine.primitives.delta_rule import TRAINED_MEMORY, DeltaRule, conformance_graph, effective_memory
from tensor_engine.rules import aligned_gain, coherent_average_names
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine.assumptions import Coherence
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, Check, Deviation, engine_slope, conformance, expect,
                                    expected_quantities, fired, measure, measured, off, powered_seeds, stale)

from tests.known_misses import listed
from tests.test_lineage import READ_SIZES, _conformance
from tests.patching import register_activation
from tests.slope_null import expected_miss
from tests.rank_counts import first_step_crossed

from .slope_checks import ratio_check, slope_check

pytestmark = pytest.mark.usefixtures("one_thread")


DT = torch.float64
n = lambda p: Mono.of(width=p)  # noqa: E731


# ===== the scan's executor ==========================================================================================

def _inputs(B=2, T=7, H=3, dk=5, dv=4, decay="channel", beta=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(B, T, H, dk, generator=g), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dk, generator=g), dim=-1)
    v = torch.randn(B, T, H, dv, generator=g)
    a = None
    if decay == "channel":
        a = torch.exp(DECAY_LOG_FLOOR * torch.sigmoid(torch.randn(B, T, H, dk, generator=g)))
    elif decay == "head":
        a = torch.rand(B, T, H, generator=g)
    b = torch.sigmoid(torch.randn(B, T, H, generator=g)) if beta else None
    return q, k, v, a, b


def _transition(a, b, k, erase):
    """A_t = (I - e beta k k^T) Diag(alpha) as a matrix (float64)."""
    dk = k.shape[0]
    alpha = torch.ones(dk, dtype=DT) if a is None else (
        a.double() if a.dim() else a.double() * torch.ones(dk, dtype=DT))
    beta = 1.0 if b is None else float(b)
    erase_term = beta * torch.outer(k.double(), k.double()) if erase else torch.zeros(dk, dk, dtype=DT)
    return (torch.eye(dk, dtype=DT) - erase_term) @ torch.diag(alpha)


def _reference_scan(q, k, v, a, b, erase):
    """The per-step recurrence with explicit matrices, one (batch, head) at a time."""
    B, T, H, _ = q.shape
    out = torch.zeros(B, T, H, v.shape[-1], dtype=DT)
    for bi in range(B):
        for h in range(H):
            S = torch.zeros(q.shape[-1], v.shape[-1], dtype=DT)
            for t in range(T):
                at = None if a is None else a[bi, t, h]
                bt = None if b is None else b[bi, t, h]
                beta = 1.0 if bt is None else float(bt)
                S = _transition(at, bt, k[bi, t, h], erase) @ S + beta * torch.outer(k[bi, t, h].double(),
                                                                                       v[bi, t, h].double())
                out[bi, t, h] = S.T @ q[bi, t, h].double()
    return out


def _unrolled(q, k, v, a, b, erase):
    """o_t = sum_{s <= t} beta_s (q_t . Phi(t, s) k_s) v_s, Phi(t, s) = A_t ... A_{s+1} (claims.DELTA_RULE_UNROLL)."""
    B, T, H, _ = q.shape
    out = torch.zeros(B, T, H, v.shape[-1], dtype=DT)
    for bi in range(B):
        for h in range(H):
            A = [_transition(None if a is None else a[bi, t, h], None if b is None else b[bi, t, h], k[bi, t, h], erase)
                 for t in range(T)]
            for t in range(T):
                for s in range(t + 1):
                    phi = torch.eye(q.shape[-1], dtype=DT)
                    for r in range(s + 1, t + 1):
                        phi = A[r] @ phi
                    beta = 1.0 if b is None else float(b[bi, s, h])
                    score = beta * (q[bi, t, h].double() @ phi @ k[bi, s, h].double())
                    out[bi, t, h] += score * v[bi, s, h].double()
    return out


@pytest.mark.parametrize("decay", ["channel", "head", None])
@pytest.mark.parametrize("erase", [True, False])
@pytest.mark.parametrize("beta", [True, False])
def test_scan_matches_the_reference_recurrence_and_the_unrolled_sum(decay, erase, beta):
    q, k, v, a, b = _inputs(decay=decay, beta=beta)
    got = delta_rule(q, k, v, a, b, erase=erase).double()
    ref = _reference_scan(q, k, v, a, b, erase)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref, _unrolled(q, k, v, a, b, erase), atol=1e-10)


def test_scan_without_decay_or_erasure_is_causal_linear_attention():
    q, k, v, _, _ = _inputs(decay=None, beta=False)
    scores = torch.einsum("bthd,bshd->bhts", q, k).tril()
    want = torch.einsum("bhts,bshv->bthv", scores, v)
    assert torch.allclose(delta_rule(q, k, v, erase=False), want, atol=1e-5)


def test_scan_takes_several_lead_dims_and_keeps_dtype():
    g = torch.Generator().manual_seed(1)
    q, k = (F.normalize(torch.randn(2, 5, 2, 3, 4, generator=g), dim=-1) for _ in range(2))
    v = torch.randn(2, 5, 2, 3, 6, generator=g)
    flat = delta_rule(q.flatten(2, 3), k.flatten(2, 3), v.flatten(2, 3))
    assert torch.allclose(delta_rule(q, k, v).flatten(2, 3), flat, atol=1e-6)
    assert delta_rule(q.double(), k.double(), v.double()).dtype == DT


def test_state_is_contracted_and_bounded():
    """With ||k|| = 1, beta in [0, 1] and alpha <= amax < 1 the transition and its transpose contract by amax
    (claims.DELTA_RULE_CONTRACTION) and the state stays below max_t ||beta_t k_t v_t[j]|| / (1 - amax) per column
    (claims.DELTA_RULE_STATE_BOUND)."""
    g = torch.Generator().manual_seed(2)
    dk, dv, T, amax = 6, 3, 200, 0.9
    S = torch.zeros(dk, dv, dtype=DT)
    write = 0.0
    for _ in range(T):
        k = F.normalize(torch.randn(dk, generator=g, dtype=DT), dim=0)
        v = torch.randn(dv, generator=g, dtype=DT)
        beta = float(torch.rand(1, generator=g))
        alpha = amax * torch.rand(dk, generator=g, dtype=DT)
        A = (torch.eye(dk, dtype=DT) - beta * torch.outer(k, k)) @ torch.diag(alpha)
        x = torch.randn(dk, generator=g, dtype=DT)
        assert (A @ x).norm() <= amax * x.norm() + 1e-12 and (A.T @ x).norm() <= amax * x.norm() + 1e-12
        S = A @ S + beta * torch.outer(k, v)
        write = max(write, float((beta * v.abs()).max()))
        assert (S.norm(dim=0) <= write / (1 - amax) + 1e-9).all()
    # an erasure with beta ||k||^2 > 2 is not a contraction: the factor along k exceeds 1 in magnitude
    k = F.normalize(torch.randn(dk, generator=g, dtype=DT), dim=0)
    assert ((torch.eye(dk, dtype=DT) - 2.5 * torch.outer(k, k)) @ k).norm() > 1


def test_one_step_gradients_match_autograd():
    """The vector-Jacobian products of one step of the scan (claims.DELTA_RULE_BACKWARD_KEY / _BETA / _DECAY) and of
    the read (_QUERY)."""
    g = torch.Generator().manual_seed(3)
    dk, dv = 5, 4
    for e in (1.0, 0.0):
        S, G = (torch.randn(dk, dv, generator=g, dtype=DT) for _ in range(2))
        k = torch.randn(dk, generator=g, dtype=DT, requires_grad=True)
        v = torch.randn(dv, generator=g, dtype=DT)
        alpha = torch.rand(dk, generator=g, dtype=DT, requires_grad=True)
        beta = torch.tensor(0.7, dtype=DT, requires_grad=True)
        X = alpha[:, None] * S
        step = X - e * beta * torch.outer(k, k @ X) + beta * torch.outer(k, v)
        (G * step).sum().backward()
        with torch.no_grad():
            Xd, kd = alpha[:, None] * S, k
            dk_ = beta * (G @ v) - e * beta * (G @ (Xd.T @ kd) + alpha * (S @ (G.T @ kd)))
            dbeta = kd @ G @ v - e * kd @ G @ (Xd.T @ kd)
            dalpha = (S * (G - e * beta * torch.outer(kd, G.T @ kd))).sum(1)
        assert torch.allclose(k.grad, dk_) and torch.allclose(beta.grad, dbeta) and torch.allclose(alpha.grad, dalpha)
    q = torch.randn(dk, generator=g, dtype=DT, requires_grad=True)
    dout = torch.randn(dv, generator=g, dtype=DT)
    ((S.T @ q) @ dout).backward()
    assert torch.allclose(q.grad, S @ dout)


# ===== rules ========================================================================================================

def _kda_graph(head_dim_grows=True, memory=None, l2=True, erase=True, free_key_scale=False, decay=True,
               decay_fn="bounded_decay", decay_transforms=(), seq=Mono.of(seq=1)):
    g = Graph(seq=seq)
    d_in, d = g.dim("in"), g.dim("d", width=1)
    heads = g.dim("heads", **({} if head_dim_grows else {"width": 1}))
    dk, dv = (g.dim(name, **({"width": 1} if head_dim_grows else {})) for name in ("dk", "dv"))
    hv, out = g.dim("hv", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), d, "W_in"), "h")
    q, k = g.linear(h, (heads, dk), "W_q"), g.linear(h, (heads, dk), "W_k")
    if l2:
        q, k = (g.norm(t, f"{t.name}_l2", gain=False, over=(dk,), kind="l2") for t in (q, k))
    if free_key_scale:
        k = g.scale(k, None, name="k_scale")
    v = g.linear(h, (heads, dv), "W_v")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    if not decay:
        gate = None
    elif decay_fn is None:
        gate = g.input("decay", (heads, dk), encoding="dense")
    else:
        gate = g.act(g.linear(h, (heads, dk), "W_decay"), decay_fn, "decay")
        for transform in decay_transforms:
            if transform == "identity":
                gate = g.act(gate, "identity", "decay_identity")
            elif transform == "reshape":
                gate = g.reshape(gate, gate.dims, "decay_reshape")
            else:
                gate = g.act(gate, transform, f"decay_{transform}")
    o = g.delta_rule(q, k, v, gate, beta, "o", memory=memory, erase=erase)
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), out, "W_out"), CROSS_ENTROPY)
    return g


def test_read_scale_with_a_growing_head_dim():
    """L2-normalised q, k over dk: the read is a CLT sum at init, beta + q + k + v + dk/2 = -dk/2 (|q . k| ~ dk^-1/2),
    but changes by Theta(1) in training (aligned dq . k)."""
    d = derive_for(_kda_graph(), ADAM)
    assert d.issues == []
    assert d.forward["o"] == n(Fraction(-1, 2)) and d.delta["o"] == Mono()


@pytest.mark.parametrize("derived", [True, False])
@pytest.mark.parametrize("width", [1.0, 2.0])
def test_unit_scaling_leaves_the_gates_the_scan_reads_by_value_in_their_range(width, derived):
    """The unit gauge divides activations by their init RMS, but not the gates the scan's short memory reads by value
    (`Primitive.fact_producers`; an identity on the way, which has a unit constant, is followed): a unit decay would
    exceed 1 and its scan grow geometrically (K3's head norm read 1e24 to 1e34 at T = 64). Execution meets the ranges
    and the scan stays O(1) at three seeds, with or without the derivation (its assumptions resolved from the graph)."""
    from tensor_engine.parameterization import UnitInit
    graph = _kda_graph(head_dim_grows=False, decay_transforms=("identity",))
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM, UnitInit())
    base = {"in": 16, "d": 16, "heads": 2, "dk": 8, "dv": 8, "hv": 16, "out": 4}
    gates = {"beta", "decay", "decay_identity"}
    for seed in range(3):
        torch.manual_seed(seed)
        model = GraphModel(graph, d if derived else None, rules, Shape(base, {"width": width}, {}), unit=True,
                           seq_len=32).double()
        scaled = {op.output.name for op, _ in model.op_scale}
        assert not scaled & gates, scaled
        inputs = validate.draw_inputs(model, 4, 32)
        with torch.no_grad():
            _, record = model(None, record=True, inputs=inputs)
        assert float(record["decay_identity"][0].max()) <= 1 and float(record["beta"][0].max()) <= 1
        assert float(record["o"][0].pow(2).mean().sqrt()) < 10


def test_the_fact_producers_hold_the_path_of_a_unit_key_read_as_its_query():
    """Erasing, no write strength or decay, no short memory: the self-read issue still reads k's unit norm
    (claims.DELTA_RULE_SELF_READ) through an identity, which has a unit constant; the rule records that path, so unit
    scaling would leave it (`Primitive.fact_producers`; this graph's unit model is refused: q is k)."""
    g = Graph(seq=Mono())
    heads, dk, dv = g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_x"), "h")
    k = g.act(g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2"), "identity", "k_id")
    o = g.delta_rule(k, k, g.linear(h, (heads, dv), "W_v"), None, None, "o", erase=True)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    assert {p.output.name for p in of(o.producer).fact_producers(o.producer, d.assumptions)} == {"k", "k_id"}


def test_an_erasure_without_a_decay_records_its_unit_key_and_write_strength():
    """Erasing with no decay: the span's norm-1 transition rests on unit keys and beta in [0, 2] (`_erasure_contracts`),
    read though no decay certificate makes the memory short, so their paths are fact producers."""
    g = Graph(seq=Mono())
    heads, dk, dv = g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_x"), "h")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.act(g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2"), "identity", "k_id")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, beta, "o", erase=True)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    assert {p.output.name for p in of(o.producer).fact_producers(o.producer, d.assumptions)} == {"k", "k_id", "beta"}


def test_heads_scaling_gives_the_attention_projection_rules():
    """Head dim fixed, heads grow (Kimi K3): the read is O(1) and the projections are hidden matrices."""
    d = derive_for(_kda_graph(head_dim_grows=False), ADAM)
    r = parameterize(d, ADAM)
    assert d.issues == [] and d.forward["o"] == Mono()
    for name in ("W_q", "W_k", "W_v", "W_decay", "W_beta"):
        assert (r[name].init_std, r[name].lr) == (n("-1/2"), n(-1)), name


def test_memory_is_an_axis():
    """A memory growing with the sequence length (linear attention without decay): over keys and values of one input
    the read is a coherent sum over the memory at init (+ seq, claims.DELTA_RULE_SHARED_PROJECTION; of inputs of their
    own a CLT one, `test_growing_memory_read_lies_between_the_clt_and_aligned_readings`) as in training, which the
    engine compensates in the values. (A decay
    gate bounds the memory: declaring it growing with a gate present is inconsistent, and no derivation of that model
    conforms to measurement, with or without the desiderata; the measured models are `_sequence_checks`.)"""
    d = derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False, decay=False), ADAM)
    fixed = derive_for(_kda_graph(erase=False, decay=False, seq=Mono()), ADAM)      # a fixed sequence: fixed memory
    assert d.issues == []
    assert d.forward["o"] - d.forward["W_v"] == fixed.forward["o"] - fixed.forward["W_v"] + Mono.of(seq=1)
    assert d.params["W_v"].sigma.get("seq") == -1        # a 1/T on the values: softmax's normalisation, derived
    pure = derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False, decay=False), ADAM, Assumptions(desiderata=()))
    assert (pure.params["W_v"].sigma, pure.factors) == (d.params["W_v"].sigma, d.factors) and d.enforced == {}


def test_bounded_decay_gap_discharge_rejects_growing_memory():
    bad = derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False), ADAM)
    assert bad.issues == ["o: delta_rule declares growing memory seq next to a decay gate whose primitive rule "
                          f"establishes the float32 contraction gap {DECAY_FLOAT32_GAP:g}"]
    assert derive_for(_kda_graph(erase=False), ADAM).issues == []
    assert derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False, decay=False), ADAM).issues == []


@pytest.mark.parametrize("erase", [True, False])
def test_a_fixed_memory_next_to_an_uncertified_decay_is_reported(erase):
    """A raw sigmoid decay can approach 1: the fixed memory's Theta(1) horizon (`EFFECTIVE_MEMORY`) is not certified."""
    assert derive_for(_kda_graph(erase=erase, decay_fn="sigmoid"), ADAM).issues == [
        "o: delta_rule reads a fixed memory 1 next to a decay gate whose primitive rule establishes no contraction gap: "
        "the Theta(1) decay horizon (`EFFECTIVE_MEMORY`) is not certified"]
    assert derive_for(_kda_graph(erase=erase), ADAM).issues == []


def test_uncertified_decay_keeps_span_and_coherence_memory_distinct():
    """The executed scan can sum the full sequence even when its moment rule reads a fixed memory."""
    graph = Graph(seq=Mono.of(seq=1))
    dk = graph.dim("dk", base_size=1)
    q, k, v, decay = (graph.input(name, dk, encoding="dense") for name in ("q", "k", "v", "decay"))
    y = graph.delta_rule(q, k, v, decay, None, "scan", erase=False)
    op, prim = y.producer, of(y.producer)
    for length in (4, 8):
        values = torch.ones(1, length, 1)
        assert prim.run(op, [values] * 4, None, None)[0, -1, 0].item() == length
    span = next(f.length for f in prim.forward_sums(op) if f.what == "memory")
    assert span == graph.seq and prim.count_dims(op) == (Dim(SUMMED, span),)
    assert prim.coherence_count_dims(op) == (Dim(AVERAGED, ONE),)
    resolve_assumptions(graph, Assumptions(init_coherent=((y, (AVERAGED,)),)))
    with pytest.raises(DerivationError, match="name dims it does not sum or average over"):
        resolve_assumptions(graph, Assumptions(init_coherent=((y, (SUMMED,)),)))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("value", [-math.inf, -10_000.0, -20.0, -16.0, 0.0, math.inf])
def test_bounded_decay_gap_survives_the_delta_rule_float32_cast(dtype, value):
    preactivation = torch.full((1, 2, 1, 1), value, dtype=dtype)
    decay = bounded_decay(preactivation)
    x = torch.ones(preactivation.shape, dtype=torch.float32)
    output = delta_rule(x, x, x, decay, erase=False)
    cap = 1.0 - DECAY_FLOAT32_GAP
    assert torch.all(decay.float() <= cap)
    scan = torch.promote_types(dtype, torch.float32)        # the scan runs in at least float32, returns v's dtype
    assert output[0, 1, 0, 0] == (1.0 + decay.to(scan)[0, 1, 0, 0]).to(x.dtype)
    assert output[0, 1, 0, 0] <= 1.0 + cap


def test_bounded_decay_certificate_excludes_nan():
    decay = bounded_decay(torch.tensor(float("nan")))
    assert torch.isnan(decay)


@pytest.mark.parametrize("transforms", [(), ("identity",), ("reshape",), ("identity", "reshape")])
def test_certified_decay_gap_rejects_growing_memory(monkeypatch, transforms):
    base = ACTIVATIONS["bounded_decay"]
    contraction = Float32Contraction(0.5)
    register_activation(monkeypatch, "certified_decay", replace(
        base, torch=contraction.wrap(lambda x: torch.ones_like(x)), numpy=lambda x: 0.5 * base.numpy(x),
        derivative_at_zero=0.0), "bounded_decay")
    gate = ACTIVATIONS["certified_decay"].torch(torch.tensor([-100.0, 0.0, 100.0]))
    assert torch.all(gate <= 0.5)
    direct = derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False, decay_fn="certified_decay"), ADAM).issues
    wrapped = derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False, decay_fn="certified_decay",
                                  decay_transforms=transforms), ADAM).issues
    assert direct == wrapped == ["o: delta_rule declares growing memory seq next to a decay gate whose primitive rule "
                                 "establishes the float32 contraction gap 0.5"]


def test_contraction_certificate_is_enforced_and_only_value_preserving_ops_carry_it(monkeypatch):
    base = ACTIVATIONS["bounded_decay"]
    contraction = Float32Contraction(0.5)
    certified = replace(base, torch=contraction.wrap(lambda x: torch.ones_like(x)))
    register_activation(monkeypatch, "certified_decay", certified, "bounded_decay")
    assert torch.equal(certified.torch(torch.tensor([-1.0, 1.0])), torch.tensor([0.5, 0.5]))
    direct = derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False, decay_fn="certified_decay"), ADAM).issues
    assert direct == ["o: delta_rule declares growing memory seq next to a decay gate whose primitive rule "
                      "establishes the float32 contraction gap 0.5"]
    issues = derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False, decay_fn="certified_decay",
                                  decay_transforms=("sigmoid",)), ADAM).issues
    assert issues == ["o: delta_rule growing memory seq is unresolved: the decay gate's primitive rule does not "
                      "establish a contraction gap"]


def test_contraction_certificate_rejects_forged_and_replaced_metadata():
    base = ACTIVATIONS["bounded_decay"]

    def forged(x):
        return x

    forged.float32_contraction = Float32Contraction(0.5)
    with pytest.raises(TypeError, match="must be created by Float32Contraction.wrap"):
        replace(base, torch=forged)

    def injected_later(x):
        return x

    registered = replace(base, torch=injected_later)
    injected_later.float32_contraction = Float32Contraction(0.5)
    assert registered.float32_contraction is None

    certified = Float32Contraction(DECAY_FLOAT32_GAP).wrap(lambda x: torch.ones_like(x))
    with pytest.raises(AttributeError):
        certified.float32_contraction = Float32Contraction(0.5)
    assert certified.float32_contraction.gap == DECAY_FLOAT32_GAP
    assert certified(torch.tensor(1.0, dtype=torch.float64)).float() == 1.0 - DECAY_FLOAT32_GAP

    with pytest.raises(ValueError, match="too small to represent"):
        Float32Contraction(2.0 ** -100)

    class Evil(Float32Contraction):
        def cap(self, value):
            return value

    with pytest.raises(TypeError, match="cannot be subclassed"):
        Evil(0.5).wrap(lambda x: x)


def test_shipped_decay_cap_preserves_its_lower_bound():
    assert math.exp(DECAY_LOG_FLOOR) <= 1.0 - DECAY_FLOAT32_GAP
    values = bounded_decay(torch.tensor([-math.inf, math.inf], dtype=torch.float32))
    assert values[0] == 1.0 - DECAY_FLOAT32_GAP
    assert values[1] >= math.exp(DECAY_LOG_FLOOR)


def test_half_ulp_contraction_gap_survives_delta_rule_float32_cast():
    contraction = Float32Contraction(2.0 ** -25)
    decay = contraction.wrap(lambda x: torch.ones_like(x))(
        torch.ones((1, 2, 1, 1), dtype=torch.float64))
    x = torch.ones(decay.shape, dtype=torch.float32)
    output = delta_rule(x, x, x, decay, erase=False)
    assert decay.float()[0, 1, 0, 0] == torch.nextafter(torch.tensor(1.0), torch.tensor(0.0))
    assert output[0, 1, 0, 0] == 1.0 + decay.float()[0, 1, 0, 0]


def test_uncertified_sigmoid_decay_leaves_growing_memory_an_unresolved_assumption():
    d = derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False, decay_fn="sigmoid"), ADAM)
    assert d.issues == ["o: delta_rule growing memory seq is unresolved: the decay gate's primitive rule does not "
                        "establish a contraction gap"]
    assert torch.sigmoid(torch.tensor(20.0, dtype=torch.float32)) == 1.0


def test_decay_approaching_one_has_growing_effective_memory():
    """alpha_T = 1 - 1/T has no uniform contraction gap and retains a constant fraction of T writes."""
    d = derive_for(_kda_graph(memory=Mono.of(seq=1), erase=False, decay_fn=None), ADAM)
    assert d.issues == ["o: delta_rule growing memory seq is unresolved: the decay gate's primitive rule does not "
                        "establish a contraction gap"]
    assert not any("declares growing memory" in issue for issue in d.issues)

    totals = []
    for length in (16, 64):
        x = torch.ones(1, length, 1, 1)
        decay = torch.full_like(x, 1 - 1 / length)
        totals.append(delta_rule(x, x, x, decay, erase=False)[0, -1, 0, 0].item())
    assert totals[1] / totals[0] == pytest.approx(4, rel=0.06)


def test_erasure_requires_beta_k_squared_bounded():
    """Without the key's L2 norm the erasing delta rule needs beta ||k||^2 = O(1) (claims.DELTA_RULE_CONTRACTION): the
    engine shrinks the key projection to keys of entries dk^-1/2, and a free key multiplier is derived as dk^-1/2,
    the L2-normalisation scale; plain linear attention (no erasure) has no such requirement: its key takes the query's
    rule (their exchange split equally)."""
    r = parameterize(derive_for(_kda_graph(l2=False), ADAM), ADAM)
    assert r["W_k"].init_std == n(-1) and r["W_q"].init_std.get("width") > -1
    assert derive_for(_kda_graph(l2=False, free_key_scale=True), ADAM).factors["k_scale"] == n("-1/2")
    plain = parameterize(derive_for(_kda_graph(l2=False, erase=False), ADAM), ADAM)
    assert plain["W_k"].init_std == plain["W_q"].init_std


def test_only_an_erasing_delta_rule_states_path_noncancellation():
    name = "write/erasure path noncancellation"
    assert name in {s.name for s in derive_for(_kda_graph(erase=True), ADAM).stated}
    assert name not in {s.name for s in derive_for(_kda_graph(erase=False), ADAM).stated}


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_derivation_reports_the_stated_assumptions(gradient_scale):
    """The scan's gradient independence at both gradient scales: its backward sums are read as CLT sums at init and
    as aligned in training."""
    stated = {s.name for s in derive_for(_kda_graph(), ADAM, Assumptions(gradient_scale=gradient_scale)).stated}
    assert {"uncorrelated scores", "effective memory", "first-order change", "scan gradient independence"} <= stated


def test_builder_validates_dims():
    g = Graph()
    heads, dk, dv = g.dim("heads"), g.dim("dk"), g.dim("dv")
    q = g.input("q", (heads, dk))
    v = g.input("v", (heads, dv))
    with pytest.raises(ValueError):
        g.delta_rule(q, v, v, None, None, "bad_k")
    with pytest.raises(ValueError):
        g.delta_rule(q, q, v, g.input("a", (dv,)), None, "bad_decay")
    with pytest.raises(ValueError):
        g.delta_rule(q, q, v, None, g.input("b", (dk,)), "bad_beta")
    o = g.delta_rule(q, q, v, g.input("a2", (heads,)), None, "ok")
    assert o.dims == (heads, dv) and o.producer.attrs["slots"] == ("q", "k", "v", "decay")


def _bare_scan(seq: Mono, key: Mono, erase: bool = True, decay: bool = False, memory: Mono | None = None):
    g = Graph(seq=seq)
    heads, dk, dv = g.dim("heads"), g.dim("dk", **dict(key.powers)), g.dim("dv")
    q, v = g.input("q", (heads, dk), encoding="dense"), g.input("v", (heads, dv), encoding="dense")
    gate = g.input("decay", (heads,), encoding="dense") if decay else None
    return g.delta_rule(q, q, v, gate, None, "o", memory=memory, erase=erase)


@pytest.mark.parametrize("seq, key", [(n(1), n(1)), (n(2), n(1)), (n(Fraction(1, 2)), n(1)), (Mono.of(seq=1), n(1))],
                         ids=["seq=dk", "seq=dk^2", "seq=dk^1/2", "apart"])
def test_an_erasing_scan_with_a_growing_memory_is_refused(seq, key):
    """Its change rules fail conformance there (`UNVALIDATED_ERASING_MEMORY`, `test_a_growing_memory_along_width`):
    the derived memory min(seq, dk) (an envelope when they grow apart) and any growing one declared next to a decay are
    refused; a fixed sequence or key dim, a decay's fixed default, or no erasure keeps it built."""
    memory = effective_memory(seq, key, False, True)
    assert not memory.le(ONE)
    for decay, declared in ((False, None), (False, memory), (True, seq)):
        with pytest.raises(DerivationError, match="change rules fail conformance at a growing memory"):
            _bare_scan(seq, key, decay=decay, memory=declared)
    assert _bare_scan(seq, Mono()).producer.attrs["memory"] == ONE
    assert _bare_scan(Mono(), key).producer.attrs["memory"] == ONE
    assert _bare_scan(seq, key, decay=True).producer.attrs["memory"] == ONE
    assert _bare_scan(seq, key, erase=False).producer.attrs["memory"] == seq


def test_a_declared_envelope_memory_is_refused():
    seq, key = Mono.of(seq=1), n(1)
    with pytest.raises(DerivationError, match="an envelope.* one monomial memory"):
        _bare_scan(seq, key, erase=False, decay=True, memory=mono_min([seq, key]))


@pytest.mark.parametrize("seq, key, erase", [(n(2), n(1), False), (Mono.of(seq=1), Mono(), True)])
def test_without_a_decay_only_the_derived_memory_may_be_declared(seq, key, erase):
    """No decay: the memory is structural (the sequence, capped by the erasure horizon dk), so a declaration must be
    the derived memory; next to a decay one may be declared (the decay -> 1 regime, `DeltaRule.issues`), a growing one
    only without erasure."""
    derived = _bare_scan(seq, key, erase=erase).producer.attrs["memory"]
    assert derived == effective_memory(seq, key, False, erase)
    assert _bare_scan(seq, key, erase=erase, memory=derived).producer.attrs["memory"] == derived
    for other in {Mono(), key, seq} - {derived}:
        with pytest.raises(ValueError, match="memory is structural"):
            _bare_scan(seq, key, erase=erase, memory=other)
        if not erase or other.le(ONE):      # an erasing scan's growing memory is refused (the test above)
            assert _bare_scan(seq, key, erase=erase, decay=True, memory=other).producer.attrs["memory"] == other


def test_a_declared_memory_above_the_sequence_is_refused():
    with pytest.raises(ValueError, match="exceeds the sequence"):
        _bare_scan(Mono.of(seq=1), Mono(), erase=False, decay=True, memory=Mono.of(width=1))
    assert _bare_scan(Mono.of(seq=1), Mono(), erase=False, decay=True, memory=Mono.of(seq=1)).producer.attrs[
        "memory"] == Mono.of(seq=1)


# ===== conformance beyond the primitive's own case ==================================================================

# Finite-size allowance (`validate.off`): d 64-1024 with heads 4-64 at a fixed head dim, the scan's subleading terms
HEADS_SIZES = 0.2
HEADS_SEEDS = 10    # seeds giving every check k se within the allowance (`validate.off`'s power rule)


HEADS_KWARGS = dict(ratios=(1, 4, 16), base={"in": 16, "d": 64, "heads": 4, "dk": 16, "dv": 16, "hv": 64, "out": 16},
                    batch=1, seq=16, seeds=HEADS_SEEDS, gradient_scale="init")


@pytest.mark.parametrize("opt", [ADAM, MUON], ids=lambda o: o.name)
def test_heads_regime_conforms(opt):
    """Kimi K3's regime (heads grow with width, head dim fixed): every forward / gradient / parameter-gradient /
    per-step-change slope within the allowance of the engine; under Muon a fan-out of 4 meets the first step's 16 rows
    inside the ratios (the first step's rank crossover, `validate.first_step_crossings`), which leaves that class's
    displacement and own change undetermined."""
    checks = conformance(_kda_graph(head_dim_grows=False), opt, "width", **HEADS_KWARGS)
    assert measured(checks) == expected_quantities(_kda_graph(head_dim_grows=False), first_step=True)
    graph = validate.at_measurement(_kda_graph(head_dim_grows=False), HEADS_KWARGS["base"], {},
                                    batch=HEADS_KWARGS["batch"], seq=HEADS_KWARGS["seq"])
    d = derive_for(graph, opt, init_independent_of=("depth",))
    crossed = first_step_crossed(d, opt, "width", HEADS_KWARGS["ratios"])
    assert bool(crossed) is (opt is MUON)
    assert {(c.quantity, c.name) for c in checks if c.undetermined is not None} == crossed
    assert all("rank reading" in c.undetermined for c in checks if c.undetermined is not None)
    assert all("its first step's crossover: " in c.undetermined for c in checks
               if c.quantity == "update" and c.undetermined is not None)
    assert off([c for c in checks if c.undetermined is None], HEADS_SIZES) == []


def test_the_heads_gate_fires_on_a_mutated_init():
    """The value projection's init raised by n^1/2: its forward scale leaves the engine's exponent."""
    def edit(rules):
        rules["W_v"] = replace(rules["W_v"], init_std=rules["W_v"].init_std + Mono.of(width=Fraction(1, 2)))
        return rules

    checks = conformance(_kda_graph(head_dim_grows=False), ADAM, "width", **HEADS_KWARGS, edit_rules=edit)
    assert any(f.startswith(f"forward {'W_v':16s} ") for f in fired(checks, HEADS_SIZES))


SEQUENCE_KWARGS = dict(ratios=(1, 4, 16), base={"in": 16, "d": 32, "heads": 2, "dk": 16, "dv": 16, "hv": 32, "out": 16},
                       batch=1, seq=8, seeds=3, positions=Mono.of(seq=1), gradient_scale="init")


def _sequence_graph(memory, erase, decay=True, own_inputs=False, seq=Mono.of(seq=1), width=False):
    """``own_inputs``: the values and gates read inputs of their own, not the scores' (a growing memory of maps of one
    fixed-size input is read coherent: `test_a_growing_memory_over_maps_of_the_scores_input_is_coherent`). ``width``:
    d and the head dims grow with width. An erasing scan's growing memory, which the builder refuses, is built past the
    refusal (`Graph._op` at its derived memory), to measure what the refusal rests on."""
    g = Graph(seq=seq)
    grows = {"width": 1} if width else {}
    d_in, d, heads, dk, dv, hv, out = (g.dim(s, **(grows if s in ("d", "dk", "dv", "hv") else {}))
                                       for s in ("in", "d", "heads", "dk", "dv", "hv", "out"))

    def normed(name):
        return g.norm(g.linear(g.input(name, d_in, encoding="dense"), d, f"W_{name}"), f"h_{name}")
    h = normed("x")
    own = normed if own_inputs else lambda name: h
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{c}"), c, gain=False, over=(dk,), kind="l2") for c in "qk")
    v = g.linear(own("x_v"), (heads, dv), "W_v")
    beta = g.act(g.linear(own("x_beta"), (heads,), "W_beta"), "sigmoid", "beta")
    a = g.act(g.linear(own("x_decay"), (heads, dk), "W_decay"), "bounded_decay", "decay") if decay else None
    derived = effective_memory(seq, dk.size, decay, erase)
    if erase and memory is None and not derived.le(ONE):     # mirrors the builder's attrs (memory, erase, slots)
        o = g._op(DeltaRule.kind, (q, k, v, beta), v.dims, "o", memory=derived, erase=True,
                  slots=("q", "k", "v", "beta"))
    else:
        o = g.delta_rule(q, k, v, a, beta, "o", memory=memory, erase=erase)
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), out, "W_out"), CROSS_ENTROPY)
    return g


# Finite-size allowances (`validate.off`) along the sequence length (T = 8..128, 4..256 for the coherent memory): the
# scan's subleading terms; the inconsistent declaration's is the gap its failing entries must exceed. And the seeds
# giving every check k se within them (`validate.off`'s power rule).
SEQUENCE_SIZES, INCONSISTENT_SIZES = 0.15, 0.25
SEQUENCE_SEEDS, INCONSISTENT_SEEDS = 30, 24
# the largest miss the inconsistent declaration must show beyond: master's band, measured, not derived (the derived
# misses, the read's and W_out's gradient's, are gated below)
INCONSISTENT_MISS = 0.8


def _sequence_checks(memory, erase, decay=True, own_inputs=False):
    g = _sequence_graph(memory, erase, decay, own_inputs)
    checks = conformance(g, ADAM, "seq", **{**SEQUENCE_KWARGS, "seeds": SEQUENCE_SEEDS})
    assert measured(checks) == expected_quantities(g)
    return {(c.quantity, c.name): c for c in checks}


# The parameter gradients' mean over the T uses of init gradients that are incoherent across positions (gradient scale
# init) is one use's / sqrt(T); the engine's exponent is the aligned reading, one use's (`rules.param_activation`).
USE_MEAN = ("the mean over the T uses of a parameter's incoherent init gradients is one use's / sqrt(T), below the "
            "engine's one-use exponent (`rules.param_activation`)")
USE_MEAN_OFFSET = listed("recurrence use mean offset")["param"]      # the 1 / sqrt(T) (tests/known_misses.py)


def test_fixed_memory_is_length_independent():
    """A bounded decay (Kimi K3) keeps the memory fixed: forward scales and gradients do not depend on the sequence
    length, and the parameter gradients are the use mean's (`USE_MEAN`), gated two-sided around engine - 1/2."""
    checks = [c for key, c in _sequence_checks(None, True).items() if key[0] in ("forward", "grad", "param")]
    deviations = [Deviation("param", c.name, UPPER, USE_MEAN, offset=USE_MEAN_OFFSET)
                  for c in checks if c.quantity == "param"]
    failing = fired(checks, SEQUENCE_SIZES)
    assert {f.split()[1] for f in failing} == {d.name for d in deviations}
    assert all(f.startswith("param") for f in failing)
    gated = expect(checks, deviations, "seq")
    assert off(gated, SEQUENCE_SIZES) == [] and stale([gated], deviations, SEQUENCE_SIZES) == []


def test_a_growing_memory_with_a_decay_gate_is_inconsistent_and_no_derivation_conforms():
    """The inconsistent model of this family: a memory declared growing with the sequence length (`memory=seq`) next to
    a decay gate, which keeps it bounded. The values pay another 1/seq (W_v sigma seq^-2) and the gate learns: the
    desiderata's point. W_v at its own maximum (seq^-1, as maximised first) leaves the gate W_decay seq^-1, lazy and
    read degenerate by its act, which non-laziness and nondegeneracy each exclude. Without them only the read-count
    tie-break (the gate's act reads W_decay against O(1), nothing reads W_v so) picks the point: a stated selection.
    Measured along the sequence length, the derivation does not conform: the gate keeps the memory bounded, so the read
    misses by the declared memory's growth, as does what reads it and every gradient upstream of it (exactly those
    gradients fail). The models to measure are the consistent ones above (`_sequence_checks`)."""
    # own inputs: values and gates of the scores' input meet them at each position, a coherent read pinned below
    graph = _sequence_graph(Mono.of(seq=1), False, own_inputs=True)
    pure = derive_for(graph, ADAM, Assumptions(desiderata=()))
    default = derive_for(graph, ADAM)
    assert pure.params == default.params and default.params["W_v"].sigma.get("seq") == -2 and not default.lazy()
    assert [s for s in pure.stated if s.name == ORDER_SELECTION and "W_v" in s.statement.split(":")[0]]
    for desideratum in ("non_lazy", "nondegenerate"):
        alone = derive_for(graph, ADAM, Assumptions(desiderata=(desideratum,)))
        assert alone.params == default.params and not any(s.name == ORDER_SELECTION for s in alone.stated)
    first = derive_for(graph, ADAM, Assumptions(desiderata=()), init={"W_v": Mono.of(seq=-1)})
    assert set(first.lazy()) == {"decay"} and first.params["W_decay"].sigma.get("seq") == -1
    assert any(issue.startswith("degenerate: act decay reads its input W_decay") for issue in first.issues)
    checks = conformance(graph, ADAM, "seq", **{**SEQUENCE_KWARGS, "seeds": INCONSISTENT_SEEDS})
    by = {(c.quantity, c.name): c for c in checks}
    failing = {(c.quantity, c.name) for c in checks if c.failure(INCONSISTENT_SIZES, ERROR_RATE / len(checks))}
    # the read does not grow by the declared memory's factor (the engine's o over its values): the read and what reads
    # it miss by exactly that, and every gradient the read carries back
    read = by["forward", "o"].engine - by["forward", "W_v"].engine
    assert read > 0
    upstream, downstream = _around(graph, "o")
    assert off([replace(by["forward", name], engine=by["forward", name].engine - read) for name in downstream],
               INCONSISTENT_SIZES) == []
    assert {("forward", name) for name in downstream} <= failing
    assert {key for key in failing if key[0] == "grad"} == {("grad", t) for t in upstream if ("grad", t) in by}
    # the readout's gradient reads the read's forward and is the use mean over T (`USE_MEAN_OFFSET`): both misses
    out = by["param", "W_out"]
    assert off([replace(out, engine=out.engine - read + USE_MEAN_OFFSET)], INCONSISTENT_SIZES) == []
    assert fired(checks, INCONSISTENT_MISS)       # and some check misses by more than INCONSISTENT_MISS


def _around(graph, name):
    """The tensors upstream of ``name`` (its inputs, transitively) and downstream of it (itself included)."""
    upstream, todo = set(), [graph.tensors[name]]
    while todo:
        producer = todo.pop().producer
        for t in producer.inputs if producer is not None else ():
            if t.name not in upstream:
                upstream.add(t.name)
                todo.append(t)
    downstream = {name}
    for op in graph.ops:
        if any(t.name in downstream for t in op.inputs):
            downstream.add(op.output.name)
    return upstream, downstream


# Along width with the sequence tied to it (T = 16 x ratio^e): the values and gates of inputs of their own and an input
# dim above every T run, so the scores and values meet at init only as the CLT reading has them (over one 16-feature
# input their coherent part, ~ T / in of the read's mean square, mixes in)
WIDTH_MEMORY_KWARGS = dict(ratios=(1, 4, 16), seq=16, batch=1, gradient_scale="init",
                           base={"in": 256, "d": 64, "heads": 2, "dk": 16, "dv": 16, "hv": 32, "out": 16})
WIDTH_MEMORY_SEEDS = powered_seeds(9)       # the power rule needs 9 (W_x_decay's gradient)
WIDTH_MEMORY_CASES = {"fixed": (False, True), "plain": (False, False), "erasing": (True, False)}     # (erase, decay)
TIED_SEQUENCE_CHANGES = ("changes along a sequence tied to width (open finding): with the memory fixed by a decay, one "
                         "step's changes fall below the engine's (by ~0.4 at seq ~ n); neither the CLT reading of the "
                         "changes nor the graph's positions removes it")
# the control's misses, tripwires (`Deviation.cap`), not derived: change -> cap, "*" every other change
# (tests/known_misses.py)
TIED_SEQUENCE_CAPS = listed("recurrence tied sequence caps")


def _width_memory(seq, erase, decay):
    """The graph, its checks along width, the derivation they compare with and its CLT reading of the changes (the
    shipped scales, `Assumptions.activation_alignment` independent)."""
    graph = _sequence_graph(None, erase, decay, own_inputs=True, seq=seq, width=True)
    d = derive_for(graph, ADAM)
    checks = conformance(graph, ADAM, "width", positions=seq, seeds=WIDTH_MEMORY_SEEDS, derivation=d,
                         **WIDTH_MEMORY_KWARGS)
    assert measured(checks) == expected_quantities(graph)
    clt = evaluate_resolved(graph, d.scales, replace(d.assumptions, activation_alignment=Coherence.INDEPENDENT),
                            d.evaluated_factors)
    return graph, {(c.quantity, c.name): c for c in checks}, d, clt


def _differential(a: Check, b: Check, against: str, engine: float, bound: Bound | None = None) -> Check:
    """a's slope less b's (``against``'s) against ``engine``; their seeds are drawn apart, so the standard errors add
    in quadrature."""
    return Check(a.quantity, f"{a.name} - {against}", engine, a.measured - b.measured, math.hypot(a.se, b.se),
                 min(a.seeds, b.seeds), bound=bound)


def _width_exponent(m) -> float:
    return engine_slope(m, "width", WIDTH_MEMORY_KWARGS["ratios"])


def _upstream_changes(scan, control) -> list[Check]:
    """The scan's changes upstream of its read over the control's, against the engine's difference."""
    (graph, checks, _, _), (_, base, _, _) = scan, control
    upstream, _ = _around(graph, "o")
    return [_differential(checks[key], base[key], "fixed", checks[key].engine - base[key].engine)
            for key in checks if key[0] == "delta" and key[1] in upstream and key in base]


def _read_changes(scan, control) -> list[Check]:
    """The read's change and what reads it over the control's, between the CLT scan over the aligned control (a lower
    bound: coherence only adds) and the aligned scan over the CLT control (an upper bound: the triangle inequality)."""
    (graph, checks, d, clt), (_, base, base_d, base_clt) = scan, control
    _, downstream = _around(graph, "o")
    found = []
    for name in sorted(downstream):
        a, b = checks["delta", name], base["delta", name]
        low = _width_exponent(clt.delta[name]) - _width_exponent(base_d.delta[name])
        high = _width_exponent(d.delta[name]) - _width_exponent(base_clt.delta[name])
        found += [_differential(a, b, "fixed", low, Bound(LOWER, "the CLT reading; coherence only adds")),
                  _differential(a, b, "fixed", high, Bound(UPPER, "the aligned reading (triangle inequality)"))]
    return found


def _tied_capped(checks: dict) -> tuple[dict, list[Deviation]]:
    """The fixed control's checks and its changes' caps (`TIED_SEQUENCE_CAPS`). A change the derivation marks an upper
    bound is read two-sided for its cap (`expect` refuses a deviation on a derived bound's side), so the cap stays a
    lower tripwire there; its closed side drops the bound's raising lift, so that reading is no looser."""
    checks = {key: replace(c, bound=None) if key[0] == "delta" and c.bound is not None and c.bound.side == UPPER else c
              for key, c in checks.items()}
    return checks, [Deviation("delta", key[1], UPPER, TIED_SEQUENCE_CHANGES,
                              cap=TIED_SEQUENCE_CAPS.get(key[1], TIED_SEQUENCE_CAPS["*"]))
                    for key in checks if key[0] == "delta"]


def test_a_tied_sequence_cap_trips_on_an_upper_bounded_change():
    """An upper-bounded change of the control a little more than its cap below the engine: its derived bound alone
    lets it pass, its cap fires."""
    cap = TIED_SEQUENCE_CAPS["*"]
    change = Check("delta", "beta", 0.0, -cap - 2 * SMALL_SIZES, 0.01, WIDTH_MEMORY_SEEDS,
                   bound=Bound(UPPER, "a derived upper bound"))
    assert off([change], SMALL_SIZES) == []
    checks, changes = _tied_capped({("delta", "beta"): change})
    capped = expect(list(checks.values()), changes, "width")
    assert fired(capped, SMALL_SIZES) == [str(*capped)]


def test_a_growing_memory_along_width():
    """A memory growing with a sequence tied to width (seq ~ n, n^1/2), no decay, against a decay-gated control (memory
    fixed). All three conform in the forward and gradients (parameter gradients, and the damped statistics eps is sized
    on: `USE_MEAN`); the control's changes miss (`TIED_SEQUENCE_CHANGES`, capped). The scans' changes are gated over
    the control's (the miss taken common and additive): the plain sum conforms; the erasing scan's value change and its
    read change at seq ~ n fall below, what `UNVALIDATED_ERASING_MEMORY` refuses."""
    seen, runs = [], []
    for seq in (n(1), n(Fraction(1, 2))):
        cases = {name: _width_memory(seq, *flags) for name, flags in WIDTH_MEMORY_CASES.items()}
        use_mean = USE_MEAN_OFFSET * float(seq.get("width"))      # the 1 / sqrt(T), T ~ seq
        gated = []
        for name, (_, checks, d, _) in cases.items():
            deviations = [Deviation("param", key[1], UPPER, USE_MEAN, offset=use_mean)
                          for key in checks if key[0] == "param"]
            # eps is sized on that gradient: its damped quantity, of gradient degree p, is off by p times as much
            deviations += [Deviation("damped", key[1], UPPER, USE_MEAN, offset=use_mean * ADAM.noise_powers(
                d.params[key[1]].param, d.params[key[1]].geometry)[1]) for key in checks if key[0] == "damped"]
            checks, changes = _tied_capped(checks) if name == "fixed" else (checks, [])
            gated += expect([c for key, c in checks.items() if key[0] != "delta" or changes], deviations + changes,
                            "width")
            # seen at seq ~ n; at seq ~ n^1/2 the use mean's -1/4 is the allowance itself, so it cannot be seen there
            seen += (deviations if seq == n(1) else []) + changes
        gated += _upstream_changes(cases["plain"], cases["fixed"]) + _read_changes(cases["plain"], cases["fixed"])
        assert off(gated, SMALL_SIZES) == []
        runs.append(gated)
        upstream = _upstream_changes(cases["erasing"], cases["fixed"])
        failing = fired(upstream, SMALL_SIZES)
        assert all(c.measured < c.engine for c in upstream if str(c) in failing)
        assert str(next(c for c in upstream if c.name == "W_v - fixed")) in failing
        if seq == n(1):
            read = _read_changes(cases["erasing"], cases["fixed"])
            low = next(c for c in read if c.name == "o - fixed" and c.bound.side == LOWER)
            assert str(low) in fired(read, SMALL_SIZES)
    assert stale(runs, list(dict.fromkeys(seen)), SMALL_SIZES) == []


# Finite-size allowance (`validate.off`) on the memory read's slope over the values' (T = 8..128), as the bounds below
MEMORY_SIZES = 0.1


def _memory_read_checks(graph):
    """The read's slope along T over the values' (forward o over W_v, per seed) against the engine's under its default
    CLT reading (a lower bound: coherence only adds) and under the aligned one (`Assumptions.init_coherent`'s averaged
    count, an upper bound: the triangle inequality)."""
    kwargs = {k: v for k, v in SEQUENCE_KWARGS.items() if k not in ("ratios", "base", "gradient_scale", "seeds")}
    ratios = SEQUENCE_KWARGS["ratios"]
    d, _, data, executed = measure(graph, ADAM, "seq", ratios, SEQUENCE_KWARGS["base"], {}, seeds=SEQUENCE_SEEDS,
                                   **kwargs)
    varying = bool({("forward", "o"), ("forward", "W_v")} & executed.varying)
    derived = {t.name: (t, dims) for t, dims in resolve_assumptions(graph, Assumptions()).init_coherent}
    t, dims = derived.get("o", (graph.tensors["o"], ()))
    derived["o"] = (t, dims + (AVERAGED,))
    aligned = derive_for(graph, ADAM, Assumptions(init_coherent=tuple(derived.values())))
    read = [[o / v for o, v in zip(data[r][("forward", "o")], data[r][("forward", "W_v")])] for r in ratios]

    def engine(derivation):
        slope = lambda name: engine_slope(derivation.forward[name], "seq", ratios)  # noqa: E731
        return slope("o") - slope("W_v")

    return [slope_check("memory", "CLT reading", engine(d), ratios, read, varying=varying,
                        bound=Bound(LOWER, "the CLT part of the read; coherence only adds")),
            slope_check("memory", "aligned reading", engine(aligned), ratios, read, varying=varying,
                        bound=Bound(UPPER, "the aligned sum bounds the read (triangle inequality)"))]


def test_growing_memory_read_lies_between_the_clt_and_aligned_readings():
    """Linear attention without decay (memory = T), values and gates of their own inputs: at init the read's measured
    exponent along T lies between the engine's CLT and aligned readings (1/2 and 1; ~0.47 measured), within the
    finite-size allowance. (Of the scores' input: coherent, `test_a_growing_memory_over_maps_of_the_scores_input_is_
    coherent`.)"""
    # own inputs: values and gates of the scores' input meet them at each position, a coherent read pinned below
    checks = _memory_read_checks(_sequence_graph(Mono.of(seq=1), False, decay=False, own_inputs=True))
    assert [c.engine for c in checks] == [pytest.approx(0.5), pytest.approx(1)]
    assert off(checks, MEMORY_SIZES) == []


def test_the_memory_read_gate_fires_on_a_read_that_does_not_grow():
    """A decay gate bounds the memory: the read no longer grows with T, below the CLT reading."""
    checks = _memory_read_checks(_sequence_graph(Mono.of(seq=1), False, decay=True, own_inputs=True))
    assert any(f.startswith("memory  CLT reading") for f in fired(checks, MEMORY_SIZES))


@pytest.mark.parametrize("decay", [True, False])
def test_a_growing_memory_over_maps_of_the_scores_input_is_coherent(decay):
    """Values and gates of the fixed-size input the scores read meet them at each position (E[(q . k_s) v_s] does not
    vanish with T): the read over the declared growing memory is read as a coherent sum (claims.DELTA_RULE_READOUT_MOMENT
    (1): T, not the CLT T^1/2). With a decay gate the effective memory is O(1) and the reading is only an upper bound
    (the declaration is inconsistent; this test checks the record and the derived assumption, not the executed read,
    which `test_a_growing_memory_with_a_decay_gate_is_inconsistent_and_no_derivation_conforms` measures)."""
    from tensor_engine.provenance import correlated_operands
    graph = _sequence_graph(Mono.of(seq=1), False, decay)
    assert str(correlated_operands(graph)[0][0]).startswith(
        "o: delta_rule reads q and W_v as independent at init, but both read 'W_x', 'x' at the same coordinates, "
        "averaged over a count growing along seq: read as a coherent (LLN) sum")
    assert coherent_average_names(derive_for(graph, ADAM).assumptions) == ("o",)


def _scan_gradient_ratios(signs, T=16, d=32):
    """|mean-loss gradient| / |one position's gradient| of each of the delta rule's q, k, v maps on inputs x_t = eps_t x
    (``signs`` repeated over T positions), float64: sum_t eps_t t / (T * 6) = 0 for (+,-,-,+), (T + 1) / 12 for all +."""
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(d, generator=generator, dtype=torch.float64)
    x = x / x.norm() * math.sqrt(d)
    weights = [torch.randn(d, d, generator=generator, dtype=torch.float64) / math.sqrt(d) for _ in range(3)]
    xs = torch.tensor(signs * (T // 4), dtype=torch.float64)[:, None] * x
    w = [m.clone().requires_grad_() for m in weights]
    q, k, v = ((xs @ m.T)[None] for m in w)
    out = delta_rule(q, k, v, None, None, erase=False)[0, :, 0]
    mean = torch.autograd.grad(out.mean(), w, retain_graph=True)
    one = torch.autograd.grad(out[5], w)
    # first-order float64 rounding: each gradient entry over the scan (T), the contraction (d), back again and the mean
    # (T), each norm over d^2 squares, on terms summing to 17/12 of one use's
    allowance = 17 / 12 * (2 * (2 * (T + d) + T) + d * d) * 2.0 ** -53
    return [float(a.norm() / b.norm()) for a, b in zip(mean, one)], allowance


def _executed_uses(graph, seq):
    """Each trained parameter's executed uses per example at base sequence length ``seq``: the entries its first input
    holds per feature slot when `GraphModel` runs the measured graph (batch 1)."""
    from tensor_engine import validate
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    base = SEQUENCE_KWARGS["base"]
    measured = validate.at_measurement(graph, base, {}, batch=1, seq=seq)
    d = derive_for(measured, ADAM)
    shape = Shape(base, AxisRatios({}), {})
    model = GraphModel(measured, d, parameterize(d, ADAM), shape)
    inputs = validate._inputs(measured, shape, 1, seq)
    _, recorded = model(None, record=True, inputs=inputs)
    uses = {}
    for op in measured.ops:
        if op.param is not None and op.param.trainable:
            x = op.inputs[0]
            (value,) = recorded[x.name] if x.name in recorded else (inputs[x.name],)
            uses[op.param.name] = value.numel() // math.prod(dim.base_size for dim in x.dims)
    return uses


def test_a_scan_over_growing_positions_states_use_sum_noncancellation_under_every_optimizer():
    """A step's gradient sums a parameter's uses over the positions (`rules.param_activation` reads one use's coherent
    part: the premise `USE_SUM_NONCANCELLATION`). Every optimizer's derivation of a scan over growing positions states
    it on each trained parameter (all used per position). Fixed recorded uses omit it; the downstream scan read, whose
    layout is unrecorded, keeps it even at fixed seq. Where the inputs keep the mean's coherent part, the executed
    mean is the derived fraction of one use's."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    ratios, allowance = _scan_gradient_ratios((1, 1, 1, 1))
    assert all(abs(ratio - 17 / 12) <= allowance for ratio in ratios), (ratios, allowance)
    for seq in (ONE, Mono.of(seq=1)):
        graph = _sequence_graph(seq, False, decay=False, seq=seq)
        small = _executed_uses(graph, 8)
        large = _executed_uses(graph, 16) if seq != ONE else small
        grows = {name for name in small if large[name] > small[name]}
        unrecorded = {op.param.name for op in graph.ops if op.param is not None and op.param.trainable
                      and any(layout_of(t) is None for t in (*op.inputs, op.output))}
        for optimizer in (SGD, ADAM, MUON):
            derivation = derive_for(graph, optimizer)
            carriers = {name for name, stated in derivation.param_stated.items() if USE_SUM_NONCANCELLATION in stated}
            assert grows <= carriers      # never an under-statement
            assert carriers - grows <= unrecorded    # an over-statement only where a position count is unrecorded
        assert grows or seq == ONE        # the executed oracle fires where positions grow


def test_a_sign_cancelling_law_keeps_the_scan_mean_at_a_fixed_fraction_of_one_use():
    ratios, allowance = _scan_gradient_ratios((1, -1, -1, 1))
    missed = [ratio for ratio in ratios if not abs(ratio - 17 / 12) <= allowance]
    if "cancelling scan" in listed("recurrence use-sum counterexamples"):
        expected_miss(missed, "cancelling scan (tests/known_misses.py)")
    assert not missed, (ratios, allowance)


@pytest.mark.parametrize("T", (16, 64, 256))
def test_use_sum_noncancellation_needs_the_mean_not_a_nonzero_sum(T):
    """The sum of the uses' gradients never cancels here, yet the mean (`rules.param_activation`) does not keep a fixed
    fraction of one use's: the premise is on the mean's coherent part."""
    x = torch.zeros(8, dtype=torch.float64)
    x[0] = 1
    xs = torch.tensor([1] * (T // 2 + 1) + [-1] * (T // 2 - 1), dtype=torch.float64)[:, None] * x
    w = torch.randn(8, dtype=torch.float64, requires_grad=True)
    y = xs @ w
    one = torch.autograd.grad(y[0], w, retain_graph=True)[0].norm().item()
    mean = torch.autograd.grad(y.mean(), w)[0].norm().item()
    missed = [] if mean >= one / 4 else [(T, mean, one)]
    if T in listed("recurrence use-sum counterexamples"):
        expected_miss(missed, f"T={T} (tests/known_misses.py)")
    assert not missed, (T, mean, one)


def test_independent_trained_maps_of_zero_gram_inputs_read_coherently():
    """`UNCORRELATED_SCORES` reads a trained memory as aligned (`TRAINED_MEMORY`): inputs the rows of a Hadamard matrix
    have zero normalised off-diagonal Gram, yet independent trained query, key and value maps each selecting the first
    coordinate (always 1) give constant q, k, v, and the non-erasing non-decaying scan reads o_t = t, the coherent
    bound."""
    from scipy.linalg import hadamard
    from tensor_engine.primitives.delta_rule import UNCORRELATED_SCORES
    assert "Once trained they are read aligned" in UNCORRELATED_SCORES.statement
    n = 32
    x = torch.tensor(hadamard(n), dtype=torch.float64)
    assert torch.equal(x @ x.T / n, torch.eye(n, dtype=torch.float64))
    assert torch.equal(x[:, 0], torch.ones(n, dtype=torch.float64))
    maps = [torch.zeros(4, n, dtype=torch.float64) for _ in range(3)]   # three separate maps, each reading x[0]
    for m in maps:
        m[0, 0] = 1
    q, k, v = ((x @ m.T)[None] for m in maps)
    expected = torch.zeros(n, 4, dtype=torch.float64)
    expected[:, 0] = torch.arange(1, n + 1)
    assert torch.equal(delta_rule(q, k, v, None, None, erase=False)[0], expected)


def _use_graph(dims, lead=None, seq=Mono.of(seq=1)):
    """A graph input of ``dims`` (name, growth) with position entries ``lead`` (a function of the graph; None: the
    default layout)."""
    g = Graph(seq=seq)
    x = g.input("x", tuple(g.dim(name, **grows) for name, grows in dims), encoding="dense")
    if lead is not None:
        x.layout = ("batch", *lead(g), *x.dims)
    return g, x


def _use_mlp(g, x, over=None):
    g.loss(g.linear(g.act(g.linear(x, g.dim("h"), "W_in", over=over), "relu", "a"), g.dim("out"), "W_out"),
           CROSS_ENTROPY)
    return g


def _use_channels(grows, length):
    g, x = _use_graph((("c", grows),))
    x.layout = ("batch", *x.dims, length(g))
    return _use_mlp(g, x)


def _use_heads(grows):
    g, x = _use_graph((("heads", grows), ("d", {})), seq=ONE)
    return _use_mlp(g, x, over=x.dims[-1:])


def _use_pool():
    g, x = _use_graph((("d", {"width": 1}),))
    h = g.linear(x, x.dims, "W_in")
    blocked = g.pool(h, g.linear(h, h.dims, "W_logits", zero_init=True), g.dim("block", seq=Fraction(1, 2)), "blocked")
    g.loss(g.linear(blocked, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _use_pairs(keys):
    g, x = _use_graph((("heads", {}), ("d", {"width": 1})), seq=ONE)
    d = x.dims[-1]
    q, k = (g.linear(x, d, f"W_{c}", over=(d,)) for c in "qk")
    scores = g.bias(g.contract(q, k, d, "scores", keys=keys, queries=ONE), "b")
    g.loss(g.act(scores, "gelu", "a"))   # b alone is a shift over keys, which the cross-entropy ignores
    return g


def _use_declared():
    g, x = _use_graph((("d", {"width": 1}),), seq=ONE)
    h = g.linear(x, g.dim("h"), "W_in", uses=Mono.of(seq=1))
    a = g.act(g.slice(h, h.dims, "strided", position_index=slice(None, None, 2)), "relu", "a")
    g.loss(g.linear(a, g.dim("out"), "W_out"))
    return g


class _ConvRead(nn.Module):
    def __init__(self, width, batch, length=16):
        super().__init__()
        self.batch, self.length = batch, length
        self.c1, self.c2 = nn.Conv1d(width, width, 3, padding=1), nn.Conv1d(width, width, 3, stride=2, padding=1)
        self.l = nn.Linear(width, 4)

    def forward(self, x):
        return self.l(self.c2(torch.relu(self.c1(x))).transpose(1, 2))


class _SlicedRead(nn.Module):
    def __init__(self, width, batch, select):
        super().__init__()
        self.batch, self.select = batch, select
        self.a, self.b = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)[:, self.select]))


def _traced_conv(length):
    axes = {"width": (8, 16), "batch": (2, 4)} | ({"length": length} if length else {})
    return trace(_ConvRead, lambda m: (torch.randn(m.batch, m.c1.in_channels, m.length),), None, {"x": "BCT"},
                 axes=axes, objective=CROSS_ENTROPY).graph


def _traced_slice(select):
    return trace(lambda width, batch: _SlicedRead(width, batch, select), lambda m: (torch.randn(m.batch, 6, m.a.in_features),),
                 None, {"x": "BTF"}, axes={"width": (8, 16), "batch": (2, 4)}, objective=CROSS_ENTROPY).graph


class _PooledRead(nn.Module):
    def __init__(self, width, batch, ceil_mode):
        super().__init__()
        self.batch = batch
        self.c, self.p = nn.Conv2d(width, width, 3, padding=1), nn.AvgPool2d(2, ceil_mode=ceil_mode)
        self.l = nn.Linear(width, 4)

    def forward(self, x):
        h = self.p(self.c(x))
        return self.l(h.permute(0, 2, 3, 1).reshape(h.shape[0], -1, h.shape[1]))


def _traced_pool(ceil_mode):
    return trace(lambda width, batch: _PooledRead(width, batch, ceil_mode),
                 lambda m: (torch.randn(m.batch, m.c.in_channels, 7, 7),), None, {"x": "BCHW"},
                 axes={"width": (8, 16), "batch": (2, 4)}).graph


def _use_broadcast_sum(fixed_first, seq=Mono.of(seq=1)):
    """W reads a + b, one operand at one position per example, the other at seq; the sum records no layout."""
    g = Graph(seq=seq)
    d = g.dim("d", width=1)
    a, b = g.input("a", d, encoding="dense"), g.input("b", d, encoding="dense")
    (a if fixed_first else b).layout = ("batch", 1, d)
    (b if fixed_first else a).layout = ("batch", g.seq, d)
    g.loss(g.linear(g.add(a, b), g.dim("out"), "W"))
    return g


MLP_PARAMS = {"W_in", "W_out"}
USE_COUNTS = {   # graph -> the parameters that sum over a count per example not known to stay fixed
    "channel-first, growing length": (lambda: _use_channels({}, lambda g: g.seq), MLP_PARAMS),
    "channel-first, growing channels, fixed length": (lambda: _use_channels({"width": 1}, lambda g: 4), MLP_PARAMS),
    "fixed lead under a growing seq": (lambda: _use_mlp(*_use_graph((("d", {"width": 1}),), lambda g: (4,))), set()),
    "growing mul count": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (("mul", g.seq, 2),))), MLP_PARAMS),
    "fixed mul count": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (("mul", 2, 3),))), set()),
    "a quotient below one times its inverse": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("mul", ("floordiv", Mono.of(seq=Fraction(1, 2)), g.seq), Mono.of(seq=Fraction(1, 2))),))), set()),
    "T // (T / width)": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("floordiv", g.seq, Mono.of(seq=1, width=-1)),))), MLP_PARAMS),
    "T // (T // width)": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("floordiv", g.seq, ("floordiv", g.seq, Mono.of(width=1))),))), MLP_PARAMS),
    "(T // width)[:-1]": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("slice", ("floordiv", g.seq, Mono.of(width=1)), None, -1, None),))), MLP_PARAMS),
    "T // T[::width]": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("floordiv", g.seq, ("slice", g.seq, None, None, Mono.of(width=1))),))), MLP_PARAMS),
    "T[::T^2] * T (a slice keeps one position)": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("mul", ("slice", g.seq, None, None, Mono.of(seq=2)), g.seq),))), MLP_PARAMS),
    "conv(T, stride T^2) * T (one position kept)": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("mul", ("conv", g.seq, 1, Mono.of(seq=2), 0, 1), g.seq),))), MLP_PARAMS),
    "pool(T, stride T^2, ceil) * T": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("mul", ("pool", g.seq, 1, Mono.of(seq=2), 0, 1, True), g.seq),))), MLP_PARAMS),
    "T // T[::2]": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("floordiv", g.seq, ("slice", g.seq, None, None, 2)),))), set()),
    "T[::(T + 1)]": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("slice", g.seq, None, None, ("add", g.seq, 1)),))), set()),
    "T[::(2 * T)]": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("slice", g.seq, None, None, ("mul", 2, g.seq)),))), set()),
    "slice to a stop": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (("slice", g.seq, None, 4, None),))),
                        set()),
    "slice from a start": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (("slice", g.seq, 1, None, None),))),
                           MLP_PARAMS),
    "the last 3": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (("slice", g.seq, -3, None, None),))), set()),
    "all but the last 3": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (("slice", g.seq, None, -3, None),))),
                           MLP_PARAMS),
    "from -5 to -2": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (("slice", g.seq, -5, -2, None),))),
                      MLP_PARAMS),
    "reversed to a stop: T[:4:-1]": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("slice", g.seq, None, 4, -1),))), MLP_PARAMS),
    "reversed from -3: T[-3::-1]": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("slice", g.seq, -3, None, -1),))), MLP_PARAMS),
    "reversed from 5: T[5::-1]": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("slice", g.seq, 5, None, -1),))), set()),
    "reversed last 2: T[:-3:-1]": (lambda: _use_mlp(*_use_graph((("d", {}),), lambda g: (
        ("slice", g.seq, None, -3, -1),))), set()),
    "inferred batch axis, fixed counts": (lambda: _use_mlp(*_use_graph((("d", {"width": 1}),), lambda g: ("infer",),
                                                                       seq=ONE)), MLP_PARAMS),
    "inferred batch axis, growing seq": (lambda: _use_mlp(*_use_graph((("d", {"width": 1}),), lambda g: ("infer",))),
                                         MLP_PARAMS),
    "per-op uses, then an unrecorded slice": (_use_declared, MLP_PARAMS),
    "strided slice, no layout": (lambda: _use_mlp(g := _use_graph((("d", {"width": 1}),))[0], g.slice(
        g.tensors["x"], g.tensors["x"].dims, "strided", position_index=slice(None, None, 2))), MLP_PARAMS),
    "growing heads": (lambda: _use_heads({"width": 1}), {"W_in"}),
    "fixed heads": (lambda: _use_heads({}), set()),
    "pool over a growing block": (_use_pool, {"W_in", "W_logits", "blocked_bias", "W_out"}),
    "pairs over growing keys": (lambda: _use_pairs(Mono.of(seq=1)), {"b"}),
    "pairs over fixed keys": (lambda: _use_pairs(ONE), {"b"}),
    "traced conv, transpose, linear: fixed length": (lambda: _traced_conv(None), set()),
    "traced conv, transpose, linear: growing length": (lambda: _traced_conv((16, 32)), {
        "c1.weight", "c1.bias", "c2.weight", "c2.bias", "l.weight", "l.bias"}),
    "traced conv, pool, reshape, linear": (lambda: _traced_pool(False), set()),
    "traced conv, ceil-mode pool, reshape, linear": (lambda: _traced_pool(True), set()),
    "broadcast sum, fixed operand first": (lambda: _use_broadcast_sum(True), {"W"}),
    "broadcast sum, growing operand first": (lambda: _use_broadcast_sum(False), {"W"}),
    "broadcast sum, fixed unrecorded layout": (lambda: _use_broadcast_sum(True, ONE), {"W"}),
    "traced int slice": (lambda: _traced_slice(slice(None, 4)), set()),
    "traced slice from a start": (lambda: _traced_slice(slice(1, None)), set()),
}


@pytest.mark.parametrize("case", USE_COUNTS, ids=list(USE_COUNTS))
def test_use_sum_noncancellation_follows_each_use_s_own_counts(case):
    """The count is each use's own, per example, on the public `derive` path as on `derive_for`'s: its layout's
    position entries wherever its features sit, exact count expressions (a product, a slice bounded by its stop, a
    rounding term in slice, convolution or pool lengths, a pool's ceil_mode flag, a pool's T / block with a block growing
    as T^1/2), growing broadcast copies (heads: W_in's; W_out contracts them), and unrecorded layouts (including
    broadcast sums and pairwise scores): stated where a count may grow or has no certified feature placement."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    build, expected = USE_COUNTS[case]
    g = build()
    found = [{name for name, stated in derivation.param_stated.items() if USE_SUM_NONCANCELLATION in stated}
             for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD))]
    assert found == [expected] * 3


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("layout", ["unrecorded", "inferred"])
def test_use_sum_noncancellation_keeps_broadcast_feature_placement_premise(reverse, layout):
    """(B,n,1) + (B,1,n) creates n linear uses per example from two single-position inputs.
    Each use has gradient +/-ones(n), while their mean is only 2/n of one use's gradient."""
    from types import SimpleNamespace

    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION

    g = Graph()
    d = g.dim("d", width=1)
    a, b = (g.input(name, d, encoding="dense") for name in ("a", "b"))
    a.layout, b.layout = ("batch", d, 1), ("batch", 1, d)
    z = g.add(b, a) if reverse else g.add(a, b)
    assert z.physical_layout is None
    if layout == "inferred":
        z.layout = ("infer", d)
    y = g.linear(z, g.dim("out"), "W")
    g.loss(y)
    for n in (16, 64, 256):
        av = torch.zeros(1, n, 1, dtype=torch.float64)
        av[:, n // 2 + 1:] = -2
        bv = torch.ones(1, 1, n, dtype=torch.float64)
        values = of(z.producer).run(z.producer, [bv, av] if reverse else [av, bv], None, None)
        assert values.shape == (1, n, n)
        expected = torch.ones(1, n, dtype=torch.float64)
        assert torch.equal(values[0, :n // 2 + 1], expected.expand(n // 2 + 1, n))
        assert torch.equal(values[0, n // 2 + 1:], -expected.expand(n // 2 - 1, n))
        w = torch.zeros(1, n, dtype=torch.float64, requires_grad=True)
        output = of(y.producer).run(y.producer, [values], w, SimpleNamespace(factor=lambda op: 1.0)).flatten()
        positive, = torch.autograd.grad(output[0], w, retain_graph=True)
        negative, = torch.autograd.grad(output[-1], w, retain_graph=True)
        mean, = torch.autograd.grad(output.mean(), w)
        assert torch.equal(positive, expected)
        assert torch.equal(negative, -expected)
        assert torch.equal(mean, expected * (2 / n))
    for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD)):
        assert USE_SUM_NONCANCELLATION in derivation.stated
        assert USE_SUM_NONCANCELLATION in derivation.param_stated["W"]


@pytest.mark.parametrize("count", ["batch", ("add", "batch", 1), ("mul", 2, ("add", "batch", 1))])
def test_use_sum_noncancellation_preserves_batch_dependent_position_arithmetic(count):
    """Only the example axis is removed. Additional batch leaves count growing uses per example;
    +/-1 use gradients have mean 2/P over P positions, even when graph.seq is fixed."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tensor_engine.counts import count_scale, layout_lead
    from tensor_engine.torch_ops import Context

    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", count, d)
    y = g.linear(x, g.dim("out"), "W")
    g.loss(y, CROSS_ENTROPY)
    assert layout_lead(x) == ("mul", count)
    assert Mono.of(batch=1) in count_scale(g, layout_lead(x))
    for batch in ((16, 64, 256) if count == "batch" else (15, 63, 255)):
        ctx = Context(size=lambda dim: 1, base_size=lambda dim: 1, factor=lambda op: 1.0,
                      init_scale=lambda op: 1.0, multiplier=lambda op: 1.0, base_residuals=lambda op: 1,
                      base_std={}, batch=batch)
        positions = ctx.position_count(count)
        assert positions == (batch if count == "batch" else (batch + 1) * (2 if count[0] == "mul" else 1))
        values = torch.ones(batch, positions, 1, dtype=torch.float64)
        values[:, positions // 2 + 1:] = -1
        w = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
        output = of(y.producer).run(y.producer, [values], w, ctx)
        positive, = torch.autograd.grad(output[0, 0, 0], w, retain_graph=True)
        negative, = torch.autograd.grad(output[0, -1, 0], w, retain_graph=True)
        mean, = torch.autograd.grad(output[0].mean(), w)
        assert (positive.item(), negative.item(), mean.item()) == (1.0, -1.0, 2 / positions)
    for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD)):
        assert USE_SUM_NONCANCELLATION in derivation.stated
        assert USE_SUM_NONCANCELLATION in derivation.param_stated["W"]


@pytest.mark.parametrize("layout", ["unrecorded", "padded infer", "downstream infer"])
def test_use_sum_noncancellation_keeps_unrecorded_position_change_premise(layout):
    """Padding inserts T positions without changing features. Neither an absent layout nor an inferred axis
    establishes a fixed count; the executed mean gradient is only 1/(T+1) of the real input position's."""
    from types import SimpleNamespace

    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    g = Graph()
    d, padding = g.dim("d"), g.dim("padding", seq=1)
    x = g.input("x", d, encoding="dense")
    padded = g.spatial_transform(x, "padded", ("pad", (0, 0, 0, padding), 0.0))
    z = g.reshape(padded, padded.dims, "merged") if layout == "downstream infer" else padded
    if layout != "unrecorded":
        z.layout = ("infer", d)
    g.loss(g.linear(z, g.dim("out"), "W"))
    for T in (15, 63, 255):
        def size(dim):
            assert dim == padding
            return T
        unit = torch.zeros(1, 1, 8, dtype=torch.float64)
        unit[..., 0] = 1
        values = of(padded.producer).run(padded.producer, [unit], None, SimpleNamespace(size=size))
        assert values.shape == (1, T + 1, 8)
        w = torch.zeros(8, dtype=torch.float64, requires_grad=True)
        y = values @ w
        one = torch.autograd.grad(y[0, 0], w, retain_graph=True)[0]
        mean = torch.autograd.grad(y.mean(), w)[0]
        assert torch.equal(one, unit[0, 0])
        assert torch.equal(mean, one / (T + 1))
    for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD)):
        assert USE_SUM_NONCANCELLATION in derivation.stated
        assert USE_SUM_NONCANCELLATION in derivation.param_stated["W"]


@pytest.mark.parametrize("leaf_kind", ["dimension", "input extent"])
def test_use_sum_noncancellation_clamps_each_extent_before_multiplying(leaf_kind):
    """max(1, round(64/r)) * r grows as r; unit per-use gradients can have mean only 2/r."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tensor_engine.counts import positive_count_scale, raw_scale
    from tensor_engine.torch_ops import Context

    g = Graph()
    d = g.dim("d", base_size=1)
    shrinking = g.dim("shrinking", base_size=64, width=-1)
    growing = g.dim("growing", base_size=1, width=1)
    x = g.input("x", d, encoding="dense")
    if leaf_kind == "dimension":
        leaves = (shrinking, growing)
    else:
        g.position_extents = {("x", 1): (64, shrinking.size), ("x", 2): (1, growing.size)}
        leaves = (("input", "x", 1), ("input", "x", 2))
    count = ("mul", *leaves)
    x.layout = ("batch", count, d) if leaf_kind == "dimension" else ("batch", *leaves, d)
    y = g.linear(x, g.dim("out", base_size=1), "W")
    g.loss(y, CROSS_ENTROPY)
    for leaf, dim in zip(leaves, (shrinking, growing)):
        expected = {ONE, dim.size}
        assert set(raw_scale(g, leaf)) == expected
        assert set(positive_count_scale(g, leaf)) == expected
    for r in (128, 256, 512):
        shape = Shape({name: dim.base_size for name, dim in g.dims.items()}, {"width": r}, {})
        ctx = Context(size=lambda dim: shape.size(g, dim.name), base_size=lambda dim: dim.base_size,
                      factor=lambda op: 1.0, init_scale=lambda op: 1.0, multiplier=lambda op: 1.0,
                      base_residuals=lambda op: 1, base_std={}, ratios=shape.ratios,
                      position_extents=g.position_extents)
        assert [ctx.position_count(leaf) for leaf in leaves] == [1, r]
        assert ctx.position_count(count) == r
        values = torch.ones(1, r, 1, dtype=torch.float64)
        values[:, r // 2 + 1:] = -1
        if leaf_kind == "input extent":
            values = values[:, None]
        w = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
        output = of(y.producer).run(y.producer, [values], w, ctx).flatten()
        positive, = torch.autograd.grad(output[0], w, retain_graph=True)
        negative, = torch.autograd.grad(output[-1], w, retain_graph=True)
        mean, = torch.autograd.grad(output.mean(), w)
        assert (positive.item(), negative.item(), mean.item()) == (1.0, -1.0, 2 / r)
    for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD)):
        assert USE_SUM_NONCANCELLATION in derivation.stated
        assert USE_SUM_NONCANCELLATION in derivation.param_stated["W"]


@pytest.mark.parametrize("reading", ["upper bound", "positive scale"])
def test_count_products_deduplicate_before_expanding(monkeypatch, reading):
    """Thirty identical two-term factors have 31 distinct powers; do not enumerate 2^30 choices."""
    from tensor_engine.counts import positive_count_scale, raw_scale

    g = Graph()
    length = g.dim("length", base_size=1, seq=1)
    factors = (("add", length, 1),) * 30
    count = ("mul", *factors)
    add = Mono.__add__
    operations = 0

    def bounded_add(left, right):
        nonlocal operations
        operations += 1
        assert operations <= 4096, "count analysis expanded duplicate combinations"
        return add(left, right)

    with monkeypatch.context() as patch:
        patch.setattr(Mono, "__add__", bounded_add)
        scale = (raw_scale(g, count) if reading == "upper bound"
                 else positive_count_scale(g, count))
    assert set(scale) == {Mono.of(seq=power) for power in range(31)}


@pytest.mark.parametrize("start", [1, None], ids=["drop-prefix", "full-slice"])
@pytest.mark.parametrize("reading", ["upper bound", "positive scale", "layouts", "derivation"])
def test_nested_slice_count_analysis_visits_nodes_linearly(monkeypatch, start, reading):
    """Thirty slices take linear work, including cross-calls between upper bounds and attained scales."""
    import tensor_engine.counts as counts_module
    import tensor_engine.solve as solve
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tensor_engine.graph import count_value

    g = Graph(seq=Mono.of(seq=1))
    d, length = g.dim("d"), g.dim("length", seq=1)
    depth = 30
    count = length
    for _ in range(depth):
        count = ("slice", count, start, None, None)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", count, d)
    y = g.linear(x, g.dim("out"), "W")
    g.loss(y, CROSS_ENTROPY)
    for T in (64, 128):
        def leaf(expr):
            assert expr is length
            return T
        assert count_value(count, leaf) == (T - depth if start == 1 else T)

    operations = 0
    leaf_visits = 0

    def bounded(function):
        def read(graph, expr, *args):
            nonlocal operations, leaf_visits
            operations += 1
            leaf_visits += int(expr is length)
            assert operations <= 16 * (depth + 1), "nested count analysis repeated a subtree"
            return function(graph, expr, *args)
        return read

    with monkeypatch.context() as patch:
        patch.setattr(counts_module, "raw_scale", bounded(counts_module.raw_scale))
        patch.setattr(counts_module, "positive_count_scale", bounded(counts_module.positive_count_scale))
        expected = {ONE, Mono.of(seq=1)}
        if reading == "upper bound":
            assert set(counts_module.raw_scale(g, count)) == expected
        elif reading == "positive scale":
            scale = counts_module.positive_count_scale(g, count)
            if start == 1:
                assert scale is None             # dropping a prefix need not leave a positive count
            else:
                assert set(scale) == expected
        elif reading == "layouts":
            scales = solve._lead_scales(g)
            assert set(scales[x.name]) == expected
            assert set(scales[y.name]) == expected
        else:
            derivation = derive(g)
            assert USE_SUM_NONCANCELLATION in derivation.stated
            assert USE_SUM_NONCANCELLATION in derivation.param_stated["W"]
    if reading != "derivation":
        assert leaf_visits <= 2, "input/output layouts or the two readings repeated the base count"


def test_use_sum_noncancellation_keeps_large_uncertified_divisor_premise():
    """The reported thirty-factor zero product leaves stride one and a genuinely growing count."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tensor_engine.graph import count_value

    g = Graph()
    d, length = g.dim("d"), g.dim("length", seq=1)
    stride = ("add", 1, ("mul", 0, *(("add", length, 1) for _ in range(30))))
    count = ("floordiv", length, stride)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", count, d)
    g.loss(g.linear(x, g.dim("out"), "W"))
    for T in (16, 64, 256):
        def leaf(expr):
            assert expr == length
            return T
        assert count_value(stride, leaf) == 1
        assert count_value(count, leaf) == T
    for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD)):
        assert USE_SUM_NONCANCELLATION in derivation.stated
        assert USE_SUM_NONCANCELLATION in derivation.param_stated["W"]


def test_use_sum_noncancellation_keeps_count_product_limit_premise():
    """Distinct powers beyond the expansion cap remain unresolved on both count-analysis paths."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tensor_engine.counts import MAX_COUNT_TERMS, positive_count_scale, raw_scale

    g = Graph()
    d = g.dim("d")
    count = ("mul", *(("add", ONE, Mono.of(seq=2 ** k)) for k in range(MAX_COUNT_TERMS.bit_length())))
    assert raw_scale(g, count) is None
    assert positive_count_scale(g, count) is None
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", count, d)
    g.loss(g.linear(x, g.dim("out"), "W"))
    for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD)):
        assert USE_SUM_NONCANCELLATION in derivation.stated
        assert USE_SUM_NONCANCELLATION in derivation.param_stated["W"]


@pytest.mark.parametrize("numerator", [-1, ("mul", -1, 1)])
def test_use_sum_noncancellation_keeps_signed_floor_rounding_premise(numerator):
    """A negative numerator rounds down to -1 even when its ratio tends to zero, so the layout has T positions."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tensor_engine.graph import count_value
    g = Graph()
    d, length = g.dim("d"), g.dim("length", seq=1)
    count = ("mul", -1, ("floordiv", numerator, length), length)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", count, d)
    g.loss(g.linear(x, g.dim("out"), "W"))
    for T in (16, 64, 256):
        def leaf(expr):
            assert expr == length
            return T
        assert count_value(count, leaf) == T
    for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD)):
        assert USE_SUM_NONCANCELLATION in derivation.stated
        assert USE_SUM_NONCANCELLATION in derivation.param_stated["W"]


@pytest.mark.parametrize("step", [("mul", -1, 1), ("add", -2, 1)])
def test_use_sum_noncancellation_keeps_unresolved_slice_direction_premise(step):
    """The expression step is -1: [:3:step] grows as T-4, even though its stop is a positive constant."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tensor_engine.graph import count_value
    g = Graph()
    d, length = g.dim("d"), g.dim("length", seq=1)
    count = ("slice", length, None, 3, step)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", count, d)
    g.loss(g.linear(x, g.dim("out"), "W"))
    for T in (16, 64, 256):
        def leaf(expr):
            assert expr == length
            return T
        assert count_value(count, leaf) == T - 4
    for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD)):
        assert USE_SUM_NONCANCELLATION in derivation.stated
        assert USE_SUM_NONCANCELLATION in derivation.param_stated["W"]


@pytest.mark.parametrize("stride_kind", ["signed cancellation", "zero product", "vanishing quotient", "empty slice"])
@pytest.mark.parametrize("length_kind", ["slice", "floordiv", "conv", "pool"])
def test_use_sum_noncancellation_keeps_uncertified_divisor_premise(stride_kind, length_kind):
    """Each stride is exactly one, so the layout has T positions, not a fixed count. An unattained upper bound
    on the stride would omit the premise needed for unit per-use gradients whose mean is only 2/T."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tensor_engine.graph import count_value
    g = Graph(seq=Mono.of(seq=1))
    d, length = g.dim("d"), g.dim("length", seq=1)
    x = g.input("x", d, encoding="dense")
    stride = {
        "signed cancellation": ("add", length, ("mul", -1, length), 1),
        "zero product": ("add", ("mul", 0, length), 1),
        "vanishing quotient": ("add", ("mul", ("floordiv", 1, length), length, length), 1),
        "empty slice": ("add", ("mul", ("slice", length, 1, 1, None), length), 1),
    }[stride_kind]
    count = {
        "slice": ("slice", length, None, None, stride),
        "floordiv": ("floordiv", length, stride),
        "conv": ("conv", length, 1, stride, 0, 1),
        "pool": ("pool", length, 1, stride, 0, 1, False),
    }[length_kind]
    x.layout = ("batch", count, d)
    g.loss(g.linear(x, g.dim("out"), "W"))
    for T in (16, 64, 256):
        def leaf(expr):
            assert expr == length
            return T
        assert count_value(stride, leaf) == 1
        assert count_value(count, leaf) == T
    for derivation in (derive(g), derive(g, optimizer=ADAM), derive_for(g, SGD)):
        assert USE_SUM_NONCANCELLATION in derivation.stated
        assert {name for name, stated in derivation.param_stated.items()
                if USE_SUM_NONCANCELLATION in stated} == {"W"}


def test_use_sum_noncancellation_follows_the_primitives_own_weight_gradient_positions():
    """Gains and biases sum their weight gradient over the graph's P_eff positions, which no layout or op attribute
    records: on a graph whose positions grow at a fixed seq, a norm gain states it."""
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tests.derivation_grid import GRAPHS
    derivation = derive_for(GRAPHS["deep_modern_tied_pos"](), ADAM)
    assert USE_SUM_NONCANCELLATION in derivation.param_stated["ln_attn"]


def _bias_after(reduce, seq, positions):
    """A bias read after the sequence is pooled over growing blocks or averaged to one position."""
    g = Graph(seq=seq, positions=positions)
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    if reduce == "pool":
        h = g.pool(g.linear(x, d, "W"), g.linear(x, d, "W_z"), g.dim("block", compression=1), "pooled", bias=False)
    else:
        h = g.position_reduce(x, "mean", keepdim=True)
    g.loss(g.linear(g.bias(h, "b"), g.dim("out"), "head"), CROSS_ENTROPY)
    return g, next(op for op in g.ops if op.kind == "bias")


SEQ = Mono.of(seq=1)


@pytest.mark.parametrize("reduce, seq, positions, expected", [
    ("pool", SEQ, SEQ, Mono.of(seq=1, compression=-1)),   # independent positions: the pooled count
    ("mean", ONE, ONE, ONE),                              # one contribution per example
    ("pool", SEQ, ONE, None)])                            # coherent positions pooled: not derived
def test_a_bias_after_a_position_reduction_reads_the_derived_effective_positions(reduce, seq, positions, expected):
    """Not derived, the premise reads the graph's P_eff capped by the count (here one, never the count ratio r^-1)."""
    from tensor_engine.primitives.base import effective_positions
    from tensor_engine.solve import _use_counts
    g, op = _bias_after(reduce, seq, positions)
    assert effective_positions(op, g) == expected
    assert _use_counts(op, g)[1] == (positions if expected is None else expected)


def _pool_growing_with_the_sequence(positions):
    """T = n positions pooled over r = n slots (a fixed T / r blocks), the pool's own bias trained, a head after it."""
    g = Graph(seq=Mono.of(width=1), positions=positions)
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.pool(g.linear(x, d, "W"), g.linear(x, d, "W_z"), g.dim("block", width=1), "pooled", bias=True)
    g.loss(g.linear(h, g.dim("out"), "head"))
    return g


@pytest.mark.parametrize("positions", [ONE, Mono.of(width=1)])
def test_a_pools_own_bias_sums_over_its_blocks(positions):
    """The pool's bias gradient sums over its T / r blocks, a fixed count here: P_eff one, derived, not the graph's P_eff
    over the block size (n^-1 at a fixed P_eff, below one position)."""
    from tensor_engine.assumptions import USE_EFFECTIVE_POSITIONS
    from tensor_engine.primitives.base import use_positions
    g = _pool_growing_with_the_sequence(positions)
    pool = next(op for op in g.ops if op.kind == "pool")
    assert use_positions(pool, g) == ONE
    assert USE_EFFECTIVE_POSITIONS not in derive_for(g, ADAM).param_stated.get(pool.param.name, ())


def test_a_stated_use_keeps_its_prefix_dims():
    """A head over (heads, d) after a pool whose blocks' P_eff is not derived (coherent positions, a growing count):
    the premise is stated and the use is read at the stored P_eff, the heads it is applied along included."""
    from tensor_engine.assumptions import USE_EFFECTIVE_POSITIONS
    from tensor_engine.primitives.base import use_positions
    g = Graph(seq=Mono.of(width=1), positions=Mono.of(width=Fraction(1, 2)))
    d, heads = g.dim("d", width=1), g.dim("heads", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.pool(g.linear(x, d, "W"), g.linear(x, d, "W_z"), g.dim("block", width=Fraction(1, 2)), "pooled",
               bias=False)
    head = g.linear(g.linear(h, (heads, d), "W_heads"), g.dim("out"), "head", over=(d,))
    g.loss(g.linear(head, g.dim("o"), "readout"), CROSS_ENTROPY)
    op = head.producer
    assert op.attrs.get("positions_stated") and use_positions(op, g) == Mono.of(width=Fraction(3, 2))
    assert USE_EFFECTIVE_POSITIONS in derive_for(g, ADAM).param_stated["head"]


def test_an_omitted_use_positions_is_rederived_after_a_projection():
    """T = n, P_eff n^1/2, blocks of r on an axis of their own: n / r and n^1/2 do not compare at build, so the head's
    omitted P_eff is the graph's under a premise; along r = n the pool keeps one block, which the head re-derives (one,
    derived), while a declared P_eff is kept."""
    g = Graph(seq=Mono.of(width=1), positions=Mono.of(width=Fraction(1, 2)))
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.pool(g.linear(x, d, "W"), g.linear(x, d, "W_z"), g.dim("block", r=1), "pooled", bias=False)
    g.loss(g.linear(h, g.dim("out"), "head"))
    g.loss(g.linear(h, g.dim("o"), "declared", positions=Mono.of(width=1)))
    head, declared = (next(op for op in g.ops if op.output.name == name) for name in ("head", "declared"))
    assert head.attrs["positions"] == g.positions and head.attrs.get("positions_stated")
    projected = g.along({"width": Fraction(1), "r": Fraction(1)})
    head, declared = (next(op for op in projected.ops if op.output.name == name) for name in ("head", "declared"))
    assert head.attrs["positions"] == ONE and "positions_stated" not in head.attrs
    assert declared.attrs["positions"] == Mono.of(t=1)


def test_an_omitted_use_positions_is_the_inputs_not_the_graph_default():
    """A head after the pool executes T / r positions: its omitted P_eff is theirs (one), not the graph's default T; a
    declared one is kept as declared."""
    g = _pool_growing_with_the_sequence(Mono.of(width=1))
    head = g.ops[-1]
    assert head.attrs["positions"] == ONE and "positions_stated" not in head.attrs
    first = next(op for op in g.ops if op.output.name == "W")
    assert first.attrs["positions"] == g.positions
    g.linear(g.input("y", g.dims["d"], encoding="dense"), g.dims["out"], "W_declared", positions=ONE)
    assert g.ops[-1].attrs["positions"] == ONE


def test_a_bias_after_a_growing_global_mean_is_refused():
    with pytest.raises(DerivationError, match="growing position reduction"):
        derive_for(_bias_after("mean", SEQ, ONE)[0], ADAM)


def test_a_pooled_bias_under_coherent_positions_states_its_effective_positions():
    """A fixed declared P_eff over a growing sequence pooled: how many of the T / r positions are independent is not
    derived (a count ratio would put it below one), so the graph's P_eff is read under a stated premise."""
    from tensor_engine.assumptions import USE_EFFECTIVE_POSITIONS
    stated = derive_for(_bias_after("pool", SEQ, ONE)[0], ADAM).param_stated
    assert USE_EFFECTIVE_POSITIONS in stated["b"]
    assert USE_EFFECTIVE_POSITIONS not in stated["W"] and USE_EFFECTIVE_POSITIONS not in stated["W_z"]


def test_an_unknown_count_atom_is_refused():
    """A count atom other than "batch", an int, a dim, a scale or an expression is refused, not read as fixed."""
    from tensor_engine.counts import count_scale
    with pytest.raises(ValueError, match="unknown count 'rows'"):
        count_scale(Graph(), "rows")


def test_a_head_after_a_growing_position_reduction_is_refused():
    """A head after a growing position reduction, whose uses would not sum over positions, is refused at build."""
    g, x = _use_graph((("d", {"width": 1}),))
    with pytest.raises(DerivationError, match="follows growing position reduction"):
        g.linear(g.position_reduce(x, "pooled", axes=(1,)), g.dim("out"), "W_head")


def test_a_coherent_growing_memory_conforms():
    """Without decay, over a scores' input of 4 features its values and gates also map: the engine's read exponent along
    T over the values' is the coherent 1 and the executed one over T = 32..512 is within 0.15 of the engine's (E[o^2]
    = a T + b T^2: the CLT part fades as T grows; -0.18 over T = 8..128)."""
    graph = _sequence_graph(Mono.of(seq=1), False, decay=False)
    kwargs = {**SEQUENCE_KWARGS, "base": {**SEQUENCE_KWARGS["base"], "in": 4}, "ratios": (4, 16, 64)}
    checks = {(c.quantity, c.name): c for c in conformance(graph, ADAM, "seq", **{**kwargs, "seeds": SEQUENCE_SEEDS})}
    c, v = checks[("forward", "o")], checks[("forward", "W_v")]
    assert c.engine - v.engine == pytest.approx(1) and off([c], SEQUENCE_SIZES) == []


def test_a_fixed_memory_over_maps_of_the_scores_input_is_read_given_it():
    """Over a fixed memory the meeting across positions is an O(1) constant (`GIVEN_INPUT`, stated), as an attention's
    over a fixed count: no refusal, nothing found."""
    from tensor_engine.provenance import GIVEN_INPUT, correlated_operands
    found, stated = correlated_operands(_sequence_graph(None, True))
    assert found == [] and [s.name for s in stated] == [GIVEN_INPUT.name]


# Along width with the sequence tied to it (T = 16 x ratio): over a 4-feature input the Gram's part of the read's mean
# square, ~ T / in of it, dominates from the base (claims.DELTA_RULE_SHARED_PROJECTION)
SHARED_KWARGS = dict(ratios=(1, 4, 16), base={**WIDTH_MEMORY_KWARGS["base"], "in": 4}, seq=16, batch=1)
# the power rule's needs (`validate.off`'s "needs ~N seeds" at a first run): 10 for the reads and the value gradient,
# 26 for the write strength's noisier gradient
SHARED_SEEDS, BETA_SEEDS = powered_seeds(10), powered_seeds(26)


def _ratio_check(graph, d, quantity, num, den, axis="width", seeds=SHARED_SEEDS, **kwargs) -> Check:
    """The measured slope of ``num`` over ``den`` (one RMS each, `quantity`) along ``axis`` against the derivation's."""
    return ratio_check(graph, d, ADAM, axis, SHARED_KWARGS["ratios"], SHARED_KWARGS["base"], quantity, num, den,
                       seeds=seeds, seq=SHARED_KWARGS["seq"], batch=SHARED_KWARGS["batch"], **kwargs)


def _shared_read(own_inputs: bool) -> Check:
    graph = _sequence_graph(None, False, decay=False, own_inputs=own_inputs, seq=n(1), width=True)
    return _ratio_check(graph, derive_for(graph, ADAM), "forward", "o", "W_v", positions=n(1))


def test_keys_and_values_of_one_input_read_coherent_along_width():
    """A growing memory (seq ~ n, no decay) whose keys and values are maps of one fixed-size input: they meet across
    positions through its Gram (`Dependence.across`), so the read over the values is coherent at init, seq n^-1/2 =
    n^1/2 (claims.DELTA_RULE_SHARED_PROJECTION), where values of an input of their own keep the CLT seq^1/2 n^-1/2 = 1.
    Both conform; the shared read misses the CLT reading."""
    shared, own = _shared_read(False), _shared_read(True)
    assert (shared.engine, own.engine) == (pytest.approx(0.5), pytest.approx(0))
    assert off([shared, own], MEMORY_SIZES) == []
    assert fired([replace(shared, engine=own.engine)], MEMORY_SIZES)


def _self_query_graph(same: bool) -> Graph:
    """An erasing scan over a fixed sequence, width growing; the query is the key (``same``) or a map of its own."""
    g = Graph(seq=Mono())
    d_in, d, heads, out = g.dim("in"), g.dim("d", width=1), g.dim("heads"), g.dim("out")
    dk, dv, hv = (g.dim(name, width=1) for name in ("dk", "dv", "hv"))
    h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), d, "W_x"), "h")
    v, beta = g.linear(h, (heads, dv), "W_v"), g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    q = k if same else g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    o = g.delta_rule(q, k, v, None, beta, "o")
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), out, "W_out"), CROSS_ENTROPY)
    return g


def _gradient(same: bool, name: str) -> Check:
    graph = _self_query_graph(same)
    init = Assumptions(gradient_scale="init")
    return _ratio_check(graph, derive_for(graph, ADAM, init), "grad", name, "o", assumptions=init,
                        seeds=BETA_SEEDS if name == "beta" else SHARED_SEEDS)


@pytest.mark.parametrize("name", ["W_v", "beta"])
def test_a_query_that_is_the_key_reads_its_own_score_aligned_in_the_gradient(name):
    """q is k: the gradients at the values (tensor W_v: sum_t c_ts do_t) and at the write strength (tensor beta:
    (G^T k) . (v - X^T k), G holding q_t do_t^T) at init read the score q_s . k_s = |k_s|^2 aligned
    (claims.DELTA_RULE_SELF_READ), dk^1/2 above their reading with a query of its own, whose scores are CLT sums. Both
    conform; the self-query's misses the CLT reading."""
    same, own = _gradient(True, name), _gradient(False, name)
    assert same.engine - own.engine == pytest.approx(0.5)
    assert off([same, own], MEMORY_SIZES) == []
    assert fired([replace(same, engine=own.engine)], MEMORY_SIZES)


def _issue(pair: str) -> str:
    return (f"o: delta_rule reads {pair} across its growing count through 'x' only, whose features grow: their Gram "
            "across positions, and so the sum's growth (the count's square for repeated positions; count + count^2 / "
            "features, at least the count, for independent ones), is a statistic of the data law; read coherent, an "
            "upper bound (the output may fall below it)")


@pytest.mark.parametrize("same", [False, True])
def test_keys_and_values_meeting_only_through_a_growing_input_is_an_issue(same):
    """Through an input whose features grow the Gram across positions is the data law's (independent positions give
    T + T^2 / in, repeated ones T^2): the coherent reading is kept, an upper bound, and reported; with q is k also its
    scores' Gram, which the rule reads aligned."""
    graph = _sequence_graph(None, False, decay=False, seq=Mono.of(seq=1), width=True)
    grown = Graph(seq=Mono.of(seq=1))
    x = grown.input("x", grown.dim("in", width=1), encoding="dense")
    heads, dk, dv = grown.dim("heads"), grown.dim("dk", width=1), grown.dim("dv", width=1)
    k = grown.norm(grown.linear(x, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    q = k if same else grown.norm(grown.linear(x, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    o = grown.delta_rule(q, k, grown.linear(x, (heads, dv), "W_v"), None, None, "o", erase=False)
    grown.loss(grown.linear(grown.reshape(o, (grown.dim("hv", width=1),), "merge"), grown.dim("out"), "W_out"),
        CROSS_ENTROPY)
    fixed, growing = derive_for(graph, ADAM), derive_for(grown, ADAM)
    assert coherent_average_names(fixed.assumptions) == coherent_average_names(growing.assumptions) == ("o",)
    assert fixed.issues == []
    assert [i for i in growing.issues if "across its growing count" in i] == [_issue("k and W_v")] + (
        [_issue("k")] if same else [])


# each control breaks one conjunct of theta = beta ||k||^2 = 1 with erasure and q is k ("decay" breaks none: theta does
# not depend on it, nor does an alias of k as q or a split and flatten of it, so they still report). The paths split dk
# into (a, b, c), order the executed axes (batch, position, heads, a, b, c) and flatten: q . k is ||k||^2 only where both
# paths' coordinate maps are equal ("same order": one (b, a, c) on both). "permuted" reads k's values at other coordinates
# (executed: max|o - v| = 2.58, W_k's gradient norm 7.88); "both permuted", (b, a, c) for q and (c, b, a) for k, does too
# though both paths spread k's lineage alike (executed: max|o - v| = 2.061, the source gradient norm 3.483)
IDENTITY, BAC, CBA = (0, 1, 2, 3, 4, 5), (0, 1, 2, 4, 3, 5), (0, 1, 2, 5, 4, 3)
THETA_ONE_CASES = {"theta one": {}, "decay": dict(decay=True), "alias": dict(alias=True), "beta": dict(beta=True),
                   "no erase": dict(erase=False), "own query": dict(same=False), "key gain": dict(gain=True),
                   "rms key": dict(kind="rms"), "regrouped": dict(q_order=IDENTITY), "permuted": dict(q_order=BAC),
                   "both permuted": dict(q_order=BAC, k_order=CBA), "same order": dict(q_order=BAC, k_order=BAC),
                   "detached query": dict(q_cut=True), "detached key": dict(k_cut=True),
                   "both detached": dict(q_cut=True, k_cut=True)}
REPORTED = ("theta one", "decay", "alias", "regrouped", "same order")


@pytest.mark.parametrize("case", THETA_ONE_CASES)
def test_a_unit_key_read_as_its_own_query_without_a_write_strength_is_reported(case):
    """q is k, erasing, no write strength, a gainless L2 key: theta = ||k||^2 = 1, so o_t = v_t and the keys' gradient
    vanishes (claims.DELTA_RULE_SELF_READ; executed: o equals v, W_k's gradient ~1e-16 of W_v's). Reported with a decay
    too and where q and k hold k's coordinates by equal exact maps through which the gradient passes; each other control
    breaks one conjunct (a detached q or k leaves the other's gradient term: `test_a_detached_self_read_keeps_its_key_gradient`)."""
    c = {**dict(decay=False, beta=False, erase=True, same=True, alias=False, q_order=None, k_order=None, gain=False,
                kind="l2", q_cut=False, k_cut=False), **THETA_ONE_CASES[case]}
    g = Graph(seq=Mono())
    heads, dk, dv = g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
    split = (heads, g.dim("a", width=1), g.dim("b"), g.dim("c"))

    def reordered(t, order, name):          # split dk, reorder the executed axes by ``order``, flatten
        moved = tuple(split[i - 2] for i in order[2:])
        swapped = g.reshape(g.reshape(t, split, f"{name}_split"), moved, f"{name}_swap", order=order)
        return g.reshape(swapped, (heads, dk), f"{name}_flat")

    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_x"), "h")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=c["gain"], over=(dk,), kind=c["kind"])
    q = k if c["same"] else g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    q = g.reshape(q, q.dims, "alias") if c["alias"] else q
    q = reordered(q, c["q_order"], "q") if c["q_order"] else q
    key = reordered(k, c["k_order"], "key") if c["k_order"] else k
    q = g.stop_gradient(q, "q_cut") if c["q_cut"] else q
    key = g.stop_gradient(key, "key_cut") if c["k_cut"] else key
    gate = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta") if c["beta"] else None
    decay = g.act(g.linear(h, (heads, dk), "W_decay"), "bounded_decay", "decay") if c["decay"] else None
    o = g.delta_rule(q, key, g.linear(h, (heads, dv), "W_v"), decay, gate, "o", erase=c["erase"])
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    issues = of(o.producer).issues(o.producer, resolve_assumptions(g, Assumptions()))      # the rule's own (an rms key's erasing scan derives infeasible)
    if case in ("theta one", "alias", "regrouped"):
        assert derive_for(g, ADAM).issues == list(issues)
    found = [i for i in issues if "as its query with no write strength" in i]
    assert found == ([] if case not in REPORTED else [
        f"o: delta_rule reads its unit key {key.name} as its query with no write strength: theta = ||k||^2 = 1 under "
        "`norm eps negligible`, so o_t = v_t and the read does not depend on the keys (claims.DELTA_RULE_SELF_READ): "
        "their gradient is negligible, and what only they read is degenerate"])


@pytest.mark.parametrize("cut", ["none", "query", "key"])
def test_a_detached_self_read_keeps_its_key_gradient(cut):
    """The executed scan: unit keys (1, 0), (3/5, 4/5), values (1, 0), erasing, no beta or decay: o_2 = v_2 either way,
    but d o_2[0] / d z_2 (z the keys' L2-normalised input) is 0 only when q is k on one differentiated path; detaching q
    (or k) leaves the other's term, -+(16/25, -12/25)."""
    z = torch.tensor([[1.0, 0.0], [0.6, 0.8]], dtype=torch.float64, requires_grad=True)
    k = F.normalize(z, dim=-1)
    q, key = (k.detach(), k) if cut == "query" else (k, k.detach()) if cut == "key" else (k, k)
    v = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    o = delta_rule(q[None], key[None], v[None])
    o[0, -1, 0].backward()
    assert torch.allclose(o[0, -1], v[-1], atol=1e-15)
    sign = {"none": 0, "query": 1, "key": -1}[cut]
    assert torch.allclose(z.grad, torch.tensor([[0.0, 0.0], [-0.64 * sign, 0.48 * sign]], dtype=torch.float64),
                          atol=1e-15)


@pytest.mark.parametrize("swapped", [False, True])
def test_a_self_read_key_whose_last_axis_is_not_the_normalised_one_is_not_reported(swapped):
    """k (dk, dk) normalised over its last axis, read as q and k through one reorder: swapping its two dk axes leaves
    the dim names but sums the unnormalised axis (theta is not ||k||^2 = 1); the unswapped control reports."""
    g = Graph(seq=Mono())
    dk, dv = g.dim("dk", width=1), g.dim("dv", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_x"), "h")
    k = g.norm(g.linear(h, (dk, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    key = g.reshape(k, (dk, dk), "key", order=(0, 1, 3, 2) if swapped else (0, 1, 2, 3))
    o = g.delta_rule(key, key, g.linear(h, (dk, dv), "W_v"), None, None, "o")
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=2),), "merge"), g.dim("out"), "W_out"))
    found = [i for i in of(o.producer).issues(o.producer, resolve_assumptions(g, Assumptions())) if "as its query with no write strength" in i]
    assert found == ([] if swapped else [
        "o: delta_rule reads its unit key key as its query with no write strength: theta = ||k||^2 = 1 under `norm eps "
        "negligible`, so o_t = v_t and the read does not depend on the keys (claims.DELTA_RULE_SELF_READ): their "
        "gradient is negligible, and what only they read is degenerate"])


def _across_graph(path: str) -> Graph:
    """A growing memory whose keys read x; the values read x through ``path``: "zero" a zero-init map added to an
    input of their own (nothing at init), "mlp" a nonlinear map."""
    g = Graph(seq=Mono.of(seq=1))
    d_in, heads, dk, dv = g.dim("in"), g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
    d = g.dim("d", width=1)
    h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), d, "W_x"), "h")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    if path == "zero":
        own = g.norm(g.linear(g.input("x_v", d_in, encoding="dense"), d, "W_xv"), "h_v")
        v = g.add(g.linear(own, (heads, dv), "W_v"), g.linear(h, (heads, dv), "W_z", zero_init=True), "v")
    else:
        v = g.linear(g.act(g.linear(h, d, "W_up"), "gelu", "mlp"), (heads, dv), "W_v")
    o = g.delta_rule(q, k, v, None, None, "o", erase=False)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def test_a_zero_init_map_of_the_keys_input_does_not_meet_them():
    """Values reading the keys' input only through a zero-init map read nothing of it at init: no record, CLT."""
    from tensor_engine.provenance import correlated_operands
    graph = _across_graph("zero")
    assert correlated_operands(graph)[0] == [] and coherent_average_names(derive_for(graph, ADAM).assumptions) == ()


def test_a_nonlinear_path_meets_under_the_stated_kernel_assumption():
    """Through a nonlinear map the Gram's rank is not bounded by the input's features: the coherent reading is kept,
    resting on the stated kernel assumption (`provenance.GRAM_ACROSS_POSITIONS`)."""
    from tensor_engine.provenance import GRAM_ACROSS_POSITIONS
    d = derive_for(_across_graph("mlp"), ADAM)
    assert coherent_average_names(d.assumptions) == ("o",) and d.issues == []
    assert [s.statement for s in d.stated if s.name == GRAM_ACROSS_POSITIONS.name] == [
        f"o: {GRAM_ACROSS_POSITIONS.statement}"]


def _ids_graph(own_values: bool, zero: tuple = ()) -> Graph:
    """Linear attention (memory = seq) over embedded one-hot ids of a fixed vocabulary; values of the same ids or of
    ids of their own; the maps named in ``zero`` zero-initialised."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d, heads, dk, dv = (g.dim(s) for s in ("vocab", "d", "heads", "dk", "dv"))

    def embedded(name):
        return g.norm(g.linear(g.input(name, vocab, encoding="one_hot"), d, f"E_{name}"), f"h_{name}")
    h = embedded("x")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{c}", zero_init=f"W_{c}" in zero), c, gain=False, over=(dk,),
                   kind="l2") for c in "qk")
    o = g.delta_rule(q, k, g.linear(embedded("x_v") if own_values else h, (heads, dv), "W_v"), None, None, "o",
                     erase=False)
    g.loss(g.linear(g.reshape(o, (g.dim("hv"),), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("own_values", [False, True])
def test_a_growing_memory_over_a_fixed_vocabularys_ids_is_read_coherent(own_values):
    """P52: ids of a fixed vocabulary have direction overlap f = pi + (1 - pi) / d >= pi, so the memory's mean square
    grows as its count's square (coherent), not the CLT count; values of ids of their own are independent of the
    scores but share their vocabulary's mean (no flip cancels it): coherent too, as executed past the crossover (4 ids;
    at 64, T^-1/2 lies below it). The read over the values grows as seq."""
    graph = _ids_graph(own_values)
    d = derive_for(graph, ADAM)
    memory = effective_memory(graph.seq, Mono.of(), False, False)
    assert coherent_average_names(d.assumptions) == ("o",)
    assert d.forward["o"] - d.forward["W_v"] == aligned_gain(memory, "aligned")
    base = {"vocab": 4, "d": 16, "heads": 1, "dk": 8, "dv": 8, "hv": 8, "out": 3}
    check = _conformance(graph, "seq", base, "o", seq=16, positions=Mono.of(seq=1))
    assert validate.off([check], READ_SIZES) == []


def test_a_memory_of_zero_keys_shares_no_mean():
    """Zero keys make the memory read exactly zero at init: no coherent average is read, though the values' ids would."""
    d = derive_for(_ids_graph(True, ("W_k",)), ADAM)
    assert coherent_average_names(d.assumptions) == ()


@pytest.mark.parametrize("own_values", [False, True])
def test_the_trained_memory_reading_is_stated_only_over_a_growing_memory(own_values):
    """`TRAINED_MEMORY` (P53: no universal trained alignment): stated where the memory grows, not over a fixed one,
    where its aligned and CLT readings agree in exponent. Stating it leaves the exponents: the read's one-step change
    gains the memory's whole derived count over the value's (the aligned reading), as does the init read."""
    growing = _ids_graph(own_values)
    derived = derive_for(growing, ADAM)
    memory = effective_memory(growing.seq, Mono.of(), False, False)
    assert TRAINED_MEMORY in derived.stated
    assert derived.forward["o"] - derived.forward["W_v"] == aligned_gain(memory, "aligned")
    assert derived.delta["o"] - derived.delta["W_v"] == aligned_gain(memory, "aligned")
    assert TRAINED_MEMORY not in derive_for(conformance_graph(), ADAM).stated


# ===== the short convolution ========================================================================================

@pytest.mark.parametrize("taps", [4, 12])     # 12 > T: a window longer than the sequence
def test_short_conv_matches_a_loop_over_taps(taps):
    """The shifted products (exact dtypes) and, under autocast, the grouped conv1d with autocast's output dtype."""
    g = torch.Generator().manual_seed(4)
    x = torch.randn(2, 9, 3, 5, generator=g, dtype=DT)
    w = torch.randn(3, 5, taps, generator=g, dtype=DT)
    want = torch.zeros_like(x)
    for t in range(x.shape[1]):
        for j in range(w.shape[-1]):
            if t - j >= 0:
                want[:, t] += w[..., j] * x[:, t - j]
    assert torch.allclose(short_conv(x, w), want) and torch.allclose(_depthwise_conv1d(x, w), want)
    with pytest.raises(RuntimeError):       # conv1d's dtype check, not a silent promotion
        short_conv(x, w.float())
    with torch.autocast("cpu", dtype=torch.bfloat16):      # CPU autocast runs conv1d in bfloat16
        cast = short_conv(x.float(), w.float())
    assert cast.dtype == torch.bfloat16 and torch.allclose(cast.double(), want, rtol=0.05, atol=0.05)


def test_short_conv_gradients_are_the_transposed_window_sums():
    """The input gradient is the window sum of the next K output gradients (claims.SHORTCONV_WINDOW's backward
    reading), the taps' gradient sums g_t x_{t-j} over positions."""
    g = torch.Generator().manual_seed(5)
    T, C, K = 8, 3, 4
    x = torch.randn(1, T, C, generator=g, dtype=DT, requires_grad=True)
    w = torch.randn(C, K, generator=g, dtype=DT, requires_grad=True)
    gy = torch.randn(1, T, C, generator=g, dtype=DT)
    (short_conv(x, w) * gy).sum().backward()
    dx = torch.zeros(T, C, dtype=DT)
    dw = torch.zeros(C, K, dtype=DT)
    for t in range(T):
        for j in range(K):
            if t + j < T:
                dx[t] += w[:, j].detach() * gy[0, t + j]
            if t - j >= 0:
                dw[:, j] += gy[0, t] * x[0, t - j].detach()
    assert torch.allclose(x.grad[0], dx) and torch.allclose(w.grad, dw)


def test_shortconv_rules_pass_the_input_scale():
    g = Graph()
    d, kernel = g.dim("d", width=1), g.dim("kernel")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    g.loss(g.linear(g.act(g.shortconv(h, kernel, "conv"), "silu"), g.dim("out"), "W_out"))
    d_ = derive_for(g, ADAM)
    r = parameterize(d_, ADAM)
    assert d_.issues == [] and d_.forward["conv"] == Mono()
    assert (r["conv"].init_std, r["conv"].lr) == (Mono(), Mono())      # a vector: Theta(1) init and lr
    assert g.params["conv"].shape == (d, kernel) and not g.params["conv"].is_matrix


# ===== the decay gate ===============================================================================================

def test_bounded_decay_range_slope_and_numpy_twin():
    x = torch.linspace(-30, 30, 2001, dtype=DT, requires_grad=True)
    y = bounded_decay(x)
    (dy,) = torch.autograd.grad(y.sum(), x)
    assert (y >= math.exp(DECAY_LOG_FLOOR) - 1e-12).all() and (y <= 1).all()
    assert dy.abs().max() <= abs(DECAY_LOG_FLOOR) / 4 + 1e-12          # claims.BOUNDED_DECAY_FORWARD
    a = ACTIVATIONS["bounded_decay"]
    assert torch.allclose(torch.as_tensor(a.numpy(x.detach().numpy())), y.detach())
    assert a.forward_claim == "BOUNDED_DECAY_FORWARD" and not a.zero_at_zero


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_bounded_decay_capped_branch_has_zero_gradient(dtype):
    x = torch.tensor(-20.0, dtype=dtype, requires_grad=True)
    bounded_decay(x).backward()
    assert x.grad == 0


# ===== the frontend: a Kimi Delta Attention block ===================================================================

class KDA(nn.Module):
    """Kimi Delta Attention (Kimi K3 Eq. 1-6): short-conv + SiLU projections, L2-normalised q / k, a sigmoid write
    strength, a low-rank bounded per-channel decay with a per-head bias and scale, the delta-rule scan, a head-wise
    RMSNorm and a sigmoid output gate."""

    def __init__(self, d, heads, dk, rank, kernel=4):
        super().__init__()
        self.heads, self.dk = heads, dk
        inner = heads * dk
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(d, inner, bias=False) for _ in range(3))
        self.q_conv, self.k_conv, self.v_conv = (nn.Parameter(torch.randn(inner, kernel) / kernel ** 0.5)
                                                 for _ in range(3))
        self.b_proj = nn.Linear(d, heads, bias=False)
        self.f_down, self.f_up = nn.Linear(d, rank, bias=False), nn.Linear(rank, inner, bias=False)
        self.f_bias = nn.Parameter(torch.randn(heads, dk))
        self.A = nn.Parameter(torch.ones(heads, 1))                  # e^A at A = 0
        self.g_proj = nn.Linear(d, inner, bias=False)
        self.o_proj = nn.Linear(inner, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        shape = (B, T, self.heads, self.dk)
        q = F.normalize(F.silu(short_conv(self.q_proj(x), self.q_conv)).view(shape), dim=-1)
        k = F.normalize(F.silu(short_conv(self.k_proj(x), self.k_conv)).view(shape), dim=-1)
        v = F.silu(short_conv(self.v_proj(x), self.v_conv)).view(shape)
        beta = torch.sigmoid(self.b_proj(x))
        decay = bounded_decay((self.f_up(self.f_down(x)).view(shape) + self.f_bias) * self.A)
        o = F.rms_norm(delta_rule(q, k, v, decay, beta), (self.dk,))
        gate = torch.sigmoid(self.g_proj(x)).view(shape)
        return self.o_proj((gate * o).reshape(B, T, self.heads * self.dk))


class KDABlock(nn.Module):
    def __init__(self, d, heads, dk, rank):
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.mix = KDA(d, heads, dk, rank)
        self.up, self.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        x = x + self.mix(self.norm1(x))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class KDAModel(nn.Module):
    def __init__(self, width, depth=1, vocab=64, dk=8, rank=8):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.h = nn.ModuleList(KDABlock(width, width // dk, dk, rank) for _ in range(depth))
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.h:
            x = block(x)
        return self.head(self.norm(x))


TOKENS = lambda m: (torch.randint(0, 64, (2, 8)),)  # noqa: E731


@pytest.fixture(scope="module")
def kda_traced():
    return trace(lambda width, depth: KDAModel(width, depth), TOKENS, None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)})


def test_kda_traces_to_the_recurrence_primitives(kda_traced):
    kinds = [op.kind for op in kda_traced.graph.ops]
    assert kinds.count("delta_rule") == 1 and kinds.count("shortconv") == 3
    assert kda_traced.stacks == {"h": "depth"}
    (op,) = [op for op in kda_traced.graph.ops if op.kind == "delta_rule"]
    assert op.attrs["slots"] == ("q", "k", "v", "beta", "decay") and op.attrs["erase"]
    assert {o.attrs["fn"] for o in kda_traced.graph.ops if o.kind == "act"} >= {"silu", "sigmoid", "bounded_decay"}


@pytest.mark.parametrize("opt", [ADAM, MUON, HYPERP], ids=lambda o: o.name)
def test_kda_block_derives(kda_traced, opt):
    """The KDA block derives with no issue; its projections get softmax attention's rules (hidden matrices, the output
    projection with CompleteP's 1/L), the short-conv taps, decay bias and scale are vectors, the decay's low-rank
    down-projection (fixed rank) is readout-like and its up-projection input-like."""
    d = derive_for(kda_traced.graph, opt)
    r = parameterize(d, opt)
    assert d.issues == [] and d.lazy() == {}
    L = Mono.of(depth=1)
    for name in ("q_proj", "k_proj", "v_proj", "b_proj", "g_proj"):
        assert r[f"h.0.mix.{name}.weight"].init_std == n("-1/2"), name
    assert r["h.0.mix.o_proj.weight"].init_std == n("-1/2") - L
    assert r["h.0.mix.f_down.weight"].init_std == n(-1) and r["h.0.mix.f_up.weight"].init_std == Mono()
    for name in ("q_conv", "k_conv", "v_conv", "f_bias", "A"):
        assert r[f"h.0.mix.{name}"].init_std == Mono(), name
    if opt is ADAM:
        for name in ("q_proj", "k_proj", "v_proj", "b_proj", "g_proj"):
            assert r[f"h.0.mix.{name}.weight"].lr == n(-1), name
        assert r["h.0.mix.q_conv"].lr == Mono()


def test_frontend_refuses_a_short_conv_weight_that_is_not_a_parameter():
    class Bad(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed, self.head = nn.Embedding(64, width), nn.Linear(width, 64)
            self.register_buffer("taps", torch.randn(width, 4))

        def forward(self, idx):
            return self.head(short_conv(self.embed(idx), self.taps))

    with pytest.raises(FrontendError, match="parameter"):
        trace(Bad, TOKENS, (32, 64), {"idx": "BT"})


@pytest.mark.parametrize("primitive", ["shortconv", "delta_rule"])
def test_init_rms_prediction_needs_the_sequence_length(primitive):
    """No silent T = 1 for a missing extent: the prediction raises (a TypeError from the position range)."""
    if primitive == "shortconv":
        g = Graph()
        h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
        g.loss(g.linear(g.shortconv(h, g.dim("kernel"), "conv"), g.dim("out"), "W_out"))
        sizes = {"in": 4, "d": 4, "kernel": 3, "out": 4}
    else:
        g = _sequence_graph(None, True)
        sizes = {"in": 4, "d": 4, "heads": 2, "dk": 4, "dv": 4, "hv": 8, "out": 4}
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(sizes, {"width": 1.0}, {}))
    op = next(op for op in g.ops if op.kind == primitive)
    gates = {"k": (0.5, 0.0), "beta": (0.5, 1.0), "decay": (0.5, 1.0)}     # a unit key; constant gates
    xs = [gates.get(slot, (1.0, 0.0)) for slot in op.attrs.get("slots", ("x",))]
    assert of(op).predict(op, xs, replace(model.ctx, seq_len=4))[0] > 0
    with pytest.raises(TypeError):
        of(op).predict(op, xs, replace(model.ctx, seq_len=None))


def _delta_op(erase, dk, T):
    g = _sequence_graph(None, erase)
    d = derive_for(g, ADAM)
    sizes = {"in": 4, "d": 4, "heads": 1, "dk": dk, "dv": 4, "hv": 4, "out": 4}
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(sizes, {"width": 1.0}, {}))
    return next(op for op in g.ops if op.kind == "delta_rule"), replace(model.ctx, seq_len=T)


def _gate(a, b, shared):
    """(RMS, rho) of a + (b - a) u, u uniform, or with ``shared`` the mean of two uniforms, one shared."""
    mean, var = (a + b) / 2, (b - a) ** 2 / (24 if shared else 12)
    return math.sqrt(mean ** 2 + var), (mean ** 2 + (var / 2 if shared else 0.0)) / (mean ** 2 + var)


def _predicted_and_sampled(erase, lo, hi, l2=True, associated=False, T=6, dk=8, runs=24, N=4000, seed=0):
    """`DeltaRule.predict` from the inputs' law and, per run of N sequences, the output's mean square and mean
    cross-position covariance: queries rho_q-correlated across positions, values and keys independent, a write
    strength and a per-channel decay uniform on [0, 3/2] and [lo, hi], i.i.d. per position unless ``associated`` (half
    the decay's uniform then shared by the positions)."""
    op, ctx = _delta_op(erase, dk, T)
    rho_q, length = 0.4, 0.9
    law = {"q": (1.0, rho_q), "k": (length / math.sqrt(dk), 0.0), "v": (1.0, 0.0), "decay": _gate(lo, hi, associated),
           "beta": _gate(0.0, 1.5, False)}
    predicted = of(op).predict(op, [law[slot] for slot in op.attrs["slots"]], ctx)
    gen = torch.Generator().manual_seed(seed)
    ms, cov = [], []
    for _ in range(runs):
        q = math.sqrt(rho_q) * torch.randn(N, 1, dk, generator=gen, dtype=DT) + math.sqrt(1 - rho_q) * torch.randn(
            N, T, dk, generator=gen, dtype=DT)
        k = torch.randn(N, T, dk, generator=gen, dtype=DT)
        k = length * F.normalize(k, dim=-1) if l2 else length / math.sqrt(dk) * k
        u = torch.rand(N, T, dk, generator=gen, dtype=DT)
        if associated:
            u = (u + torch.rand(N, 1, dk, generator=gen, dtype=DT)) / 2
        o = delta_rule(q, k, torch.randn(N, T, 4, generator=gen, dtype=DT), lo + (hi - lo) * u,
                       1.5 * torch.rand(N, T, generator=gen, dtype=DT), erase=erase)
        gram = torch.einsum("ntv,nuv->tu", o, o) / (N * o.shape[-1])
        ms.append(gram.trace().item() / T)
        cov.append((gram.sum() - gram.trace()).item() / (T * (T - 1)))
    return predicted, ms, cov


def _mean_band(values, comparisons):
    """The mean and its two-sided Student-t half-width at `validate.ERROR_RATE` split over ``comparisons``."""
    x = torch.tensor(values, dtype=DT)
    k = stats.t.ppf(1 - ERROR_RATE / (2 * comparisons), len(x) - 1)
    return x.mean().item(), k * (x.std() / len(x) ** 0.5).item()


# the two-sided level of the Monte-Carlo comparisons of the delta-rule read tests (stated, under their null)
LEVEL = 1e-4


def _gaussian_square_moment_band(runs, variance_bound=1.0, comparisons=1):
    """Two-sided finite-sample mean band, Bonferroni level LEVEL, for independent nonnegative X with
    E[X^p] <= variance_bound^p (2p-1)!!. Applies to squared centred Gaussian mixtures with conditional variance
    <= variance_bound, and squared convex subaverages of |N(0, variance_bound)| (Jensen).

    For p >= 2, (2p-1)!! <= p! 2^(p-1), by induction. Thus for |lambda| < 1/(2 variance_bound),
    log E exp(lambda (X-EX)) <= 2 variance_bound^2 lambda^2 / (1-2 variance_bound |lambda|).
    Chernoff on the independent sum gives each tail <= exp(-t) at the width below. No fitted or asymptotic null.
    """
    t = math.log(2 * comparisons / LEVEL)
    return variance_bound * (math.sqrt(8 * t / runs) + 2 * t / runs)


# the relative error the mean square's band must resolve (stated): below the few-percent misses of a dropped erasure,
# decay or gate-mean term at these laws
POWER_RESOLUTION = 0.01


@pytest.mark.parametrize("erase", [True, False])
@pytest.mark.parametrize("lo, hi", [(0.6, 1.0), (0.8, 1.15)])        # the second: decay RMS ~0.98, a long memory
def test_init_moments_are_exact_under_their_stated_law(erase, lo, hi):
    """Fixed-length keys and gates i.i.d. across positions: the predicted mean square and cross-position covariance
    (rho times it) are the sampled ones within their sampling bands."""
    (rms, rho), ms, cov = _predicted_and_sampled(erase, lo, hi)
    for sampled, predicted, resolution in ((ms, rms ** 2, POWER_RESOLUTION), (cov, rho * rms ** 2, 0.05)):
        mean, band = _mean_band(sampled, 2)
        assert band < resolution * predicted and abs(mean - predicted) < band, (mean, predicted, band)


@pytest.mark.parametrize("erase, l2, associated", [(True, False, False), (False, True, True)])
def test_init_rms_is_a_lower_reading_for_a_fluctuating_key_length_or_an_associated_decay(erase, l2, associated):
    """Gaussian keys under erasure (a larger E||k||^4) and a decay positively associated across positions without
    erasure (a larger E[prod alpha^2]) put the sampled mean square above the prediction, beyond its band."""
    (rms, _), ms, _ = _predicted_and_sampled(erase, 0.6, 1.0, l2=l2, associated=associated)
    mean, band = _mean_band(ms, 1)
    assert mean - band > rms ** 2, (mean, rms ** 2, band)


def test_one_position_correlation_between_sequences_is_the_inputs_product():
    """At T = 1 (step_constants' between-sequence reading) o = beta (q . k) v: two sequences whose inputs share a
    part correlate by the product of the inputs' correlations, sampled within its band."""
    dk, N, runs, shared = 8, 20000, 24, 0.5
    op, ctx = _delta_op(True, dk, 1)
    law = {"q": (1.0, shared), "k": (1.0, shared), "v": (1.0, shared), "decay": _gate(0.6, 1.0, True),
           "beta": _gate(0.0, 1.5, True)}
    rho = of(op).predict(op, [law[slot] for slot in op.attrs["slots"]], ctx)[1]
    gen = torch.Generator().manual_seed(1)

    def pair(*shape):
        common = torch.randn(N, 1, *shape, generator=gen, dtype=DT)
        return math.sqrt(shared) * common + math.sqrt(1 - shared) * torch.randn(N, 2, *shape, generator=gen, dtype=DT)
    ratios = []
    for _ in range(runs):
        beta = 1.5 * (torch.rand(N, 1, generator=gen, dtype=DT) + torch.rand(N, 2, generator=gen, dtype=DT)) / 2
        decay = 0.6 + 0.4 * (torch.rand(N, 1, dk, generator=gen, dtype=DT) + torch.rand(N, 2, dk, generator=gen,
                                                                                         dtype=DT)) / 2
        # the two sequences as two batch rows of one position each
        o = delta_rule(*(x.reshape(2 * N, 1, -1) for x in (pair(dk), pair(dk), pair(4), decay)),
                       beta.reshape(2 * N, 1)).reshape(N, 2, 4)
        ratios.append(((o[:, 0] * o[:, 1]).mean() / (o ** 2).mean()).item())
    mean, band = _mean_band(ratios, 1)
    assert band < 0.05 * rho and abs(mean - rho) < band, (mean, rho, band)


def test_init_moments_refuse_a_law_outside_their_premise():
    """A gate anticorrelated across positions, a gate of rho 0 (a nonnegative i.i.d. gate of mean 0 is 0: unit
    scaling's unit inputs), and a growing state (E[alpha^2] psi > 1, by the decay or by the erasure), refused before the
    geometric sum overflows at T = 4096. One position reads no gate law: a rho-0 gate there is the inputs' product."""
    op, ctx = _delta_op(False, 4, 4096)
    unit_key = (0.5, 0.0)
    for gates, match in (({"beta": (1.0, -0.1), "decay": (0.9, 1.0)}, "rho -0.1"),
                         ({"beta": (1.0, 0.0), "decay": (0.9, 1.0)}, "rho 0"),
                         ({"beta": (1.0, 1.0), "decay": (1.2, 1.0)}, "growing geometrically")):
        xs = [gates.get(slot, unit_key if slot == "k" else (1.0, 0.0)) for slot in op.attrs["slots"]]
        with pytest.raises(DerivationError, match=match):
            of(op).predict(op, xs, ctx)
    erasing, _ = _delta_op(True, 4, 4096)       # psi = 1 - 2 beta k^2 + beta^2 dk k^4 = 1 - 2 + 4 > 1 at beta = 4
    law = {"k": unit_key, "beta": (4.0, 1.0), "decay": (1.0, 1.0)}
    xs = [law.get(slot, (1.0, 0.0)) for slot in erasing.attrs["slots"]]
    with pytest.raises(DerivationError, match="growing geometrically"):
        of(erasing).predict(erasing, xs, ctx)
    law = {"k": (0.5, 0.3), "beta": (1.0, 0.2), "decay": (0.9, 0.0)}    # the decay's rho 0 is read nowhere
    xs = [law.get(slot, (1.0, 0.5)) for slot in op.attrs["slots"]]
    assert of(op).predict(op, xs, replace(ctx, seq_len=1)) == pytest.approx((math.sqrt(4) * 0.5, 0.2 * 0.5 * 0.3 * 0.5))


def _read_mean_squares(erase, T, n, runs, N, gen):
    """Per run of N sequences, the output's mean square over every position: random unit keys, Gaussian q and v, beta
    = 1, no decay. Draw all groups together and execute a batched scan per group."""
    k = torch.randn(runs * N, T, n, generator=gen, dtype=DT)
    k.div_(k.norm(dim=-1, keepdim=True).clamp_min_(1e-12))
    q, v = torch.randn(runs * N, T, n, generator=gen, dtype=DT), torch.randn(runs * N, T, 4, generator=gen, dtype=DT)
    return [delta_rule(qi, ki, vi, erase=erase).square_().mean().item()
            for qi, ki, vi in zip(q.split(N), k.split(N), v.split(N))]


def _exact_mean_square(op, ctx, T, n):
    """`DeltaRule.predict`'s mean square at the inputs of `_read_mean_squares` (exact for them): sum_t sum_(d < t) psi^d
    / T."""
    ctx = replace(ctx, seq_len=T, size=lambda dim, size=ctx.size: n if dim.name == "dk" else size(dim))
    law = {"q": (1.0, 0.0), "k": (n ** -0.5, 0.0), "v": (1.0, 0.0), "beta": (1.0, 1.0), "decay": (1.0, 1.0)}
    return of(op).predict(op, [law[slot] for slot in op.attrs["slots"]], ctx)[0] ** 2


@pytest.mark.parametrize("axis, seq, key, erase, small, N", [
    ("seq", Mono.of(seq=1), Mono(), True, (16, 4), 1000),         # saturates at the erasure horizon
    ("seq", Mono.of(seq=1), Mono(), False, (16, 4), 1000),        # sums every position
    ("width", Mono(), Mono.of(width=1), True, (4, 64), 1000),     # T << dk: the sequence bounds it
    ("width", n(2), n(1), True, (64, 8), 50)],                    # seq = dk^2: the erasure horizon dk bounds it
    ids=["erase-seq", "sum-seq", "erase-dk", "erase-seq-dk^2"])
def test_the_derived_memory_is_the_measured_read_growth(axis, seq, key, erase, small, N):
    """The read's mean square at init is the mean over positions of sum_(d < t) psi^d (`DeltaRule.predict`, exact
    here), measured at (T, dk) ``small`` and grown 4-fold along ``axis`` within the Student-t band, and the measured
    slope is the exact one between them. The derived memory's exponent (`effective_memory`; the builder refuses a
    growing one on an erasing scan, whose change rules miss: `test_a_growing_memory_along_width`) is the exact slope's
    limit along the ray: its gap to it is a first-order correction (1 / T or 1 / dk), shrinking by about the growth
    factor 4 per step, so geometrically; a wrong exponent leaves a gap that does not shrink. The measured slope
    excludes every other reading: fixed, the sequence's, the erasure horizon's."""
    exponent = float(effective_memory(seq, key, False, erase).get(axis))
    step = tuple(4 ** float(m.get(axis)) for m in (seq, key))
    grow = lambda size, k=1: tuple(round(s * f ** k) for s, f in zip(size, step))  # noqa: E731
    op, ctx = _delta_op(erase, 4, 4)
    exact = lambda size: _exact_mean_square(op, ctx, *size)  # noqa: E731
    excluded = ({0.0, float(seq.get(axis))} | ({float(key.get(axis))} if erase else set())) - {exponent}
    comparisons = 2 + 1 + len(excluded)     # the two means, the slope against the exact one, each excluded reading
    gen = torch.Generator().manual_seed(0)
    measured = [_read_mean_squares(erase, *size, 12, N, gen) for size in (small, grow(small))]
    for size, values in zip((small, grow(small)), measured):
        mean, band = _mean_band(values, comparisons)
        assert abs(mean - exact(size)) < band, (size, mean, exact(size), band)
    slope, band = _mean_band([math.log(b / a, 4) for a, b in zip(*measured)], comparisons)
    gaps = [math.log(exact(grow(small, k + 1)) / exact(grow(small, k)), 4) - exponent for k in range(4)]
    assert abs(slope - exponent - gaps[0]) < band, (slope, exponent + gaps[0], band)
    # each gap at most half the last: a correction falling at least as size^-1/2, the geometric midpoint between a
    # first-order one (ratio 4) and a constant gap (ratio 1)
    assert all(abs(b) <= abs(a) / 2 for a, b in zip(gaps, gaps[1:])), gaps
    assert all(abs(slope - other) > band for other in excluded), (slope, exponent, band)


def _weak_bulk_reads(T, n, p, bulk_rate, runs, gen):
    """Squared last-position reads of a unit bulk query when keys sit on p spike axes with probability 1 - b and are
    uniform on the n - p bulk directions with probability b (unit keys, beta = 1, no decay, N(0, 1) values)."""
    bulk = torch.rand(runs, T, 1, generator=gen, dtype=DT) < bulk_rate
    g = F.normalize(torch.randn(runs, T, n - p, generator=gen, dtype=DT), dim=-1)
    spike = F.one_hot(torch.randint(0, p, (runs, T), generator=gen), p).to(DT)
    k = torch.where(bulk, torch.cat([torch.zeros(runs, T, p, dtype=DT), g], -1),
                    torch.cat([spike, torch.zeros(runs, T, n - p, dtype=DT)], -1))
    q = torch.zeros(runs, T, n, dtype=DT)
    q[:, -1, p] = 1
    return delta_rule(q, k, torch.randn(runs, T, 1, generator=gen, dtype=DT))[:, -1, 0].pow(2)


def _batched_reads(sample, runs, batch=5000):
    """Keep memory bounded while increasing the precision of a finite-sample band."""
    return torch.cat([sample(min(batch, runs - start)) for start in range(0, runs, batch)])


def test_trained_keys_may_remember_longer_than_the_isotropic_horizon():
    """Keys on p spike axes, rarely in the bulk (anisotropic): the executed read's mean square is p30 Lemma 12's closed
    form b / N M_T(1 - h b / N) (theta = 1: h = 1), whose horizon N / (h b) = 120 exceeds the random-key dk / h = 16
    (`EFFECTIVE_MEMORY`). So the read variance still grows from T = 64 to 128 by the predicted 1.585 (isotropic keys,
    `DeltaRule.predict`: 1.016, saturated). Conditional on the keys the read is centred Gaussian with variance <= 1
    by the deterministic energy cap. The finite-sample bands cover both means and their ratio simultaneously with
    failure probability <= LEVEL; interval division needs no delta method. The isotropic ratio is excluded."""
    n, p, runs, rate = 16, 4, 160000, 0.1
    lengths = (64, 128)
    bulk = n - p
    ratio = 1 - rate / bulk

    def exact(T):
        return rate / bulk * (1 - ratio ** T) / (1 - ratio)

    op, ctx = _delta_op(True, n, lengths[0])
    law = {"q": (n ** -0.5, 0.0), "k": (n ** -0.5, 0.0), "v": (1.0, 0.0), "beta": (1.0, 1.0), "decay": (1.0, 1.0)}

    def power(length):
        step = replace(ctx, seq_len=length)
        return length * of(op).predict(op, [law[s] for s in op.attrs["slots"]], step)[0] ** 2

    def isotropic(T):                        # the isotropic keys' read variance at T
        return power(T) - power(T - 1)

    gen = torch.Generator().manual_seed(0)
    reads = [_batched_reads(lambda count: _weak_bulk_reads(T, n, p, rate, count, gen), runs) for T in lengths]
    means = [r.mean().item() for r in reads]
    band = _gaussian_square_moment_band(runs, comparisons=len(lengths))
    for T, mean in zip(lengths, means):
        assert abs(mean - exact(T)) < band, (T, mean, exact(T), band)
    assert means[0] > band
    lower = (means[1] - band) / (means[0] + band)
    upper = (means[1] + band) / (means[0] - band)
    assert lower < exact(lengths[1]) / exact(lengths[0]) < upper, (lower, upper)
    assert isotropic(lengths[1]) / isotropic(lengths[0]) < lower, (lower, upper)


def test_the_state_covariance_is_capped_whatever_the_keys():
    """Fixed anisotropic, temporally dependent unit keys, no decay, Gaussian values: the executed read's variance is
    p30 Theorem 8's (beta r nu)^2 / h (|q|^2 - |P^T q|^2), P the product of the key erasures, below the cap
    (beta r nu)^2 / h |q|^2. With keys fixed and Gaussian values resampled, (runs - 1) sample_var / exact is exactly
    chi-square(runs - 1); its equal-tail quantiles give a finite-sample test at level LEVEL."""
    n, T, runs, theta, r, nu = 12, 40, 50000, 0.6, 1.3, 0.8
    beta, h = theta / r ** 2, theta * (2 - theta)
    gen = torch.Generator().manual_seed(1)
    spike = torch.zeros(n, dtype=DT)
    spike[0] = 1
    z = torch.randn(n, generator=gen, dtype=DT)
    keys = []
    for _ in range(T):
        z = 0.8 * z + 0.6 * torch.randn(n, generator=gen, dtype=DT)
        keys.append(F.normalize(3 * spike * torch.sign(torch.randn((), generator=gen, dtype=DT)) + 0.3 * z, dim=0))
    q = 1.7 * torch.randn(n, generator=gen, dtype=DT)
    transport = torch.eye(n, dtype=DT)
    for u in keys:
        transport = (torch.eye(n, dtype=DT) - theta * torch.outer(u, u)) @ transport
    cap = (beta * r * nu) ** 2 / h * (q @ q)
    exact = cap - (beta * r * nu) ** 2 / h * (transport.T @ q).pow(2).sum()
    k = (r * torch.stack(keys)).unsqueeze(1)
    values = nu * torch.randn(runs, T, 1, 1, generator=gen, dtype=DT)

    def last_read(v):
        count = len(v)
        queries = torch.zeros(count, T, 1, n, dtype=DT)
        queries[:, -1, 0] = q
        out = delta_rule(queries, k.expand(count, -1, -1, -1), v, beta=torch.full((count, T, 1), beta, dtype=DT))
        return out[:, -1, 0, 0].clone()

    out = torch.cat([last_read(v) for v in values.split(5000)])
    statistic = (runs - 1) * out.var().item() / exact.item()
    lower, upper = stats.chi2.ppf([LEVEL / 2, 1 - LEVEL / 2], df=runs - 1)
    assert lower < statistic < upper, (statistic, lower, upper)
    assert exact < cap


def test_keys_that_read_the_values_can_exceed_the_state_cap():
    """The cap needs values independent of the keys: scalar q = 1, beta = 1/2, N(0, 1) values and k = sign(v) give
    S_t = S_(t-1) / 2 + |v_t| / 2, whose read's mean square tends to (1 + 4 / pi) / 3 ~ 0.758, above the cap
    b^2 c ||q||^2 / h = 1/3 (b = 1/2, c = 1, h = 3/4) of `claims.DELTA_RULE_STATE_CAP`. The read is a convex
    subaverage of absolute Gaussians, so Jensen supplies the moment bound for the finite-sample LEVEL band."""
    runs, T, b = 1000000, 40, 0.5
    gen = torch.Generator().manual_seed(2)

    def sample(count):
        v = torch.randn(count, T, 1, generator=gen, dtype=DT)
        return delta_rule(torch.ones_like(v), torch.sign(v), v,
                          beta=torch.full((count, T), b, dtype=DT))[:, -1, 0].pow(2)

    reads = _batched_reads(sample, runs)
    exact = (1 - 2 / math.pi) * (1 - (1 - b) ** (2 * T)) / 3 + 2 / math.pi * (1 - (1 - b) ** T) ** 2
    band = _gaussian_square_moment_band(runs)
    mean = reads.mean().item()
    assert abs(mean - exact) < band, (mean, exact, band)
    assert mean - band > b ** 2 / (b * (2 - b))


@pytest.mark.parametrize("T", [1, 8])
def test_biased_independent_values_do_not_satisfy_the_exported_state_cap(T):
    """Independent N(1, 1) values violate L^2 orthogonality. Two-node Gaussian quadrature per position integrates
    the squared linear scan exactly: no Monte-Carlo band. At T=1 the variance-based cap fails (1/2 > 1/3);
    by T=8 even substituting second moment 2 into the cap fails. The limit is 4/3.
    """
    g = Graph()
    shifted = g.offset(g.input("Z", g.dim("scalar"), encoding="dense"), "v", value=1)
    z = torch.tensor(list(product((-1.0, 1.0), repeat=T)), dtype=DT).reshape(-1, T, 1)
    v = of(shifted.producer).run(shifted.producer, [z], None, None)
    q = torch.ones_like(v)
    beta = torch.full(v.shape[:2], 0.5, dtype=DT)
    out = delta_rule(q, q, v, beta=beta)[:, -1, 0]
    centred = delta_rule(q, q, z, beta=beta)[:, -1, 0]
    variance = (1 - Fraction(1, 4) ** T) / 3
    mean = 1 - Fraction(1, 2) ** T
    assert centred.square().mean().item() == float(variance)
    assert out.square().mean().item() == float(variance + mean ** 2)
    assert v[:, 0, 0].mean().item() == 1
    assert v[:, 0, 0].var(unbiased=False).item() == 1
    assert out.square().mean().item() > 1 / 3
    if T > 1:
        assert (v[:, 0, 0] * v[:, 1, 0]).mean().item() == 1
        assert out.square().mean().item() > 2 / 3


def _premise_graph(key: str = "l2", beta=None, key_map=lambda g, k: k, stream: str | None = None):
    """An erasing scan whose write strength is ``beta`` of a sigmoid (None: none) and whose key is ``key_map`` of a
    ``key`` norm (or a raw linear map) over dk; ``stream``: the key or beta is a stream start ("stream key", "stream
    beta": the scan's read written back into it, as `GraphModel` feeds a block's output to the next block), or the key
    a depth stack's entry ("stacked key")."""
    g = Graph(seq=Mono())
    heads, dk, dv = g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_x"), "h")
    k = g.linear(h, (heads, dk), "W_k")
    if key != "raw":
        k = g.norm(k, "k", gain=key == "l2 gain", over=(dk,), kind="rms" if key == "rms" else "l2")
    k = key_map(g, k)
    gate = None if beta is None else beta(g, g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta"))
    if stream == "stream key":
        k = g.stream(k, "ks", Mono.of(depth=1))
    elif stream == "stream beta":
        gate = g.stream(gate, "bs", Mono.of(depth=1))
    elif stream == "stacked key":
        k = g.depth_stack(k, "kst", Mono.of(depth=1))
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, gate, "o")
    read = g.reshape(o, (g.dim("hv", width=1),), "merge")
    if stream in ("stream key", "stream beta"):
        written = k if stream == "stream key" else gate
        read = g.residual(written, g.linear(read, written.dims, "W_w"), "r", scale=ONE)
        read = g.reshape(read, (g.dim("hw", width=1),), "flat") if stream == "stream key" else read
    g.loss(g.linear(read, g.dim("out"), "W_out"))
    return g, o.producer


def _times(c: float, name: str):
    return lambda g, x: g.scale(x, ONE, name, base_factor=c)


PREMISE = "erasure within its contraction"
SIGMOID = lambda g, b: b      # noqa: E731
PREMISE_CASES = {
    "no write strength": ({}, True),
    "detached key": (dict(key_map=lambda g, k: g.stop_gradient(k, "kc")), True),
    "aliased key": (dict(key_map=lambda g, k: g.reshape(k, k.dims, "alias")), True),
    "identity-act key": (dict(key_map=lambda g, k: g.act(k, "identity", "kid")), True),
    "sigmoid": (dict(beta=SIGMOID), True), "1.2 sigmoid": (dict(beta=_times(1.2, "b2")), False),
    "shifted-mean sigmoid": (dict(beta=lambda g, b: g.act(g.bias(b.producer.inputs[0], "bb", zero_init=False),
                                                         "sigmoid", "bs")), True),
    "2.5 sigmoid": (dict(beta=_times(2.5, "b2")), False),
    "softplus": (dict(beta=lambda g, b: g.act(b.producer.inputs[0], "softplus", "sp")), False),
    "sigmoid then identity act": (dict(beta=lambda g, b: g.act(b, "identity", "bid")), True),
    "sigmoid + sigmoid": (dict(beta=lambda g, b: g.add(b, b, "bb")), False),
    "raw": (dict(beta=lambda g, b: b.producer.inputs[0]), False),
    "gained key": (dict(key="l2 gain"), False), "rms key": (dict(key="rms"), False),
    "raw key": (dict(key="raw"), False), "doubled key": (dict(key_map=_times(2.0, "k2")), False),
    "key + key": (dict(key_map=lambda g, k: g.add(k, k, "kk")), False),
    "stream key": (dict(stream="stream key"), False), "stacked key": (dict(stream="stacked key"), False),
    "stream beta": (dict(beta=SIGMOID, stream="stream beta"), False),
}


@pytest.mark.parametrize("case", PREMISE_CASES)
def test_the_erasure_contraction_premise_is_derived_or_stated(case):
    """claims.DELTA_RULE_CONTRACTION needs 0 <= beta and beta ||k||^2 <= 2 at every step: derived (`Decided`) for a
    unit-L2 key through exact maps that are not stream starts (a stream's value is its input plus the blocks' writes)
    and a write strength a rule bounds in [0, 2] along held values, or none; else stated."""
    kwargs, derived = PREMISE_CASES[case]
    _, op = _premise_graph(**kwargs)
    primitive = of(op)
    assert (PREMISE in [s.name for s in primitive.stated(op)]) is not derived
    assert [d.name for d in primitive.decided(op)] == ([PREMISE] if derived else [])


@pytest.mark.parametrize("c, grows", [(2.5, True), (2.0, False)])
def test_a_write_strength_past_two_breaks_the_contraction_through_the_shipped_ops(c, grows):
    """Negative control: c sigmoid(z) at a saturating z with a unit key through the shipped act, l2 norm and scan: the
    state along k is multiplied by 1 - c beta each step, so it grows geometrically for c = 2.5 and stays bounded at the
    premise's edge c = 2; the engine states the premise for both."""
    from tensor_engine import torch_ops
    T, dk = 40, 4
    raw = torch.randn(1, 1, 1, dk, dtype=DT).expand(1, T, 1, dk)
    k = torch_ops.norm(raw, (-1,), kind="l2")
    beta = c * torch_ops.act(torch.full((1, T, 1), 30.0, dtype=DT), "sigmoid")
    v = torch.ones(1, T, 1, 1, dtype=DT)
    read = delta_rule(k, k, v, beta=beta)[0, :, 0, 0].abs()
    assert bool(read[-1] > 1e6) is grows and bool(read.max() <= c + 1e-9) is not grows
    _, op = _premise_graph(beta=_times(c, "b2"))
    assert PREMISE in [s.name for s in of(op).stated(op)]
