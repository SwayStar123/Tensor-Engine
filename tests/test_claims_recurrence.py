"""Area Recurrence: the claims in tensor_engine/claims/recurrence.py (the gated delta rule, the short convolution, the
bounded decay gate).

(a) the claims' exponent readings (and how the erasure paths relate to the write paths);
(b) the rules compute from the claims: patch a claim, the delta_rule / shortconv / act rules change;
(c) the identities numerically (exact for the deterministic ones, Monte Carlo for the moments);
(d) the Lean templates fill and render.
"""
from tensor_engine.objectives import CROSS_ENTROPY
import math
import random
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Mono, derive_for, parameterize, rules
from tensor_engine import torch_ops
from tensor_engine import claims as claim_registry
from tensor_engine.claims.recurrence import (AREA, BOUNDED_DECAY_FORWARD, CLAIMS, DELTA_RULE_BACKWARD_BETA,
                                             DELTA_RULE_BACKWARD_DECAY, DELTA_RULE_BACKWARD_KEY,
                                             DELTA_RULE_BACKWARD_QUERY, DELTA_RULE_BACKWARD_VALUE,
                                             DELTA_RULE_CONTRACTION, DELTA_RULE_READOUT_MOMENT,
                                             DELTA_RULE_STATE_BOUND, DELTA_RULE_UNROLL, SHORTCONV_WINDOW)
from tensor_engine.torch_ops import delta_rule
from tests import bands
from tests.patching import patch_claim

F = Fraction
DT = torch.float64
W = lambda p: Mono.of(width=F(p))  # noqa: E731


# ---------------------------------------------------------------- (a) exponent readings

def test_area_and_claim_names():
    assert AREA == "Recurrence"
    assert [c.name for c in CLAIMS] == [
        "delta_rule_unroll", "delta_rule_contraction", "delta_rule_state_bound", "delta_rule_readout_moment",
        "delta_rule_shared_projection", "delta_rule_self_read", "delta_rule_backward_query", "delta_rule_backward_value",
        "delta_rule_backward_key", "delta_rule_backward_beta", "delta_rule_backward_decay", "delta_rule_decay_weights",
        "delta_rule_state_cap", "shortconv_window",
        "bounded_decay_forward"]


def test_forward_reading_is_a_contraction_then_a_sum_over_the_memory():
    b, q, k, v, gk, gm = (W(x) for x in ("0", "-1/2", "-1/2", "0", "1/2", "1/3"))
    assert DELTA_RULE_UNROLL.exponent(beta=b, q=q, k=k, v=v, key_sum=gk, memory_sum=gm) == [b + q + k + v + gk + gm]


def test_contraction_reads_beta_times_the_squared_key_norm():
    # L2-normalised keys (entries dk^-1/2) and a Theta(1) beta: beta ||k||^2 = Theta(1)
    assert DELTA_RULE_CONTRACTION.exponent(beta=Mono(), k=W("-1/2"), size=W(1)) == [Mono()]
    assert DELTA_RULE_CONTRACTION.exponent(beta=Mono(), k=Mono(), size=W(1)) == [W(1)]      # raw keys: dk


def test_readout_moment_is_aligned_or_clt():
    t, w, x = Mono.of(seq=1), W("-1/2"), Mono()
    assert DELTA_RULE_READOUT_MOMENT.exponent(size=t, weight=w, value=x) == [t + w + x, t / 2 + w + x]
    assert DELTA_RULE_STATE_BOUND.exponent(memory=t, write=w) == [t + w]
    assert SHORTCONV_WINDOW.exponent(sigma=w, taps=Mono(), x=x) == [w, w]                  # fixed K: one reading


def test_erasure_paths_are_the_write_paths_times_beta_k_squared():
    """The key's and beta's erasure path = write path + (beta + 2 k + key_sum + memory_sum): beta ||k||^2 read with the
    key-channel sum, summed over the memory once more; the decay's (same step) without the memory sum."""
    inputs = dict(beta=Mono.of(a=1), q=Mono.of(b=1), k=Mono.of(c=1), v=Mono.of(d=1), g=Mono.of(e=1),
                  key_sum=Mono.of(f=1), value_sum=Mono.of(h=1), memory_sum=Mono.of(m=1), channel_sum=Mono.of(z=1))
    erase = inputs["beta"] + inputs["k"] * 2 + inputs["key_sum"]
    for claim in (DELTA_RULE_BACKWARD_KEY, DELTA_RULE_BACKWARD_BETA):
        write, erasure = claim.exponent(**inputs)
        assert erasure - write == erase + inputs["memory_sum"], claim.name
    write, erasure = DELTA_RULE_BACKWARD_DECAY.exponent(**inputs)
    assert erasure - write == erase
    # query and value gradients: the read with the gradient in place of q (resp. v), the sum over the other side
    (dq,) = DELTA_RULE_BACKWARD_QUERY.exponent(**inputs)
    (dv,) = DELTA_RULE_BACKWARD_VALUE.exponent(**inputs)
    assert dq == inputs["beta"] + inputs["k"] + inputs["v"] + inputs["g"] + inputs["value_sum"] + inputs["memory_sum"]
    assert dv == inputs["beta"] + inputs["q"] + inputs["k"] + inputs["g"] + inputs["key_sum"] + inputs["memory_sum"]


# ---------------------------------------------------------------- (b) the rules compute from the claims

def _with_terms(claim, terms):
    return replace(claim, terms=terms)


def _graph(memory=None, l2=True, erase=True, beta=True):
    g = Graph(seq=Mono.of(seq=1))
    d, heads, dk, dv, hv = g.dim("d", width=1), g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1), \
        g.dim("hv", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "h")
    q, k = g.linear(h, (heads, dk), "W_q"), g.linear(h, (heads, dk), "W_k")
    if l2:
        q, k = (g.norm(t, f"{t.name}_l2", gain=False, over=(dk,), kind="l2") for t in (q, k))
    v = g.linear(h, (heads, dv), "W_v")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta") if beta else None
    decay = g.act(g.linear(h, (heads, dk), "W_decay"), "bounded_decay", "decay")
    o = g.delta_rule(q, k, v, decay, beta, "o", memory=memory, erase=erase)
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def test_a_named_inputs_readings_sit_on_its_rows():
    """Roles naming inputs by slot (``in_k:``, ``dx_beta``) or behind a variant (``bounded_decay: dx0``) place a
    reading on that input's gradient row, and on the change row only where each change it reads is live (the data
    input's is not); an entry naming an absent slot is not the op's and sits on no row, while a planted mistag (a
    positional operand or a gradient head naming no input) raises; every charged reading reaches the key projection's
    rule."""
    from tensor_engine.claims.attainment import operand_names
    from tensor_engine.solve import _entry_rows, _init_structure
    g = _graph()
    d = derive_for(g, ADAM)
    op = next(o for o in g.ops if o.kind == "delta_rule")
    decay, embed = (next(o for o in g.ops if o.output.name == name) for name in ("decay", "W_in"))
    names = operand_names(op)
    k, beta = (op.inputs[names.index(slot)] for slot in ("_k", "_beta"))
    assert _entry_rows(d, ("delta_rule", "backward", "", 0, "in_k: g+gain+x_q+x_v"), op) == [("grad", k.name)]
    assert d.delta[beta.name] is not None
    assert _entry_rows(d, ("delta_rule", "delta", "", 0, "dx_beta+2*gain-x_beta"), op) == [("delta", "o")]
    assert _entry_rows(d, ("act", "delta", "", 0, "bounded_decay: dx0"), decay) == [("delta", "decay")]
    assert _entry_rows(d, ("linear", "delta", "", 0, "dx0"), embed) == []
    for direction, role in (("backward", "dev_k: g+x_k"), ("backward", "in_k: g+x9"), ("delta", "dx_k+x7")):
        with pytest.raises(ValueError, match="lacks"):
            _entry_rows(d, ("delta_rule", direction, "", 0, role), op)
    with pytest.raises(ValueError, match="lacks"):     # a positional operand past a slotless op's inputs
        _entry_rows(d, ("linear", "delta", "", 0, "dx5"), embed)
    no_beta_graph = _graph(beta=False)
    no_beta = next(o for o in no_beta_graph.ops if o.kind == "delta_rule")
    no_beta_d = derive_for(no_beta_graph, ADAM)
    for direction, role in (("backward", "in_beta: g+x_k"), ("delta", "dx_beta+gain"), ("delta", "dx_k+x_beta")):
        assert _entry_rows(no_beta_d, ("delta_rule", direction, "", 0, role), no_beta) == [], role
    charged = _init_structure(g, {name for name, s in d.scales.items() if s.sigma is None}, d.assumptions).charged()
    assert charged and set(charged) <= set(parameterize(d, ADAM)["W_k"].assumes)


def test_every_slot_a_table_role_names_is_one_a_full_op_has():
    """A slot name in a positivity role (``x_k``, ``dx_beta``, ``dev_k``, ``in_k:``) is one the kind's op with every
    optional slot present has (`attainment.input_names`): `solve._entry_rows` reads any other slot name as absent, so
    a misspelt one would sit on no row."""
    import re
    from tensor_engine.claims import positivity
    from tensor_engine.claims.attainment import input_names
    mixed = Graph()
    n = mixed.dim("n", width=1)
    mix = mixed.mix(mixed.input("w", (n,), encoding="dense"), mixed.input("x", (n, mixed.dim("m", width=1)),
                                                                          encoding="dense"), n, "y").producer
    full = {"delta_rule": next(o for o in _graph().ops if o.kind == "delta_rule"), "mix": mix}
    named = {(key[0], name) for key in {*positivity.ATTAINS, *positivity.READINGS}
             for name in re.findall(r"(?<![A-Za-z])(?:dx|dev|x|in)(_[a-z]+)", key[4])}
    assert {kind for kind, _ in named} == set(full), named
    for kind, name in named:
        assert name in input_names(full[kind]), (kind, name)


class _Ctx:
    assumptions = Assumptions()
    channel = "shared"

    def factor(self, op):
        return Mono()

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def issue(self, message):
        pass

    def emit(self, *args):
        pass


def _op(g, kind):
    (op,) = [op for op in g.ops if op.kind == kind]
    return op


def test_memory_sum_reads_the_readout_claim(monkeypatch):
    op = _op(_graph(memory=Mono.of(seq=1), erase=False), "delta_rule")
    xs = [W("-1/2"), W("-1/2"), Mono(), Mono(), Mono()]
    (before,) = rules.forward(op, xs, None, _Ctx())
    third = _with_terms(DELTA_RULE_READOUT_MOMENT, (DELTA_RULE_READOUT_MOMENT.terms[0],
                                                     (("size", F(1, 3)), ("weight", F(1)), ("value", F(1)))))
    patch_claim(monkeypatch, rules, "DELTA_RULE_READOUT_MOMENT", third)
    (after,) = rules.forward(op, xs, None, _Ctx())
    assert before - after == Mono.of(seq=F(1, 2) - F(1, 3))


def test_decay_horizon_reads_the_decay_weights_claim():
    """The decay horizon is read from the claim (logged); its value ONE does not depend on the claim's coefficient."""
    from tensor_engine.claims.core import claims_used
    from tensor_engine.defn import chain
    seq = Mono.of(seq=1)
    with claims_used() as read:
        assert chain.memory(seq, [chain.Gate], Mono()) == Mono()
    assert read == [claim_registry.DELTA_RULE_DECAY_WEIGHTS]
    with claims_used() as read:
        assert chain.memory(seq, [], Mono()) == seq
    assert read == []


def test_erasure_horizon_reads_the_state_cap_claim(monkeypatch):
    """The erasure horizon is the state cap's energy horizon dk / h: halving the claim's key coefficient halves it."""
    from tensor_engine.claims.core import claims_used
    from tensor_engine.exponents import mono_min
    from tensor_engine.defn import chain
    seq, key = Mono.of(seq=1), Mono.of(width=1)
    with claims_used() as read:
        assert chain.memory(seq, [chain.Erase], key) == mono_min([seq, key])
    assert read == [claim_registry.DELTA_RULE_STATE_CAP]
    monkeypatch.setattr(claim_registry, "DELTA_RULE_STATE_CAP",
                        replace(claim_registry.DELTA_RULE_STATE_CAP, terms=((("key", F(1, 2)),),)))
    assert chain.memory(seq, [chain.Erase], key) == mono_min([seq, Mono.of(width=F(1, 2))])


def test_chain_memory_reads_split_factor_kinds_and_refuses_others():
    """A split chain's factors are read by kind (a gate's gap Theta(1), not an erasure's horizon); anything else (a
    factor instance, an unknown kind) and a shrinking count are refused, never credited a horizon."""
    from tensor_engine.defn import chain, term
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE
    seq, key = Mono.of(seq=1), Mono.of(width=1)
    d = term.feature(Graph().dim("d", width=1))
    labels, state = (term.B, term.P, d), (term.B, d)
    gate, x = term.Input(labels, 0), term.Input(labels, 1)
    rec = term.recurrence((gate, x), state, labels, ONE,
                          lambda s, a, xi: (term.co("add", term.co("mul", a, s), xi),) * 2, "gated")
    parts = chain.split(rec)
    assert [type(f) for f in parts.factors] == [chain.Gate]
    assert chain.memory(seq, [type(f) for f in parts.factors], key) == ONE
    for kinds in (parts.factors, [object]):
        with pytest.raises(DerivationError, match="not a chain factor kind"):
            chain.memory(seq, kinds, key)
    with pytest.raises(DerivationError, match="shrinking count"):
        chain.memory(Mono.of(seq=-1), [], key)


def test_a_recurrence_without_a_position_is_refused_not_lowered_as_a_prefix_sum():
    """`chain.prefix_sum` needs the position it sums along: a position-free add-chain is refused by the reader."""
    from tensor_engine.defn import chain, rules as defn_rules, term
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE
    labels = (term.B, term.feature(Graph().dim("d", width=1)))
    state, at = term.Slot(labels), term.Slot(labels)
    total = term.co("add", state, at)
    rec = term.Rec(labels, (term.Input(labels, 0),), state, (at,), total, total, ONE, "unplaced")
    assert not chain.prefix_sum(rec)
    with pytest.raises(DerivationError, match="transition bound"):
        defn_rules.read(rec)


def test_forward_reads_the_unroll_claim(monkeypatch):
    op = _op(_graph(), "delta_rule")
    xs = [W("-1/2"), W("-1/2"), Mono(), Mono(), Mono()]
    doubled = _with_terms(DELTA_RULE_UNROLL, (tuple((name, c * 2 if name == "v" else c)
                                                    for name, c in DELTA_RULE_UNROLL.terms[0]),))
    (before,) = rules.forward(op, [*xs[:2], W(1), *xs[3:]], None, _Ctx())
    patch_claim(monkeypatch, rules, "DELTA_RULE_UNROLL", doubled)
    (after,) = rules.forward(op, [*xs[:2], W(1), *xs[3:]], None, _Ctx())
    assert after - before == W(1)


def test_stability_requirement_reads_the_contraction_claim(monkeypatch):
    """With raw keys the engine sizes them by beta ||k||^2 = O(1) (W_k init n^-1); with the requirement read as
    beta ||k||^2 / sqrt(dk) the keys may grow to dk^-1/4 (init n^-3/4), and without the key the requirement leaves the
    key projection at its usual init."""
    assert parameterize(derive_for(_graph(l2=False), ADAM), ADAM)["W_k"].init_std == W(-1)
    half = _with_terms(DELTA_RULE_CONTRACTION, ((("beta", F(1)), ("k", F(2)), ("size", F(1, 2))),))
    patch_claim(monkeypatch, rules, "DELTA_RULE_CONTRACTION", half)
    assert parameterize(derive_for(_graph(l2=False), ADAM), ADAM)["W_k"].init_std == W("-3/4")
    patch_claim(monkeypatch, rules, "DELTA_RULE_CONTRACTION", _with_terms(DELTA_RULE_CONTRACTION, ((("beta", F(1)),),)))
    assert parameterize(derive_for(_graph(l2=False), ADAM), ADAM)["W_k"].init_std == W("-1/2")


@pytest.mark.parametrize("claim,slot", [(DELTA_RULE_BACKWARD_QUERY, 0), (DELTA_RULE_BACKWARD_KEY, 1),
                                        (DELTA_RULE_BACKWARD_VALUE, 2), (DELTA_RULE_BACKWARD_BETA, 3),
                                        (DELTA_RULE_BACKWARD_DECAY, 4)], ids=lambda v: getattr(v, "name", str(v)))
def test_backward_reads_its_claims(monkeypatch, claim, slot):
    op = _op(_graph(), "delta_rule")
    xs, g = [W("-1/2"), W("-1/2"), Mono(), Mono(), Mono()], W(-1)
    before = rules.backward(op, xs, g, None, None, Assumptions())
    shifted = _with_terms(claim, tuple(term + (("g", F(1)),) for term in claim.terms))      # g counted twice
    patch_claim(monkeypatch, rules, claim.name.upper(), shifted)
    after = rules.backward(op, xs, g, None, None, Assumptions())
    assert after[slot] - before[slot] == g
    assert all(a == b for i, (a, b) in enumerate(zip(after, before)) if i != slot)


def test_decay_change_reads_the_state_bound(monkeypatch):
    op = _op(_graph(), "delta_rule")
    xs = [W("-1/2"), W("-1/2"), Mono(), Mono(), Mono()]
    dxs = [None, None, None, None, W(1)]
    before = rules.delta(op, xs, dxs, None, _Ctx())
    doubled = _with_terms(DELTA_RULE_STATE_BOUND, ((("memory", F(1)), ("write", F(2))),))
    patch_claim(monkeypatch, rules, "DELTA_RULE_STATE_BOUND", doubled)
    after = rules.delta(op, xs, dxs, None, _Ctx())
    # the decay's term reads the state's scale once: write = beta + k + v counted twice adds beta + k + v = k
    assert len(before) == len(after) == 1 and after[0] - before[0] == W("-1/2")


def test_shortconv_and_decay_gate_read_their_claims(monkeypatch):
    g = Graph()
    d, kernel = g.dim("d", width=1), g.dim("kernel", width=1)
    conv = g.shortconv(g.input("x", d), kernel, "conv")
    gate = g.act(conv, "bounded_decay", "gate")
    p = rules.ParamScales(W("-1/3"), W(-1))
    (before,) = rules.forward(conv.producer, [Mono()], p, _Ctx())
    assert before == W("-1/3") + W("1/2")                       # random taps: CLT over a (growing) kernel
    patch_claim(monkeypatch, rules, "SHORTCONV_WINDOW", _with_terms(SHORTCONV_WINDOW, (
        SHORTCONV_WINDOW.terms[0], (("sigma", F(1)), ("taps", F(1, 4)), ("x", F(1))))))
    assert rules.forward(conv.producer, [Mono()], p, _Ctx()) == [W("-1/3") + W("1/4")]
    assert rules.forward(gate.producer, [W(1)], None, _Ctx()) == [Mono()]      # O(1) whatever its input
    patch_claim(monkeypatch, rules, "BOUNDED_DECAY_FORWARD", _with_terms(BOUNDED_DECAY_FORWARD, ((("x", F(1)),),)))
    assert rules.forward(gate.producer, [W(1)], None, _Ctx()) == [W(1)]


# ---------------------------------------------------------------- (c) the identities numerically

def test_contraction_identity_exact():
    rng = random.Random(0)
    for _ in range(50):
        n = rng.randint(1, 6)
        e, beta = rng.choice([0.0, 1.0]), rng.uniform(-1, 2)
        a, k, x = ([rng.uniform(-1, 1) for _ in range(n)] for _ in range(3))
        y = [ai * xi for ai, xi in zip(a, x)]
        dot = sum(ki * yi for ki, yi in zip(k, y))
        lhs = sum((yi - e * beta * ki * dot) ** 2 for yi, ki in zip(y, k))
        rhs = sum(yi * yi for yi in y) - e * beta * (2 - e * beta * sum(ki * ki for ki in k)) * dot ** 2
        assert math.isclose(lhs, rhs, rel_tol=1e-9, abs_tol=1e-12)


def test_readout_moment_monte_carlo_ignores_the_values_correlation():
    """Random-sign, pairwise uncorrelated weights: E[(sum_s a_s v_s)^2] = sum_s v_s^2 E[a_s^2] even for values with a
    large common part (all equal), where positive (softmax-like) weights would give (sum_s v_s)^2-sized sums."""
    g = torch.Generator().manual_seed(0)
    T, N = 12, 400_000
    v = torch.full((T,), 2.0, dtype=DT) + 0.1 * torch.randn(T, generator=g, dtype=DT)
    scale = torch.linspace(0.5, 1.5, T, dtype=DT)
    a = torch.randn(N, T, generator=g, dtype=DT) * scale
    got = (a @ v).pow(2).mean()
    want = (v.pow(2) * scale.pow(2)).sum()
    assert abs(got / want - 1) < bands.second_moment_rel(N, 3)       # a @ v is Gaussian of variance `want`
    assert ((a @ v).pow(2) <= T * (a * v).pow(2).sum(1) + 1e-9).all()        # Cauchy-Schwarz, every draw


def test_shared_projection_moment_and_gram_bounds():
    """Keys and values projected from one stream (p26 Thm 9): E[S_ij^2] = sigma_k^2 sigma_v^2 w^T (C o C) w over
    independent Gaussian maps (Monte Carlo, within its band), and H2 <= w^T (C o C) w <= H1^2 <= r w^T (C o C)
    w for a Gram of rank r (exact, on every draw)."""
    g = torch.Generator().manual_seed(2)
    T, d, N, sk, sv = 10, 6, 400_000, 0.8, 1.3
    x = torch.randn(T, d, generator=g, dtype=DT)
    x = x * math.sqrt(d) / x.norm(dim=1, keepdim=True)
    C = x @ x.T / d
    w = torch.rand(T, generator=g, dtype=DT)
    keys = sk / math.sqrt(d) * torch.randn(N, d, generator=g, dtype=DT) @ x.T      # one row of W_k, every position
    values = sv / math.sqrt(d) * torch.randn(N, d, generator=g, dtype=DT) @ x.T
    entry = (w * keys * values).sum(1).pow(2)
    want = sk ** 2 * sv ** 2 * w @ (C * C) @ w
    assert abs(entry.mean() - want) < bands.mean(entry.numpy())
    for rank in (1, 3, 6):
        y = torch.randn(T, rank, generator=g, dtype=DT)
        y = y / y.norm(dim=1, keepdim=True)
        gram = y @ y.T
        moment = w @ (gram * gram) @ w
        assert w.pow(2).sum() <= moment + 1e-12 and moment <= w.sum() ** 2 + 1e-12
        assert w.sum() ** 2 <= rank * moment + 1e-12


@pytest.mark.parametrize("erase", [1.0, 0.0])
def test_self_read_identity_on_the_executor(erase):
    """A query equal to the key reads (1 - e theta) k . alpha (.) S_{t-1} + theta v_t (theta = beta ||k||^2, p26 Thm 7)
    on the shipped scan, per channel decay; with erasure, no write strength and unit keys (theta = 1) o = v exactly."""
    g = torch.Generator().manual_seed(3)
    B, T, H, n, m = 2, 9, 3, 5, 4
    k = torch.randn(B, T, H, n, generator=g, dtype=DT)
    v = torch.randn(B, T, H, m, generator=g, dtype=DT)
    alpha = torch.rand(B, T, H, n, generator=g, dtype=DT)
    beta = torch.rand(B, T, H, generator=g, dtype=DT)
    o = delta_rule(k, k, v, alpha, beta, erase=bool(erase))
    states = _states(k, v, alpha, beta, erase)
    previous = torch.cat([torch.zeros_like(states[:, :1]), states[:, :-1]], 1)
    theta = beta * k.pow(2).sum(-1)
    read = torch.einsum("bthi,bthij->bthj", k * alpha, previous)
    assert torch.allclose(o, (1 - erase * theta)[..., None] * read + theta[..., None] * v, atol=1e-12)
    if erase:
        unit = k / k.norm(dim=-1, keepdim=True)
        assert torch.allclose(delta_rule(unit, unit, v, alpha, None, erase=True), v, atol=1e-12)


def _states(k, v, alpha, beta, erase):
    """S_t of the scan by its recurrence (B, T, H, n, m)."""
    S, out = torch.zeros(*k.shape[:1], *k.shape[2:], v.shape[-1], dtype=DT), []
    for t in range(k.shape[1]):
        kt, X = k[:, t], alpha[:, t, ..., None] * S
        S = X - erase * beta[:, t, :, None, None] * kt[..., None] * torch.einsum("bhi,bhij->bhj", kt, X)[:, :, None]
        S = S + beta[:, t, :, None, None] * kt[..., None] * v[:, t, :, None, :]
        out.append(S)
    return torch.stack(out, 1)


def test_window_moment_monte_carlo():
    """Random taps independent of a correlated window: E[(sum_j w_j u_j)^2] = s^2 sum_j E[u_j^2]."""
    g = torch.Generator().manual_seed(1)
    K, N, s = 4, 400_000, 0.7
    w = s * torch.randn(N, K, generator=g, dtype=DT)
    common = torch.randn(N, 1, generator=g, dtype=DT)
    u = common + 0.3 * torch.randn(N, K, generator=g, dtype=DT)               # strongly correlated taps' inputs
    drawn, conditional = (w * u).sum(1).pow(2), s * s * u.pow(2).sum(1)          # a draw and its second moment given u
    got, want = drawn.mean(), conditional.mean()
    assert abs(got / want - 1) < bands.ratio_rel(drawn.numpy(), conditional.numpy(), 1.0)


def test_state_bound_on_random_recurrences():
    rng = random.Random(2)
    for a in (0.0, 0.5, 0.9, 1.0):
        S, b = [0.0, 0.0, 0.0], 1.3
        for t in range(1, 60):
            M = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(3)]
            norm = math.sqrt(sum(x * x for row in M for x in row))         # Frobenius >= operator norm
            M = [[a * x / norm for x in row] for row in M]
            w = [rng.uniform(-1, 1) for _ in range(3)]
            wn = math.sqrt(sum(x * x for x in w))
            w = [b * x / wn * rng.random() for x in w]
            S = [sum(M[i][j] * S[j] for j in range(3)) + w[i] for i in range(3)]
            bound = b * sum(a ** i for i in range(t))
            assert math.sqrt(sum(x * x for x in S)) <= bound + 1e-9
            if a < 1:
                assert bound <= b / (1 - a) + 1e-9


def test_decay_weights_are_the_executed_scans_and_obey_their_bounds():
    rng = random.Random(3)
    T, dk, dv = 40, 3, 2
    for rho in (0.3, 0.9, 0.99):
        a = [rng.uniform(0.05, rho) for _ in range(T)]
        q, k, v = (torch.tensor([[[rng.uniform(-1, 1) for _ in range(d)] for _ in range(T)]], dtype=DT)
                   for d in (dk, dk, dv))
        beta = torch.tensor([[rng.uniform(0.1, 1) for _ in range(T)]], dtype=DT)
        decay = torch.tensor([a], dtype=DT).unsqueeze(-1).expand(1, T, dk)
        out = torch_ops.delta_rule(q, k, v, decay, beta, erase=False)[0]
        for t in (0, 7, T - 1):
            w = [math.prod(a[s + 1:t + 1]) for s in range(t + 1)]
            want = sum(w[s] * beta[0, s] * (q[0, t] @ k[0, s]) * v[0, s] for s in range(t + 1))
            assert torch.allclose(out[t], want, rtol=1e-10, atol=1e-12)
            h1, h2 = sum(w), sum(x * x for x in w)
            assert h2 <= h1 <= min(t + 1, 1 / (1 - rho))


def _executed_weights(q, k, decay, beta, erase):
    """W_s of the executed read at every t: the read of one-hot values v_s = e_s (the scan is linear in v)."""
    T = q.shape[1]
    return torch_ops.delta_rule(q, k, torch.eye(T, dtype=DT).unsqueeze(0), decay, beta, erase=erase)[0]


@pytest.mark.parametrize("erase", [False, True])
def test_decay_weights_contract_for_any_erase_flag_and_channel_decay(erase):
    """Conjunct (2) of `delta_rule_decay_weights` on the executed scan: per-channel decays of either sign with
    |alpha| <= rho and keys with theta = beta ||k||^2 in [0, 2] give |W_s| <= B rho^(t - s) and the two sums' bounds."""
    gen = torch.Generator().manual_seed(4)
    T, dk = 30, 4
    for rho in (0.5, 0.95):
        decay = rho * (2 * torch.rand(1, T, dk, generator=gen, dtype=DT) - 1)
        k = torch.nn.functional.normalize(torch.randn(1, T, dk, generator=gen, dtype=DT), dim=-1)
        k = k * (2 * torch.rand(1, T, 1, generator=gen, dtype=DT)).sqrt()          # ||k||^2 in [0, 2]
        q = torch.randn(1, T, dk, generator=gen, dtype=DT)
        beta = torch.rand(1, T, generator=gen, dtype=DT)
        W = _executed_weights(q, k, decay, beta, erase)
        for t in range(T):
            B = max(beta[0, s] * q[0, t].norm() * k[0, s].norm() for s in range(t + 1)).item()
            w = W[t, :t + 1].abs()
            assert all(w[s] <= B * rho ** (t - s) * (1 + 1e-12) for s in range(t + 1))
            assert w.sum() <= B * min(t + 1, 1 / (1 - rho)) * (1 + 1e-12)
            assert w.square().sum() <= B ** 2 / (1 - rho) * (1 + 1e-12)
            assert (W[t, t + 1:] == 0).all()


def test_decay_weights_bound_needs_theta_at_most_two():
    """The erasure's hypothesis is needed: at theta = beta ||k||^2 = 3 one key's erasure multiplies its own direction
    by 1 - theta = -2, so the weight of the first write grows past B rho^(t - s)."""
    T, dk, rho = 6, 2, 0.9
    e0 = torch.zeros(1, T, dk, dtype=DT)
    e0[..., 0] = 3 ** 0.5
    W = _executed_weights(e0, e0, torch.full((1, T, dk), rho, dtype=DT), torch.ones(1, T, dtype=DT), True)
    B = 3.0                                                   # beta ||q|| ||k||
    assert abs(W[T - 1, 0]) > B * rho ** (T - 1)


def test_decay_weights_bound_is_attained():
    """A constant decay rho on every channel, no erasure and q = k = e_0 give W_s = beta rho^(t - s) = B rho^(t - s)."""
    T, dk, rho, b = 20, 3, 0.8, 0.7
    e0 = torch.zeros(1, T, dk, dtype=DT)
    e0[..., 0] = 1
    W = _executed_weights(e0, e0, torch.full((1, T, dk), rho, dtype=DT), torch.full((1, T), b, dtype=DT), False)
    want = torch.tensor([[b * rho ** (t - s) if s <= t else 0 for s in range(T)] for t in range(T)], dtype=DT)
    assert torch.allclose(W, want, rtol=1e-12, atol=0)


def test_bounded_decay_identity():
    for gmin in (-5.0, -0.5, 0.0):
        for x in (-40.0, -3.0, 0.0, 2.0, 40.0):
            s = 1 / (1 + math.exp(-x))
            f = math.exp(gmin * s)
            assert math.exp(gmin) - 1e-15 <= f <= 1
            h = 1e-6
            fd = (math.exp(gmin / (1 + math.exp(-(x + h)))) - math.exp(gmin / (1 + math.exp(-(x - h))))) / (2 * h)
            assert math.isclose(fd, gmin * s * (1 - s) * f, abs_tol=1e-8)
            assert abs(gmin * s * (1 - s) * f) <= abs(gmin) / 4 + 1e-15


# ---------------------------------------------------------------- (d) Lean templates

@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_templates_fill(claim):
    templates = [claim.lean_identity] + ([claim.lean_scaling] if claim.lean_scaling is not None else [])
    for template in templates:
        filled = claim._fill(template)
        assert "{c" not in filled and "{k_" not in filled
        assert filled.count("(") == filled.count(")")
    if claim.lean_scaling is not None:
        for i, term in enumerate(claim.terms):
            for name, _ in term:
                assert f"{{c{i}_{name}}}" in claim.lean_scaling


@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_renders(claim):
    text = claim.lean()
    assert f"def {claim.name}_identity : Prop" in text
    assert (f"def {claim.name}_scaling : Prop" in text) == (claim.lean_scaling is not None)
    assert len(claim.theorems()) == (2 if claim.lean_scaling is not None else 1)
