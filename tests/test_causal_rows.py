"""Conformance of a causal softmax's rows' aggregate (`softmax.row_count`, claims.SOFTMAX_ROW_COUNT) along the
sequence, executed through every traced route to a triangular mask (`tests/test_frontend.py`'s `GrowingCausal`) and
through the shipped ops over rectangular causal rows; the sink rows' change from their sink logit (`softmax.sink_count`)
and the causal score gradient's premises and upper-only reading."""
from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F

from tensor_engine import Mono
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
from tensor_engine.assumptions import SPREAD_ATTENTION
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.primitives.softmax import ROW_LAW, softmax
from tests.slope_null import Mean

ROUTES = ("is_causal", "bool", "float", "masked_fill")
SIZES = (16, 64, 256)
SEEDS = 8           # seed sets of the log-ratio means (`slope_null.Mean`)


def _routed(route: str, q, k, v):
    """Attention through ``route``, the torch calls `GrowingCausal` makes."""
    T = q.shape[-2]
    visible = torch.ones(T, T, dtype=torch.bool).tril()
    if route == "masked_fill":
        scores = (q @ k.transpose(-2, -1)) / q.shape[-1] ** 0.5
        return scores.masked_fill(~visible, float("-inf")).softmax(-1) @ v
    given = {"is_causal": dict(is_causal=True), "bool": dict(attn_mask=visible),
             "float": dict(attn_mask=torch.zeros(T, T).masked_fill(~visible, float("-inf")))}[route]
    return F.scaled_dot_product_attention(q, k, v, **given)


def _row_energy(counts) -> float:
    """sum_q (K_q - 1) / K_q^2: rows of uniform weights' expected score-gradient energy per unit cotangent variance."""
    return sum((K - 1) / K ** 2 for K in counts)


def _query_gradient_ratio(route: str, T: int, seed: int, d: int = 8, batch: int = 64) -> float:
    """Executed ms(dq) over its closed form at zero queries (uniform rows, as at a zero-init query map), unit Gaussian
    keys and values, and an i.i.d. unit cotangent (the row law): E dq_qa^2 = d^-1 d (K_q - 1) / K_q^2."""
    g = torch.Generator().manual_seed(seed)
    q = torch.zeros(batch, 1, T, d, requires_grad=True)
    k, v = (torch.randn(batch, 1, T, d, generator=g) for _ in range(2))
    out = _routed(route, q, k, v)
    (dq,) = torch.autograd.grad(out, q, torch.randn(out.shape, generator=g))
    return float(dq.square().mean()) / (_row_energy(range(1, T + 1)) / T)


def _engine_exponents(route: str):
    """The traced route's softmax and its score gradient's exponent along the sequence (a unit weights' gradient)."""
    from tests.test_frontend import GrowingCausal, trace
    traced = trace(lambda width: GrowingCausal(width, route), lambda m: (torch.randint(0, 64, (2, m.width)),),
                   (8, 16), {"idx": "BT"})
    (softmax_op,) = [op for op in traced.graph.ops if op.kind == "softmax"]
    (grad,) = of(softmax_op).backward(softmax_op, [ONE], ONE, None, None, None)
    return softmax_op, grad


@pytest.mark.parametrize("route", ROUTES)
def test_a_traced_causal_routes_query_gradient_follows_its_rows_aggregate(route):
    """Every route's executed query gradient matches the rows' aggregate sum_q (K_q - 1) / K_q^2 (mean log ratio 0
    within its seed band at each size, and rejecting the full rows' T (T - 1) / T^2, off by ~ln T); the traced softmax
    states `ROW_LAW` and reads its score gradient per unit cotangent at its rows' count, keys^-1."""
    softmax_op, grad = _engine_exponents(route)
    assert ROW_LAW in of(softmax_op).own_stated(softmax_op) and grad == -softmax_op.attrs["keys"]
    for T in SIZES:
        ratios = Mean.of([math.log(_query_gradient_ratio(route, T, 1000 * s + T)) for s in range(SEEDS)])
        full = math.log(_row_energy([T] * T) / _row_energy(range(1, T + 1)))
        assert not ratios.rejects(0.0, at=full) and ratios.rejects(full, at=0.0), (T, ratios)


def _shaped(queries: Mono, keys: Mono = Mono.of(seq=1), kind: str = "softmax", declared: Mono | None = None,
            declared_keys: Mono | None = None) -> Graph:
    """Causal attention (a ``kind`` softmax) of ``queries`` query positions (their executed extent, recorded in the
    queries' layout; ``declared``: the counts declared instead) over ``keys`` key positions (``declared_keys``: the
    softmax's declared key extent)."""
    declared = queries if declared is None else declared
    g = Graph(seq=keys)
    width, head = g.dim("width"), g.dim("head")
    x, memory = g.input("query", width, encoding="dense"), g.input("keys", width, encoding="dense")
    g.position_extents[("query", 1)] = (4, queries)
    x.layout = ("batch", ("input", "query", 1), *x.dims)
    scores = g.contract(g.linear(x, head, "W_q"), g.linear(memory, head, "W_k"), over=head, name="scores",
                        queries=declared)
    probs = getattr(g, kind)(scores, "probs", mask="causal", keys=declared_keys, queries=declared)
    g.attend(probs, g.linear(memory, head, "W_v"), "out", queries=declared)
    return g


@pytest.mark.parametrize("queries, rows", [(ONE, lambda T: 4), (Mono.of(seq=2), lambda T: T * T)],
                         ids=["fixed_queries", "squared_queries"])
def test_rectangular_causal_rows_read_their_aggregate(queries, rows):
    """Causal rows over T keys (top-left, as torch's is_causal): 4 fixed queries see at most 4 keys, so the rows' count
    is ONE; T^2 queries see min(q + 1, T), the count T. Executed at zero logits through the shipped softmax, the
    weights' mean square per visible pair, sum_q 1/K_q / sum_q K_q (claims.SOFTMAX_ROW_COUNT (i)), is the count's
    T^-2e within the claim's log factor, and not the key extent's T^-2 where the count is fixed. So is the score
    gradient's of an i.i.d. unit cotangent (the row law), sum_q (K_q - 1) / K_q^2 / sum_q K_q, executed within its
    seed band, which the softmax's backward reads at T^-e per unit cotangent."""
    probs = next(op for op in _shaped(queries).ops if op.kind == "softmax")
    e = probs.attrs["keys"].get("seq")
    assert probs.attrs["key_extent"] == Mono.of(seq=1) and e == (0 if queries == ONE else 1)
    assert of(probs).backward(probs, [ONE], ONE, None, None, None) == [Mono.of(seq=-e)]
    for T in (16, 64, 256):
        weights = softmax(torch.zeros(1, rows(T), T, dtype=torch.float64), "causal")
        K = torch.ones(rows(T), T, dtype=torch.bool).tril().sum(1).double()
        per_pair = float(weights.square().sum()) / float(K.sum())
        assert per_pair == pytest.approx(float((1 / K).sum() / K.sum()), rel=1e-12)
        assert 1 / (2 * (1 + math.log(T))) <= per_pair * T ** (2 * e) <= 2 * (1 + math.log(T))
        if e == 0:
            assert per_pair * T ** 2 > 2 * (1 + math.log(T))      # outside the key extent's T^-2 band
        aggregate = _row_energy(K.tolist()) / float(K.sum())
        ratios = Mean.of([math.log(_score_gradient_ratio(rows(T), T, 1000 * s + T) / aggregate) for s in range(SEEDS)])
        full = math.log((T - 1) / T ** 3 / aggregate)      # every row seeing all T keys
        assert not ratios.rejects(0.0, at=full) and ratios.rejects(full, at=0.0)


def _score_gradient_ratio(queries: int, keys: int, seed: int) -> float:
    """Executed per-visible-pair ms of the shipped causal softmax's score gradient at zero logits, i.i.d. cotangent."""
    g, batch = torch.Generator().manual_seed(seed), max(4, 2 ** 20 // (queries * keys))
    scores = torch.zeros(batch, queries, keys, dtype=torch.float64, requires_grad=True)
    weights = softmax(scores, "causal")
    (ds,) = torch.autograd.grad(weights, scores, torch.randn(weights.shape, dtype=torch.float64, generator=g))
    pairs = float(torch.ones(queries, keys, dtype=torch.bool).tril().sum())
    return float(ds.square().sum()) / (batch * pairs)


GRID = ((1, 7), (7, 1), (5, 5), (16, 64), (64, 16), (100, 10), (10, 100), (257, 33))


def _executed_counts(Tq: int, Tk: int):
    """The visible counts K_q of the shipped causal ops' tril over Tq x Tk."""
    return torch.ones(Tq, Tk, dtype=torch.bool).tril().sum(1).double()


@pytest.mark.parametrize("Tq, Tk", GRID)
def test_the_executed_rows_lie_in_the_proved_aggregate_bands(Tq, Tk):
    """The rules' counts read claims.SOFTMAX_ROW_COUNT's facts about the executed map (`causal_rows`,
    `causal_sink_rows`), not the any-prefix `row_law_aggregate`; on the shipped ops at zero logits and a zero sink,
    the constant-score weights' and the sink change's mean squares per visible pair lie in (vii)'s and (viii)'s bands
    around m^-2 and min(Tq m, m^4)^-1."""
    from tensor_engine.primitives.sink_softmax import sink_softmax
    from tensor_engine.primitives.softmax import SOFTMAX_ROW_COUNT
    assert {"causal_rows", "causal_sink_rows"} <= set(SOFTMAX_ROW_COUNT.facts)
    m, K = min(Tq, Tk), _executed_counts(Tq, Tk)
    assert K.tolist() == [min(q + 1, Tk) for q in range(Tq)]
    weights = softmax(torch.zeros(1, Tq, Tk, dtype=torch.float64), "causal")
    per_pair = float(weights.square().sum() / K.sum())
    assert 1 <= per_pair * m ** 2 <= 2 * (2 + math.log(Tq))
    sink = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    change = torch.autograd.functional.jacobian(
        lambda b: sink_softmax(torch.zeros(1, 1, Tq, Tk, dtype=torch.float64), b, causal=True), sink)
    sink_pair = float(change.square().sum() / K.sum())
    assert 1 / 16 <= sink_pair * min(Tq * m, m ** 4) <= 6


def _causal_attention(kind: str, mask: str = "causal") -> Graph:
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, hd = g.dim("heads", width=1), g.dim("head_dim", width=1)
    a = g.linear(g.input("tokens", vocab), d, "embed")
    q, k = (g.linear(a, (heads, hd), f"W_{c}") for c in "qk")
    probs = getattr(g, kind)(g.contract(q, k, over=hd, name="scores"), "probs", mask=mask)
    g.loss(g.linear(probs, vocab, "unembed"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("kind", ["softmax", "sink_softmax"])
def test_causal_score_gradients_log_their_premises_and_are_upper_only(kind):
    """The causal rows' score gradient rests on spread attention (the logit range M) and `ROW_LAW`, both logged on
    W_q's and W_k's gradients, and it is an upper bound: executed at zero logits, a row-constant unit cotangent (the
    row law with rho = 1) meets the softmax's with an exactly zero score gradient, so the scores and both maps are
    unattained. Unmasked softmax rows (one count, no row law) are attained."""
    from tensor_engine.provenance import backward_regimes
    from tensor_engine.solve import derive
    d = derive(_causal_attention(kind))
    regimes = backward_regimes(d.graph, d.assumptions, d.scales)
    for name in ("W_q", "W_k"):
        assert {SPREAD_ATTENTION, ROW_LAW} <= set(regimes[name])
    assert {"W_q", "W_k"} <= d.unattained_grads[0] and "scores" in d.unattained_grads[1]
    if kind == "softmax":       # the sink's derivative is upper-only on any rows (claims.BLOCK_SOFTMAX_DERIVATIVE)
        params, tensors = derive(_causal_attention(kind, "none")).unattained_grads
        assert not {"W_q", "W_k", "scores"} & (params | tensors)
        scores = torch.zeros(1, 64, 64, dtype=torch.float64, requires_grad=True)
        weights = softmax(scores, "causal")
        (ds,) = torch.autograd.grad(weights, scores, torch.ones_like(weights))
        assert float(ds.abs().max()) < 1e-15


@pytest.mark.parametrize("e_q", [1, 2, Fraction(1, 2)], ids=["square", "squared_queries", "root_queries"])
def test_the_sink_change_reads_its_own_aggregate(e_q):
    """A sink logit's unit change moves the executed causal sink rows by -p_k p_sink: per visible pair its RMS is
    sink_count^-2 = min(Tq m, m^4)^(-1/2) within (viii)'s band, which the rule reads; reading the rows' count twice
    (m^-2, the square rows' T^-2) leaves the band."""
    from tensor_engine import rules
    from tensor_engine.primitives.sink_softmax import sink_softmax
    from tests.test_claims_attention import _Ctx
    op = next(op for op in _shaped(Mono.of(seq=e_q), kind="sink_softmax").ops if op.kind == "sink_softmax")
    (read,) = rules.delta(op, [ONE], [None], rules.ParamScales(ONE, ONE, ONE), _Ctx())
    e = read.get("seq")
    for T in (16, 64):
        Tq = round(T ** e_q)
        m = min(Tq, T)
        change = torch.autograd.functional.jacobian(
            lambda b: sink_softmax(torch.zeros(1, 1, Tq, T, dtype=torch.float64), b, causal=True),
            torch.zeros(1, dtype=torch.float64))
        ms = float(change.square().sum() / _executed_counts(Tq, T).sum())
        assert 1 / 16 <= ms * min(Tq * m, m ** 4) <= 6 and 1 / 16 <= ms * T ** (-2 * e) <= 6
        if e_q >= 1 and T == 64:          # the count read twice, m^4: a power off where Tq m < m^4
            assert ms * m ** 4 > 6


def test_causal_counts_are_read_from_the_executed_shape():
    """Two executed queries over T keys (`tests/test_claims_attention.py`'s `_rectangular`, the queries' extent
    recorded in their layout): with its counts left at the sequence's default the causal softmax reads the executed
    shape's, min(2, T) = ONE, as with them declared; a declaration other than the executed shape refuses. Executed at
    zero logits, a cotangent (1, -1) on the two-key row (the uniform row law, rho = 1) keeps its score gradient's
    energy 1/2 over 3 visible pairs at every T: the reading T^-1 a default count of T keys gives is a power low."""
    from tensor_engine.errors import DerivationError
    from tests.test_claims_attention import _op, _rectangular
    for graph in (_rectangular(), _rectangular(counts=False)):
        probs = _op(graph, "softmax")
        assert probs.attrs["keys"] == probs.attrs["queries"] == ONE
        assert of(probs).backward(probs, [ONE], ONE, None, None, None) == [ONE]
    with pytest.raises(DerivationError, match="queries declared seq, executed 1"):
        _shaped(ONE, declared=Mono.of(seq=1))
    for T in (16, 64, 256):
        scores = torch.zeros(1, 2, T, dtype=torch.float64, requires_grad=True)
        cotangent = torch.zeros(1, 2, T, dtype=torch.float64)
        cotangent[0, 1, :2] = torch.tensor([1.0, -1.0])
        (ds,) = torch.autograd.grad(softmax(scores, "causal"), scores, cotangent)
        assert float(ds.square().sum()) / 3 == pytest.approx(1 / 6, rel=1e-12)


def _sink_change(scores, sink):
    """The executed causal sink rows' change per unit change of their sink logit (forward-mode, `sink_softmax`)."""
    from tensor_engine.primitives.sink_softmax import sink_softmax
    return torch.func.jvp(lambda b: sink_softmax(scores, b, causal=True), (sink,), (torch.ones_like(sink),))[1]


def test_the_sink_update_states_the_sink_logit_range():
    """The sink change's reading rests on the sink logit's range against every visible score (`SINK_RANGE`, its own
    statement, logged where the update reads it), not implied by the scores' spread: T^3 queries over T keys at sink
    logit 0, a 1 / log^2 T share of the full rows shifted to -log T (every row of zero spread, the scores' RMS 1).
    Executed, the change's mean square per visible pair times sink_count^4 = T^4 is f T^2 / 16 there (p_sink = 1/2),
    out of `causal_sink_rows`' band [1/16, 6] and growing; unshifted it stays in it."""
    from tensor_engine.primitives.sink_softmax import SINK_RANGE
    from tensor_engine.solve import derive
    assert SINK_RANGE in derive(_causal_attention("sink_softmax")).stated
    scaled = []
    for T in (16, 64):
        Tq, sink = T ** 3, torch.zeros(1, dtype=torch.float64)
        scores = torch.zeros(1, 1, Tq, T, dtype=torch.float64)
        pairs = float(_executed_counts(Tq, T).sum())
        assert 1 / 16 <= float(_sink_change(scores, sink).square().sum()) / pairs * T ** 4 <= 6
        full = torch.arange(T, Tq)
        share = int(len(full) / math.log(T) ** 2)
        scores[0, 0, full[torch.randperm(len(full), generator=torch.Generator().manual_seed(T))[:share]]] = -math.log(T)
        assert float(scores.square().mean()) <= 1
        scaled.append(float(_sink_change(scores, sink).square().sum()) / pairs * T ** 4)
    assert scaled[1] > 6 and scaled[1] > 4 * scaled[0]


def test_the_sink_gradient_reads_its_independent_parts_aggregate():
    """The sink logit's gradient over square causal rows at zero scores and sink, under independent unit-sign
    cotangents (a vanishing mean: the independent part alone), executed per use (E db^2 summed over the T queries,
    sampled over seeds): its mean square, mean_q K_q / (K_q + 1)^4, is (ix)'s min(T, T^3)^-1 = T^-1 within its band,
    which the rule reads (`sink_noise`); reading each row at the rows' count m (T^-3/2, the reading before) leaves it.
    Unmasked rows read keys^-3/2 as before."""
    from dataclasses import replace
    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions, BroadcastMean
    from tensor_engine.primitives.sink_softmax import sink_softmax
    from tests.test_claims_attention import _op, _sequence_attention
    reads = {}
    for mask in ("causal", "none"):
        op = _op(_sequence_attention(mask=mask, sink=True), "sink_softmax")
        a = replace(Assumptions(), broadcast_means=((op.output.name, BroadcastMean(None, "independent signs")),))
        reads[mask] = rules.param_activation(op, [ONE], a)
    assert reads["none"] == Mono.of(seq=Fraction(-3, 2))
    e = reads["causal"].get("seq")
    for T in (16, 64, 256):
        g = torch.Generator().manual_seed(T)
        squares = []
        for _ in range(SEEDS * 8):
            sink = torch.zeros(1, dtype=torch.float64, requires_grad=True)
            weights = sink_softmax(torch.zeros(1, 1, T, T, dtype=torch.float64), sink, causal=True)
            signs = torch.randint(0, 2, weights.shape, generator=g).double() * 2 - 1
            (db,) = torch.autograd.grad(weights, sink, signs)
            squares.append(float(db.square()))
        per_use = sum(squares) / len(squares) / T
        assert 1 / 16 <= per_use * T ** (-2 * e) <= 3 < per_use * T ** 3


def test_extents_the_graph_does_not_derive_are_read_as_declared_and_stated():
    """A traced GPT's causal softmax, its keys split into heads through layout reshapes the index maps do not follow,
    reads the extents the trace executed under `softmax.DECLARED_EXTENTS`; a graph that derives them states nothing."""
    from tensor_engine.frontend import trace
    from tensor_engine.model_zoo.torch_models import GPT
    from tensor_engine.primitives.softmax import DECLARED_EXTENTS
    from tensor_engine.solve import derive
    traced = trace(GPT, lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"})
    assert all(op.attrs["declared_extents"] for op in traced.graph.ops if op.kind == "softmax")
    assert DECLARED_EXTENTS in derive(traced.graph).stated
    assert DECLARED_EXTENTS not in derive(_causal_attention("softmax")).stated


def test_a_derived_extent_is_read_as_derived_beside_a_declared_one():
    """Only the queries' extent underived (`base.pair_scale` patched for them) and declared: it is read as declared,
    the derived keys as derived, and the op is marked to state `softmax.DECLARED_EXTENTS`."""
    from unittest import mock
    from tensor_engine.primitives import softmax
    pair_scale = softmax.pair_scale
    with mock.patch.object(softmax, "pair_scale", lambda graph, t, count, building: None if count == "queries" else
                           pair_scale(graph, t, count, building)):
        probs = next(op for op in _shaped(Mono.of(seq=2), declared=Mono.of(seq=2)).ops if op.kind == "softmax")
    assert probs.attrs["key_extent"] == Mono.of(seq=1) and probs.attrs["queries"] == Mono.of(seq=2)
    assert softmax.row_stated(probs) == (softmax.ROW_LAW, softmax.DECLARED_EXTENTS)
