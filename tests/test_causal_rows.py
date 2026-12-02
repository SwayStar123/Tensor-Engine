"""Conformance of a causal softmax's rows' aggregate (`softmax.row_count`, claims.SOFTMAX_ROW_COUNT) along the
sequence, executed through every traced route to a triangular mask (`tests/test_frontend.py`'s `GrowingCausal`) and
through the shipped ops over rectangular causal rows."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from tensor_engine import Mono
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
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
    states `ROW_LAW` and reads its score gradient at T^-1 per unit cotangent, which the aggregate is up to the claim's
    log: (H_T - 1) / 2 <= T * aggregate / T <= 1 + ln T."""
    softmax_op, grad = _engine_exponents(route)
    (axis,) = grad.axes
    assert ROW_LAW in of(softmax_op).own_stated(softmax_op) and grad == Mono.of(**{axis: -1})
    for T in SIZES:
        ratios = Mean.of([math.log(_query_gradient_ratio(route, T, 1000 * s + T)) for s in range(SEEDS)])
        full = math.log(_row_energy([T] * T) / _row_energy(range(1, T + 1)))
        assert not ratios.rejects(0.0, at=full) and ratios.rejects(full, at=0.0), (T, ratios)
        aggregate, harmonic = _row_energy(range(1, T + 1)), sum(1 / K for K in range(1, T + 1))
        assert (harmonic - 1) / 2 <= aggregate <= 1 + math.log(T)


def _rectangular(queries: Mono, keys: Mono = Mono.of(seq=1)) -> Graph:
    g = Graph(seq=keys)
    x, head = g.input("x", g.dim("width"), encoding="dense"), g.dim("head")
    scores = g.contract(g.linear(x, head, "W_q"), g.linear(x, head, "W_k"), over=head, name="scores", queries=queries)
    g.attend(g.softmax(scores, "probs", mask="causal", queries=queries), g.linear(x, head, "W_v"), "out",
             queries=queries)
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
    probs = next(op for op in _rectangular(queries).ops if op.kind == "softmax")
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
        assert 1 / 16 <= aggregate * T ** (2 * e) <= 2 * (1 + math.log(T))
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
