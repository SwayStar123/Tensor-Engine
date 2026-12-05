"""Conformance of a causal softmax's rows' aggregate (`softmax.row_count`, claims.SOFTMAX_ROW_COUNT) along the
sequence, executed through every traced route to a triangular mask (`tests/test_frontend.py`'s `GrowingCausal`) and
through the shipped ops over rectangular causal rows; the sink rows' change from their sink logit (`softmax.sink_count`)
and the causal score gradient's premises and upper-only reading."""
from __future__ import annotations

import math
import re
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F

from tensor_engine import Mono
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
from tensor_engine.assumptions import (FINITE_SCORES, SPREAD_ATTENTION, TRACED_CALLS, structural_depth,
                                       traced_power_law)
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.primitives.softmax import ROW_LAW, doubled_batch, softmax, stacked_extents
from tensor_engine.primitives.sink_softmax import sink_softmax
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


def _traced_gpt(length, **kwargs):
    """A GPT traced at widths 32 and 64 (third build 128) over ``length(width)`` tokens."""
    from tensor_engine.frontend import trace
    from tensor_engine.model_zoo.torch_models import GPT
    return trace(GPT, lambda m: (torch.randint(0, 64, (2, length(m.wte.weight.shape[1]))),), (32, 64), {"idx": "BT"},
                 **kwargs)


@pytest.mark.parametrize("length, keys", [(lambda w: 16, ONE), (lambda w: w // 4, Mono.of(width=1))],
                         ids=["fixed_length", "length_with_width"])
def test_extents_the_graph_does_not_derive_are_read_as_declared_and_stated(length, keys):
    """A traced GPT's causal softmax, its keys split into heads through layout reshapes the index maps do not follow,
    reads the extents its scores executed at, their law over the traced widths (fixed, or T = width / 4 held at the
    third build), under `softmax.DECLARED_EXTENTS`; the derivation reads its rows at that law. A graph that derives
    them states nothing."""
    from tensor_engine.primitives.softmax import DECLARED_EXTENTS
    from tensor_engine.solve import derive
    traced = _traced_gpt(length)
    ops = [op for op in traced.graph.ops if op.kind == "softmax"]
    assert ops and all(op.attrs["declared_extents"] == ("keys", "queries") for op in ops)
    assert all(op.attrs["key_extent"] == op.attrs["queries"] == op.attrs["keys"] == keys for op in ops)
    assert DECLARED_EXTENTS in derive(traced.graph).stated
    assert DECLARED_EXTENTS not in derive(_causal_attention("softmax")).stated


def test_extents_are_read_only_along_the_axes_their_laws_cover():
    """A 16-token trace with a runtime-only seq (`Graph.blind_axes`) established its extents along width only
    (`Graph.extent_axes`): a ray moving seq, heads or a never-traced axis refuses, also under width's name, rather than
    read the square causal backward's T^-1 as constant. Batch, tokens and a zero rate move no count; a builder's graph
    (`extent_axes` None) is its own declaration."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.solve import derive
    graph = _traced_gpt(lambda w: 16, scale_bases={"seq": 16}).graph
    along_width = derive(graph.along({"width": Fraction(1)}))
    assert {op.attrs["keys"] for op in along_width.graph.ops if op.kind == "softmax"} == {ONE}
    for rates in ({"batch": 1}, {"tokens": 1}, {"width": 1, "seq": 0}):
        graph.along({axis: Fraction(rate) for axis, rate in rates.items()})
    for rates, name in (({"seq": 1}, "t"), ({"seq": 1}, "width"), ({"width": 1, "seq": 1}, "t"), ({"heads": 1}, "t"),
                        ({"seq": 1}, "")):
        with pytest.raises(DerivationError, match="along which no trace established them"):
            graph.along({axis: Fraction(rate) for axis, rate in rates.items()}, axis=name)
    assert _shaped(Mono.of(seq=1)).along({"seq": Fraction(1)}).extent_axes is None


@pytest.mark.parametrize("tokens, stacks, axis, established",
                         [(lambda d: 16, None, "depth", True), (lambda d: 16 * d, None, "depth", False),
                          (lambda d: 16 * d, None, "tokens", False), (lambda d: 16, {"h": "depth"}, "depth", True)],
                         ids=["fixed", "tokens_with_depth", "depth_named_tokens", "declared_stack"])
def test_a_depth_ray_reads_extents_only_where_a_deeper_build_kept_them(tokens, stacks, axis, established):
    """A found stack's depth keeps extents only where its deeper build executes the base's (a model axis named tokens
    included); a declared stack's rest on the stated `softmax.stacked_extents`. Otherwise that call's certificate
    failed: every ray refuses, width's included."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.solve import derive
    from tensor_engine.frontend import trace
    from tensor_engine.model_zoo.torch_models import GPT
    example = lambda m: (torch.randint(0, 64, (2, tokens(len(m.h)))),)  # noqa: E731
    if stacks is None:
        traced = trace(lambda width, **depth: GPT(width, n_layer=depth[axis], block_size=64), example, None,
                       {"idx": "BT"}, axes={"width": (32, 64), axis: (1, 2)})
    else:
        traced = trace(lambda width: GPT(width, n_layer=1, block_size=64), example, None, {"idx": "BT"},
                       axes={"width": (32, 64)}, stacks=stacks)

    def stacked(derivation):        # every causal op's own statement, and the derivation's
        causal = [op for op in derivation.graph.ops if "key_extent" in op.attrs]
        assert causal
        stated = [{s.name for s in of(op).stated(op)} for op in causal] + [{s.name for s in derivation.stated}]
        return {"declared stack extents" in names for names in stated}

    if established:
        assert stacked(derive(traced.graph.along({"width": Fraction(1)}))) == {False}
        ray = traced.graph.along({axis: Fraction(1)})
        assert {op.attrs["keys"] for op in ray.ops if op.kind == "softmax"} == {ONE}
        assert stacked(derive(ray)) == stacked(derive(traced.graph)) == {stacks is not None}
    else:
        for moved in (axis, "width"):
            with pytest.raises(DerivationError, match="along which no trace established them"):
                traced.graph.along({moved: Fraction(1)})
        with pytest.raises(DerivationError, match="along which no trace established them"):
            derive(traced.graph)
    assert (axis in traced.graph.extent_axes) == established


def test_a_refused_row_check_marks_no_op():
    """`check_rows` marks the causal ops (`extent_scopes`) only once each has passed: a stale count on the last op
    leaves the first unmarked, as `base.retake` promises of a refusal."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.primitives.softmax import check_rows
    graph = _traced_gpt(lambda w: 16).graph
    first, last = [op for op in graph.ops if "key_extent" in op.attrs]
    first.attrs.pop("extent_scopes", None)
    last.attrs["keys"] = Mono.of(width=1)
    with pytest.raises(DerivationError, match="counts"):
        check_rows(graph)
    assert "extent_scopes" not in first.attrs


class _Block(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = torch.nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + self.mlp(x)


class _GatheredAttention(torch.nn.Module):
    """A stack, then square causal attention over the first 16 positions per block of a fixed 64-token input."""
    def __init__(self, width, depth):
        super().__init__()
        self.embed = torch.nn.Embedding(64, width)
        self.blocks = torch.nn.ModuleList(_Block(width) for _ in range(depth))
        self.qkv = torch.nn.Linear(width, 3 * width, bias=False)
        self.head = torch.nn.Linear(width, 64, bias=False)
        self.register_buffer("keep", torch.arange(16 * depth))

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        q, k, v = self.qkv(x[:, self.keep, :]).chunk(3, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v, is_causal=True))


def test_gathered_causal_extents_are_compared_at_their_execution():
    """The deeper build gathers 32 positions where the base gathers 16: the gather clears their lineage, but the causal
    op's executed queries and keys differ, so depth is not established."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    traced = trace(_GatheredAttention, lambda m: (torch.randint(0, 64, (2, 64)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)}, check=False)
    assert traced.stacks == {"blocks": "depth"} and "depth" not in traced.graph.extent_axes
    with pytest.raises(DerivationError, match="along which no trace established them"):
        traced.graph.along({"depth": Fraction(1)})


class _PathAttention(torch.nn.Module):
    """A stack, then one causal attention built by ``path`` over ``tokens`` tokens."""
    def __init__(self, width, depth, path, tokens):
        super().__init__()
        self.path = path
        self.embed = torch.nn.Embedding(64, width)
        self.blocks = torch.nn.ModuleList(_Block(width) for _ in range(depth))
        self.qkv = torch.nn.Linear(width, 3 * width, bias=False)
        self.mha = torch.nn.MultiheadAttention(width, 1, bias=False, batch_first=True)
        self.sink = torch.nn.Parameter(torch.zeros(()))
        self.head = torch.nn.Linear(width, 64, bias=False)
        self.register_buffer("hidden", torch.ones(tokens, tokens, dtype=torch.bool).triu(1))

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        hidden = self.hidden
        if self.path == "mha":
            return self.head(self.mha(x, x, x, attn_mask=hidden, is_causal=True, need_weights=False)[0])
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        if self.path == "sdpa":
            return self.head(F.scaled_dot_product_attention(q, k, v, is_causal=True))
        scores = q @ k.transpose(-2, -1) * q.shape[-1] ** -0.5
        if self.path == "sink":
            return self.head(sink_softmax(scores, self.sink, causal=True) @ v)
        return self.head(scores.masked_fill(hidden, float("-inf")).softmax(-1) @ v)


@pytest.mark.parametrize("path", ["sdpa", "softmax", "sink", "mha"])
def test_every_causal_construction_records_where_its_extents_execute(path):
    """Each way the trace builds a causal op records its queries' and keys' (node, axis): at 16 tokens the deeper
    build keeps them and depth is established (an unrecorded op would keep nothing), at 16 per block it is not."""
    from tensor_engine.frontend import trace
    for tokens, established in ((lambda d: 16, True), (lambda d: 16 * d, False)):
        traced = trace(lambda width, depth: _PathAttention(width, depth, path, tokens(depth)),
                       lambda m: (torch.randint(0, 64, (2, len(m.hidden))),), None, {"idx": "BT"},
                       axes={"width": (32, 64), "depth": (1, 2)})
        assert sum("key_extent" in op.attrs for op in traced.graph.ops) == 1
        assert ("depth" in traced.graph.extent_axes) == established


def _with_loss(graph: Graph) -> Graph:
    graph.loss(graph.linear(graph.tensors["out"], graph.dim("vocab"), "unembed"), CROSS_ENTROPY)
    return graph


def test_a_causal_count_left_stale_by_an_extent_recorded_after_build_refuses():
    """Square causal attention built over T queries, then two fixed query positions recorded (`Graph.position_extents`)
    before the derivation: the refreshed contraction sees two queries while the softmax would still read its build's
    T^-1 for rows of at most two keys (a two-key row's (1, -1) cotangent keeps gain 1/2 at any T,
    `test_causal_counts_are_read_from_the_executed_shape`). The derivation re-derives the extents and refuses."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.solve import derive
    graph = _with_loss(_shaped(Mono.of(seq=1)))
    derive(graph)
    graph.position_extents[("query", 1)] = (2, ONE)
    with pytest.raises(DerivationError, match="queries extent on the finished graph is 1, not the seq"):
        derive(graph)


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
    assert probs.attrs["declared_extents"] == ("queries",)
    assert softmax.row_stated(probs.attrs) == (softmax.ROW_LAW, softmax.DECLARED_EXTENTS)


def _regimes(read, inputs: int | None = None) -> set:
    """The regimes ``read()`` logs (`claims.core.regimes_read`: forward and change readings', or with ``inputs`` a
    backward's)."""
    from tensor_engine.claims.core import regimes_read
    with regimes_read(inputs) as log:
        read()
    return {regime for _, regime in log}


def test_every_sink_reading_logs_the_sink_logit_range_at_any_count():
    """Four fixed queries over T keys: every count the sink's rules read is fixed, and still each reading (its weights,
    an input's and the sink's change, the score and sink gradients) rests on `SINK_RANGE`. Executed for two queries, visible scores -log T,
    hidden scores 0 and sink logit 0 (no visible spread, the scores' RMS below 1): the weights and the sink change per
    unit db are Theta(T^-1), not the fixed counts' T^0."""
    from tensor_engine import rules
    from tensor_engine.primitives.sink_softmax import SINK_RANGE, sink_softmax
    from tensor_engine.provenance import own_reading
    from tensor_engine.solve import derive
    from tests.test_claims_attention import _Ctx
    graph = _with_loss(_shaped(ONE, kind="sink_softmax"))
    op = next(op for op in graph.ops if op.kind == "sink_softmax")
    scales = rules.ParamScales(ONE, ONE, ONE)
    assert SINK_RANGE in _regimes(lambda: rules.forward(op, [ONE], scales, _Ctx()))
    assert SINK_RANGE in _regimes(lambda: rules.delta(op, [ONE], [None], scales, _Ctx()))
    prop = _Ctx()
    prop.channel = "prop"
    assert SINK_RANGE in _regimes(lambda: rules.delta(op, [ONE], [ONE], rules.ParamScales(ONE, None, ONE), prop))
    d = derive(graph)
    derived = next(op for op in d.graph.ops if op.kind == "sink_softmax")
    assert SINK_RANGE in _regimes(lambda: rules.backward(derived, [ONE], ONE, scales, None, d.assumptions), 1)
    assert SINK_RANGE in own_reading(derived, d.assumptions)[1]
    assert op.attrs["keys"] == op.attrs["sink_keys"] == op.attrs["sink_noise"] == op.attrs["sink_mean"] == ONE
    for T in (16, 64, 256):
        scores = torch.zeros(1, 1, 2, T, dtype=torch.float64)
        scores[..., 0, 0] = scores[..., 1, :2] = -math.log(T)
        assert float(scores.square().mean()) < 1
        sink = torch.zeros(1, dtype=torch.float64)
        weights = sink_softmax(scores, sink, causal=True)
        visible = weights[weights > 0]
        assert 0.5 <= float(visible.square().mean().sqrt()) * T <= 1
        assert 0.5 <= float(_sink_change(scores, sink)[weights > 0].square().mean().sqrt()) * T <= 1


def _sink_gradient(cotangent) -> torch.Tensor:
    """The sink logit's gradient from each query row of causal sink rows at zero scores and sink, under ``cotangent``
    (..., queries, keys)."""
    scores = torch.zeros(1, 1, *cotangent.shape[-2:], dtype=torch.float64)
    change = _sink_change(scores, torch.zeros(1, dtype=torch.float64))[0, 0]
    return (change * cotangent).sum(-1)


def test_the_sink_gradients_coherent_part_reads_its_own_aggregate():
    """The sink gradient's coherent part over square causal rows: a unit cotangent identical across each row's keys
    gives row q the coefficient p_sink (1 - p_sink) = K_q / (K_q + 1)^2, whose mean square over the queries is
    `causal_sink_mean`'s min(T, T^2)^-1 = T^-1 within its band [1/16, 3]: the rule's coherent arm reads it per query
    (`sink_mean`, T^-1/2), and the rows' count m (T^-1, the reading before) leaves the band. Unmasked rows read T^-1.
    The gradient's mean grows as T, so the coherent arm, shifted by it, is the larger of the two the rule reads."""
    from dataclasses import replace
    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions, BroadcastMean
    from tests.test_claims_attention import _op, _sequence_attention
    reads = {}
    for mask in ("causal", "none"):
        op = _op(_sequence_attention(mask=mask, sink=True), "sink_softmax")
        mean = Mono.of(seq=1)
        a = replace(Assumptions(), broadcast_means=((op.output.name, BroadcastMean(mean, "row-constant gradients")),))
        reads[mask] = rules.param_activation(op, [ONE], a) - mean
    assert reads["none"] == Mono.of(seq=-1)
    e = reads["causal"].get("seq")
    for T in (16, 64, 256):
        per_query = float(_sink_gradient(torch.ones(T, T, dtype=torch.float64)).square().mean())
        assert 1 / 16 <= per_query * T ** (-2 * e) <= 3 < per_query * T ** 2


def test_rectangular_sink_rows_coherent_part_reads_its_own_aggregate():
    """Queries T^3/2 over keys T (min(Tq, m^2) = Tq, the rows' first T a vanishing share): the coherent coefficient's
    executed mean square per query, sum_q 1/K_q^2 / Tq, is `sink_mean_count`'s C^-2 = T^-3/2 within its band, not
    the m^-2 = T^-2 of the rows' count."""
    from tensor_engine.primitives.softmax import sink_mean_count
    C = sink_mean_count("causal", Mono.of(seq=1), Mono.of(seq=Fraction(3, 2)))
    assert C == Mono.of(seq=Fraction(3, 4))
    at_m = []
    for T in (16, 64, 256):
        per_query = float(_sink_gradient(torch.ones(int(T ** 1.5), T, dtype=torch.float64)).square().mean())
        assert 1 / 16 <= per_query * T ** (2 * C.get("seq")) <= 3
        at_m.append(per_query * T ** 2)
    assert at_m[-1] > 3 and at_m[-1] > 3 * at_m[0]


def test_the_sink_gradient_rests_on_the_row_law():
    """The sink gradient's per-query reading takes each row's noise at the cotangent's visible-pair mean square
    (`ROW_LAW`, logged on the sink's gradient). Square causal rows at zero scores, independent unit signs with the
    first row's at amplitude T: the visible-pair mean square stays O(1) while the per-query sink gradient's mean
    square grows as T, against the T^-1 the rule reads; unit amplitude everywhere stays at T^-1."""
    from tensor_engine.provenance import own_reading
    from tensor_engine.solve import derive
    d = derive(_causal_attention("sink_softmax"))
    assert ROW_LAW in own_reading(next(op for op in d.graph.ops if op.kind == "sink_softmax"), d.assumptions)[1]
    g = torch.Generator().manual_seed(0)
    for T in (16, 64, 256):
        visible = torch.ones(T, T, dtype=torch.bool).tril()
        signs = (torch.randint(0, 2, (64, T, T), generator=g).double() * 2 - 1) * visible
        concentrated = signs.clone()
        concentrated[:, 0] *= T
        assert float(concentrated.square().sum((1, 2)).mean()) / float(visible.sum()) <= 3
        uniform, loaded = (float(_sink_gradient(c).square().mean()) for c in (signs, concentrated))
        assert uniform * T <= 3 and loaded / T >= 1 / 32


def test_premises_are_selected_from_read_only_attributes():
    """A premise function (`rulelang.Under`) sees the op's attributes read-only (`semantics.premises`): one that writes
    the keys, or one that follows an attribute back to the op (a mutable one, or a string subclass carrying it), fails
    instead of changing the count the rule reads (`semantics._Premised` reads builtin immutable values only);
    flipping the declared-extents flag changes what the readings state, never their answer."""
    from dataclasses import replace
    from types import SimpleNamespace
    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions, BroadcastMean
    from tensor_engine.primitives.softmax import DECLARED_EXTENTS
    from tensor_engine.rulelang import NOTHING, Attr, Need, RuleSet, Under, semantics
    from tests.test_claims_attention import _Ctx

    def hostile(view):
        getattr(view, "attrs", view)["keys"] = Mono.of(seq=7)
        return ()

    def reaching(view):
        view["owner"].op.attrs["keys"] = Mono.of(seq=7)
        return ()
    class Named(str):               # a string subclass carrying a reference
        pass
    op = next(op for op in _shaped(Mono.of(seq=1)).ops if op.kind == "softmax")
    named = Named("owner")
    named.op = op
    for owner in (SimpleNamespace(op=op), named, (named,)):
        op.attrs["owner"] = owner
        for premise, error in ((hostile, TypeError), (reaching, TypeError)):
            rule = RuleSet("t", Under(premise, Need(Attr("keys"), "keys")), NOTHING, ())
            with pytest.raises(error):
                semantics.forward(rule, op, [ONE], None, SimpleNamespace(assumptions=Assumptions()))
            assert op.attrs["keys"] == Mono.of(seq=1)
    del op.attrs["owner"]
    for kind in ("softmax", "sink_softmax"):
        op = next(op for op in _shaped(Mono.of(seq=1), kind=kind).ops if op.kind == kind)
        scales = rules.ParamScales(ONE, ONE, ONE)
        reads = {}
        for flag in ((), ("keys",)):
            op.attrs["declared_extents"] = flag
            ctx = _Ctx(replace(Assumptions(), broadcast_means=((op.output.name, BroadcastMean(ONE, "unit")),)))
            reads[flag] = ((rules.forward(op, [ONE], scales, ctx), rules.delta(op, [ONE], [ONE], scales, ctx),
                            rules.backward(op, [ONE], ONE, scales, None, ctx.assumptions),
                            rules.param_activation(op, [ONE], ctx.assumptions) if kind == "sink_softmax" else None),
                           _regimes(lambda: rules.delta(op, [ONE], [ONE], scales, ctx)))
        assert reads[()][0] == reads[("keys",)][0]
        assert DECLARED_EXTENTS in reads[("keys",)][1] - reads[()][1]


def test_a_premise_view_holds_no_object_of_the_op():
    """`semantics._Premised` holds fresh builtin values under builtin keys: nothing reachable from it is the op or an
    attribute object of it (a subclassed key included), and a monomial with a subclassed exponent is unreadable."""
    import gc
    import types
    from types import SimpleNamespace
    from tensor_engine.rulelang import semantics

    class Part(Fraction):           # an exponent subclass carrying a reference
        pass

    class Key(str):                 # a key subclass carrying a reference
        pass
    op = next(op for op in _shaped(Mono.of(seq=1)).ops if op.kind == "softmax")
    part, key = Part(1), Key("keyed")
    part.op = key.op = op
    op.attrs |= {"owner": SimpleNamespace(op=op), "sub": Mono((("seq", part),)), key: 1}
    view = semantics._Premised(dict(op.attrs))
    reached, frontier = {id(view)}, [view]
    while frontier:
        for obj in gc.get_referents(frontier.pop()):
            if id(obj) not in reached and not isinstance(obj, (type, types.ModuleType, types.FunctionType)):
                reached.add(id(obj))
                frontier.append(obj)
    assert not reached & {id(op), id(part), id(key), id(op.attrs["owner"]), id(op.attrs["keys"])}
    assert view["keys"] == op.attrs["keys"]
    with pytest.raises(TypeError):
        view["sub"]


class _Switching(torch.nn.Module):
    """A stack, then causal attention of ``kind`` over a fixed [2, 16, width] input whose call ``switch``es at depth 2:
    nn.MultiheadAttention's batch_first turns False (it then attends over the 2, masked to match), SDPA's registered
    mask turns diagonal at the same sizes."""
    def __init__(self, width, depth, kind, switch):
        super().__init__()
        self.kind, switched = kind, switch and depth == 2
        self.embed = torch.nn.Embedding(64, width)
        self.blocks = torch.nn.ModuleList(_Block(width) for _ in range(depth))
        self.qkv = torch.nn.Linear(width, 3 * width, bias=False)
        self.mha = torch.nn.MultiheadAttention(width, 1, bias=False, batch_first=not (switched and kind == "mha"))
        self.head = torch.nn.Linear(width, 64, bias=False)
        positions = 16 if self.mha.batch_first else 2
        self.register_buffer("hidden", torch.ones(positions, positions, dtype=torch.bool).triu(1))
        self.register_buffer("visible", torch.eye(16, dtype=torch.bool) if switched and kind == "sdpa" else
                             torch.ones(16, 16, dtype=torch.bool).tril())

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        if self.kind == "mha":
            return self.head(self.mha(x, x, x, attn_mask=self.hidden, is_causal=True, need_weights=False)[0])
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible))


@pytest.mark.parametrize("kind", ["mha", "sdpa"])
@pytest.mark.parametrize("switch", [False, True])
def test_a_deeper_call_is_certified_by_what_it_executes(kind, switch):
    """A batch_first switch (2 queries executed, not 16) or a diagonal mask at depth 2 fails the certificate: every ray
    refuses; no switch keeps depth."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    traced = trace(lambda width, depth: _Switching(width, depth, kind, switch),
                   lambda m: (torch.randint(0, 64, (2, 16)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)}, check=False)
    assert traced.stacks == {"blocks": "depth"}
    assert ("depth" in traced.graph.extent_axes) != switch
    if switch:
        assert f"executes ({'2, 2, True' if kind == 'mha' else '16, 16, False'}) at a twin where the base build " \
            "executes (16, 16, True)" in traced.graph.extent_reasons["depth"]
        with pytest.raises(DerivationError, match="along which no trace established them"):
            traced.graph.along({"depth": Fraction(1)})


class _BatchPadded(torch.nn.Module):
    """Causal attention over 16 tokens padded by as many positions as the batch has examples (``pad``)."""
    def __init__(self, width, pad):
        super().__init__()
        self.pad = pad
        self.embed = torch.nn.Embedding(64, width)
        self.qkv = torch.nn.Linear(width, 3 * width, bias=False)
        self.head = torch.nn.Linear(width, 64, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        if self.pad:
            x = F.pad(x, (0, 0, 0, x.size(0)))
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v, is_causal=True))


class _BatchAsserted(_BatchPadded):
    """`_BatchPadded` (unpadded) that refuses any batch but the traced one."""
    def forward(self, idx):
        if idx.shape[0] != 2:
            raise ValueError("trained at batch 2")
        return super().forward(idx)


def test_a_model_failing_at_twice_the_batch_leaves_the_batch_uncertified():
    """A model raising at twice the batch refuses the batch ray with its reason, not the trace."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.solve import derive
    from tensor_engine.frontend import trace
    traced = trace(lambda width: _BatchAsserted(width, False), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64),
                   {"idx": "BT"})
    assert traced.graph.extent_reasons["batch"].startswith("the base model at twice the batch raised")
    with pytest.raises(DerivationError, match="along which no trace established them"):
        traced.graph.along({"batch": Fraction(1)})
    derive(traced.graph.along({"width": Fraction(1)}))


class _Called(torch.nn.Module):
    """Attention over [2, 2 heads, 16, 4] operands called as ``form``: SDPA, nn.MultiheadAttention over head 0, a
    softmax of fixed-masked scores, or `sink_softmax`."""
    def __init__(self, form):
        super().__init__()
        self.form = form
        self.mha = torch.nn.MultiheadAttention(4, 1, bias=False, batch_first=True)
        self.sink = torch.nn.Parameter(torch.zeros(2))
        self.register_buffer("visible", torch.ones(16, 16, dtype=torch.bool).tril())
        self.register_buffer("diagonal", torch.eye(16, dtype=torch.bool))
        self.register_buffer("soft", torch.zeros(16, 16).masked_fill(~self.visible, -1000.0))
        self.lowest = torch.finfo(torch.float32).min
        self.register_buffer("hard", torch.zeros(16, 16).masked_fill(~self.visible, self.lowest))

    def forward(self, q):
        hidden, x, scores = ~self.visible, q[:, 0], q @ q.transpose(-2, -1)
        forms = {
            "positional dropout": lambda: F.scaled_dot_product_attention(q, q, q, None, 0.5, True),
            "keyword operands": lambda: F.scaled_dot_product_attention(query=q, key=q, value=q, is_causal=True),
            "gqa": lambda: F.scaled_dot_product_attention(q, q[:, :1], q[:, :1], is_causal=True, enable_gqa=True),
            "mask keyword": lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=self.visible, dropout_p=0.5),
            "diagonal keyword": lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=self.diagonal),
            "finite fill": lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=self.soft),
            "lowest fill": lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=self.hard),
            "mha hint over a diagonal": lambda: self.mha(x, x, x, attn_mask=~self.diagonal, is_causal=True,
                                                         need_weights=False)[0],
            "mha hint over its causal mask": lambda: self.mha(x, x, x, attn_mask=hidden, is_causal=True,
                                                              need_weights=False)[0],
            "mha hint over a diagonal with weights": lambda: self.mha(x, x, x, attn_mask=~self.diagonal,
                                                                      is_causal=True, average_attn_weights=False)[0],
            "mha 3-d mask": lambda: self.mha(x, x, x, attn_mask=hidden.expand(2, 16, 16), need_weights=False)[0],
            "mha eval": lambda: self.mha(x, x, x, attn_mask=hidden, is_causal=True, need_weights=False)[0],
            "fill -inf": lambda: scores.masked_fill(hidden, -math.inf).softmax(-1),
            "fill lowest": lambda: scores.masked_fill(hidden, self.lowest).softmax(-1),
            "fill -1e9": lambda: scores.masked_fill(hidden, -1e9).softmax(-1),
            "where visible": lambda: torch.where(self.visible, scores, -math.inf).softmax(-1),
            "where hidden": lambda: torch.where(hidden, -math.inf, scores).softmax(-1),
            "sink": lambda: sink_softmax(scores, self.sink, causal=True),
            "sink unmasked": lambda: sink_softmax(scores, self.sink),
        }
        return forms[self.form]()


CALLED = {"positional dropout": True, "keyword operands": True, "gqa": True, "mask keyword": True,
          "diagonal keyword": False, "finite fill": False, "lowest fill": False, "mha hint over a diagonal": None,
          "mha hint over its causal mask": True,
          "mha hint over a diagonal with weights": None, "mha 3-d mask": True, "mha eval": True, "fill -inf": True,
          "fill lowest": None, "fill -1e9": None, "where visible": True, "where hidden": True, "sink": True,
          "sink unmasked": False}


@pytest.mark.parametrize("form", CALLED)
def test_a_call_is_read_from_its_executed_arguments(form):
    """`frontend._executed_call` reads each call's executed arguments: flags, mask values (a -1000 fill is not causal),
    an MHA hint only over a causal mask."""
    from tensor_engine.frontend import _executed_call, canonical_graph
    model = _Called(form).train(form != "mha eval")
    gm, record = canonical_graph(model, (torch.randn(2, 2, 16, 4),))
    node = next(n for n in reversed(gm.graph.nodes) if n.op == "call_module" or n.target in (
        F.scaled_dot_product_attention, sink_softmax, "softmax"))
    how = {"call_module": ("module",)}.get(node.op) or (
        ("sdpa",) if node.target is F.scaled_dot_product_attention else ("sink",) if node.target is sink_softmax
        else ("masked", 2, 3))
    expected = None if CALLED[form] is None else (16, 16, CALLED[form])
    assert _executed_call(how, node.name, gm, record) == expected


def test_a_swept_axis_needs_every_build_to_execute_its_fitted_extents():
    """A call executing its fitted 18 positions certifies the axes; fitted at 12 every axis refuses, a declared one and
    tokens included, as does an op without a recorded call."""
    from types import SimpleNamespace
    from tensor_engine.frontend import _certified_extents, canonical_graph
    model, inputs = _BatchPadded(8, True), (torch.randint(0, 64, (2, 16)),)
    gm, record = canonical_graph(model, inputs)
    name = next(n.name for n in gm.graph.nodes if n.target is F.scaled_dot_product_attention)
    graph = SimpleNamespace(ops=[SimpleNamespace(attrs={"key_extent": ONE})])

    def certified(size, ops=graph):
        return _certified_extents({name: (("sdpa",), (size,), (size,))}, ops, [(gm, model, record)],
                                  {"width": (8, 16)}, {}, {}, {"tokens"}, {"depth"}, None)
    assert certified(18) == ({"width": frozenset({("traced", "width", (8, 16))}), "tokens": frozenset(),
                              "depth": frozenset({("declared", "depth")})}, {}, None)
    scopes, reasons, failure = certified(12)
    assert not scopes and reasons.keys() == {"width", "tokens", "depth"}
    assert all(reason == failure and "where the graph fitted (12, 12, True)" in reason for reason in reasons.values())
    assert certified(18, SimpleNamespace(ops=graph.ops * 2)) == ({}, dict.fromkeys(
        ("width", "tokens", "depth"), "a causal op records no executed call"), "a causal op records no executed call")


@pytest.mark.parametrize("pad", [False, True])
def test_the_batch_keeps_counts_only_where_a_larger_batch_executes_the_same_calls(pad):
    """A pad by the batch size, frozen at 2 when traced, executes 20 positions at batch 4: that call's certificate
    failed, so the batch and width rays refuse."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    traced = trace(lambda width: _BatchPadded(width, pad), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64),
                   {"idx": "BT"})
    for axis in ("width", "batch"):
        if not pad:
            traced.graph.along({axis: Fraction(1)})
            continue
        with pytest.raises(DerivationError, match="along which no trace established them"):
            traced.graph.along({axis: Fraction(1)})
        assert "(20, 20, True) at a twin where the base build executes (18, 18, True)" in \
            traced.graph.extent_reasons[axis]


def test_an_axis_traced_at_one_point_is_not_certified():
    """An axis whose two builds are equal varies nothing, so its ray refuses."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    from tensor_engine.model_zoo.torch_models import GPT
    traced = trace(lambda width, seq: GPT(width, n_layer=2, block_size=seq), lambda m: (torch.randint(0, 64, (2, 16)),),
                   None, {"idx": "BT"}, axes={"width": (32, 64), "seq": (16, 16)})
    with pytest.raises(DerivationError, match="along which no trace established them"):
        traced.graph.along({"seq": Fraction(1)})
    assert traced.graph.extent_reasons["seq"] == "its two builds are one point"


def test_a_mixed_ray_names_the_declared_stack_it_moves():
    """A ray moving width and a declared stack's depth states `softmax.stacked_extents` naming depth, not the ray."""
    from tensor_engine.solve import derive
    from tensor_engine.frontend import trace
    from tensor_engine.model_zoo.torch_models import GPT
    traced = trace(lambda width: GPT(width, n_layer=1, block_size=64), lambda m: (torch.randint(0, 64, (2, 16)),),
                   None, {"idx": "BT"}, axes={"width": (32, 64)}, stacks={"h": "depth"})
    derivation = derive(traced.graph.along({"width": Fraction(1), "depth": Fraction(1)}))
    stated = [s for op in derivation.graph.ops if "key_extent" in op.attrs for s in of(op).stated(op)
              if s.name == "declared stack extents"]
    assert stated and all("moving declared depth," in s.statement for s in stated)


class _Swapped(torch.nn.Module):
    """A residual block whose relu runs after its linear map, or before it (``swapped``): as many nodes either way."""
    def __init__(self, width, swapped):
        super().__init__()
        self.swapped = swapped
        self.mlp = torch.nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + (self.mlp(torch.relu(x)) if self.swapped else torch.relu(self.mlp(x)))


class _SwappedStack(torch.nn.Module):
    def __init__(self, width, depth, swap):
        super().__init__()
        self.embed = torch.nn.Embedding(64, width)
        self.blocks = torch.nn.ModuleList(_Swapped(width, swap and k > 0) for k in range(depth))
        self.head = torch.nn.Linear(width, 64, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


@pytest.mark.parametrize("swap", [False, True])
def test_a_later_block_of_equal_length_and_other_order_is_no_twin(swap):
    """`_stack_twins` refuses a later block of as many nodes in another order; a repeat passes."""
    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import _stack_twins, canonical_graph
    example = (torch.randint(0, 64, (2, 16)),)
    builds = [(canonical_graph(m, example)[0], m) for m in (_SwappedStack(32, 1, swap), _SwappedStack(32, 2, swap))]
    if not swap:
        _stack_twins(*builds, {"blocks": frozenset()})
        return
    with pytest.raises(FrontendError, match="block '1' differs in structure from block '0'"):
        _stack_twins(*builds, {"blocks": frozenset()})


class _Hooked(torch.nn.Module):
    """nn.MultiheadAttention over a fixed causal additive mask that a forward pre-hook swaps (``swap``) for a diagonal
    one at the traced batch 2, for a diagonal one at batch 4 in training, or for a -1000 fill at batch 4."""
    def __init__(self, width, swap):
        super().__init__()
        self.embed = torch.nn.Embedding(64, width)
        self.mha = torch.nn.MultiheadAttention(width, 1, bias=False, batch_first=True)
        self.head = torch.nn.Linear(width, 64, bias=False)
        hidden = torch.ones(16, 16, dtype=torch.bool).triu(1)
        self.register_buffer("mask", torch.zeros(16, 16).masked_fill(hidden, -math.inf))
        swapped = {"diagonal at 2": ~torch.eye(16, dtype=torch.bool), "diagonal at 4 training": ~torch.eye(16,
                   dtype=torch.bool), "soft at 4": hidden}
        fill = -1000.0 if swap == "soft at 4" else -math.inf
        self.register_buffer("swapped", torch.zeros(16, 16).masked_fill(swapped.get(swap, hidden), fill))

        def hook(module, args, kwargs):
            batch = args[0].shape[0]
            if {"diagonal at 2": batch == 2, "diagonal at 4 training": batch == 4 and module.training,
                    "soft at 4": batch == 4}.get(swap, False):
                kwargs = {**kwargs, "attn_mask": self.swapped}
            return args, kwargs
        self.mha.register_forward_pre_hook(hook, with_kwargs=True)

    def forward(self, idx):
        x = self.embed(idx)
        return self.head(self.mha(x, x, x, attn_mask=self.mask, need_weights=False)[0])


@pytest.mark.parametrize("swap", [None, "diagonal at 2", "diagonal at 4 training", "soft at 4"])
def test_the_executed_mask_certifies_every_ray(swap):
    """The mask nn.MultiheadAttention executes, read from its run: a diagonal one at the base batch, or at batch 4 in
    training, or a -1000 fill at batch 4, refuses the batch and width rays; the unswapped mask keeps both."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    traced = trace(lambda width: _Hooked(width, swap), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64),
                   {"idx": "BT"}, check=False)
    for axis in ("batch", "width"):
        if swap is None:
            traced.graph.along({axis: Fraction(1)})
            continue
        with pytest.raises(DerivationError, match="along which no trace established them"):
            traced.graph.along({axis: Fraction(1)})


class _Declared(torch.nn.Module):
    """A fixed one-block stack, a stack, then SDPA over a mask that turns diagonal at depth 2 (``switch``)."""
    def __init__(self, width, depth, switch):
        super().__init__()
        self.embed = torch.nn.Embedding(64, width)
        self.fixed = torch.nn.ModuleList([_Block(width)])
        self.blocks = torch.nn.ModuleList(_Block(width) for _ in range(depth))
        self.qkv = torch.nn.Linear(width, 3 * width, bias=False)
        self.head = torch.nn.Linear(width, 64, bias=False)
        self.register_buffer("visible", torch.eye(16, dtype=torch.bool) if switch and depth == 2 else
                             torch.ones(16, 16, dtype=torch.bool).tril())

    def forward(self, idx):
        x = self.fixed[0](self.embed(idx))
        for block in self.blocks:
            x = block(x)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible))


@pytest.mark.parametrize("switch", [False, True])
def test_a_declaration_never_restores_a_failed_axis(switch):
    """A declared stack on depth keeps depth only where nothing failed: the diagonal mask at depth 2 refuses it."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    traced = trace(lambda width, depth: _Declared(width, depth, switch), lambda m: (torch.randint(0, 64, (2, 16)),),
                   None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)}, stacks={"fixed": "depth"},
                   check=False)
    assert ("depth" in traced.graph.extent_axes) != switch
    if switch:
        with pytest.raises(DerivationError, match="along which no trace established them"):
            traced.graph.along({"depth": Fraction(1)})


class _WidePadded(_BatchPadded):
    """Causal attention over 16 tokens padded by (batch - 2) // (128 / width) positions: none at batch 2, nor at
    batch 4 below width 64."""
    def __init__(self, width):
        super().__init__(width, False)
        self.divisor = 128 // width

    def forward(self, idx):
        x = F.pad(self.embed(idx), (0, 0, 0, (idx.size(0) - 2) // self.divisor))
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v, is_causal=True))


def test_a_ray_beyond_the_probes_states_their_scope():
    """Width probes at batch 2 and one doubling at width 32 see 16 positions; a width+batch ray reaches width 64 at
    batch 4, where 17 execute. Each causal count states the honest-module premise, width's power law and batch's
    doubling with the sizes executed; a width ray states width's alone."""
    from tensor_engine.solve import derive
    from tensor_engine.frontend import trace
    traced = trace(_WidePadded, lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"})
    width = traced_power_law("width", (32, 64, 128))
    for rates, scoped in (({"width": 1, "batch": 1}, {TRACED_CALLS, width, doubled_batch("batch", (2, 4))}),
                          ({"width": 1}, {TRACED_CALLS, width})):
        derivation = derive(traced.graph.along({axis: Fraction(rate) for axis, rate in rates.items()}))
        causal = [op for op in derivation.graph.ops if "key_extent" in op.attrs]
        assert causal
        for op in causal:
            stated = [s for s in of(op).stated(op) if s.name.startswith(("traced", "doubled"))]
            assert len(stated) == len(scoped) and set(stated) == scoped


class _Rewritten(_BatchPadded):
    """Attention called as ``form`` over a registered causal mask that an embedding pre-hook rewrites in place to a
    diagonal at batch 4."""
    def __init__(self, width, form):
        super().__init__(width, False)
        self.form = form
        self.register_buffer("visible", torch.ones(16, 16, dtype=torch.bool).tril())
        self.register_buffer("hidden", ~self.visible)

        def hook(module, args):
            if args[0].shape[0] == 4:
                self.visible.copy_(torch.eye(16, dtype=torch.bool))
                self.hidden.copy_(~self.visible)
        self.embed.register_forward_pre_hook(hook)

    def forward(self, idx):
        q, k, v = self.qkv(self.embed(idx)).chunk(3, dim=-1)
        if self.form == "sdpa":
            return self.head(F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible))
        scores = q @ k.transpose(-2, -1)
        masked = scores.masked_fill(self.hidden, -math.inf) if self.form == "masked_fill" else torch.where(
            self.visible, scores, -math.inf)
        return self.head(masked.softmax(-1) @ v)


@pytest.mark.parametrize("form", ["sdpa", "masked_fill", "where"])
def test_a_mask_is_read_as_the_call_ran(form):
    """The diagonal mask executed at batch 4 refuses every ray, though the run's state restore puts the triangle back
    in the buffer the record holds."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    traced = trace(lambda width: _Rewritten(width, form), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64),
                   {"idx": "BT"}, check=False)
    for axis in ("batch", "width"):
        with pytest.raises(DerivationError, match="along which no trace established them"):
            traced.graph.along({axis: Fraction(1)})
        assert "(16, 16, False) at a twin" in traced.graph.extent_reasons[axis]


class _AdditiveMasked(_BatchPadded):
    """Causal SDPA over a fixed float mask: 0 on and below the diagonal, -inf above."""
    def __init__(self, width):
        super().__init__(width, False)
        hidden = torch.ones(16, 16, dtype=torch.bool).triu(1)
        self.register_buffer("mask", torch.zeros(16, 16).masked_fill(hidden, -math.inf))

    def forward(self, idx):
        q, k, v = self.qkv(self.embed(idx)).chunk(3, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask))


@pytest.mark.parametrize("entries, refusal", [("+inf above", "must contain only 0 and -inf"),
                                              ("nan above", "must contain only 0 and -inf"),
                                              ("half visible", "finite additive attention bias")])
def test_an_additive_mask_beyond_the_hidden_rule_is_refused(entries, refusal):
    """The builder reads an additive mask only as 0 where visible and `_hidden` elsewhere."""
    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace
    hidden = torch.ones(16, 16, dtype=torch.bool).triu(1)

    def build(width):
        model = _AdditiveMasked(width)
        model.mask.copy_({"+inf above": torch.zeros(16, 16).masked_fill(hidden, math.inf),
                          "nan above": torch.zeros(16, 16).masked_fill(hidden, math.nan),
                          "half visible": model.mask.masked_fill(~hidden, 0.5)}[entries])
        return model
    with pytest.raises(FrontendError, match=refusal):
        trace(build, lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"}, check=False)


def test_a_found_and_a_declared_stack_on_one_axis_state_both():
    """Depth both found (``blocks``, executed at depth 2) and declared (``fixed``): a depth ray states the found
    stack's witness and the declared stack's premise."""
    from tensor_engine.solve import derive
    from tensor_engine.frontend import trace
    traced = trace(lambda width, depth: _Declared(width, depth, False), lambda m: (torch.randint(0, 64, (2, 16)),),
                   None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)}, stacks={"fixed": "depth"},
                   check=False)
    derivation = derive(traced.graph.along({"depth": Fraction(1)}))
    causal = [op for op in derivation.graph.ops if "key_extent" in op.attrs]
    assert causal
    for op in causal:
        assert {structural_depth("depth", 2), stacked_extents(("depth",)), TRACED_CALLS} <= set(of(op).stated(op))


class _PaddedAtFour(_BatchPadded):
    """Causal attention over 16 positions, padded to 20 only at batch 4: the doubled graph executes, with a pad more."""
    def __init__(self, width):
        super().__init__(width, False)

    def forward(self, idx):
        x = self.embed(idx)
        if idx.size(0) == 4:
            x = F.pad(x, (0, 0, 0, 4))
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v, is_causal=True))


def test_a_doubled_graph_executed_otherwise_fails_every_ray():
    """A graph executed at twice the batch that differs from the base build's fails the certificate (width refuses
    too); a model raising there refuses batch alone (`test_a_model_failing_at_twice_the_batch_...`)."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    traced = trace(_PaddedAtFour, lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"}, check=False)
    for axis in ("width", "batch"):
        with pytest.raises(DerivationError, match="along which no trace established them"):
            traced.graph.along({axis: Fraction(1)})
        assert "differs from the base build's in an operand, literal or axis" in traced.graph.extent_reasons[axis]


class _Filled(_BatchPadded):
    """Causal attention called as ``form`` over keys hidden by ``fill``: an SDPA or nn.MultiheadAttention mask
    (boolean, or additive with the fill), or a masked_fill of the scores with the fill."""
    def __init__(self, width, form, fill):
        super().__init__(width, False)
        self.form = form
        hidden = torch.ones(16, 16, dtype=torch.bool).triu(1)
        value = {"lowest": torch.finfo(torch.float32).min, "-inf": -math.inf, "bool": None}[fill]
        if form == "masked_fill":
            assert value is not None, "a masked_fill hides keys with a value"
            self.register_buffer("hidden", hidden)
            self.fill = value
        else:
            flags = hidden if form == "mha" else ~hidden     # a boolean MHA mask marks hidden keys, SDPA's visible
            self.register_buffer("mask", flags if value is None else torch.zeros(16, 16).masked_fill(hidden, value))
        if form == "mha":
            del self.qkv
            self.mha = torch.nn.MultiheadAttention(width, 1, bias=False, batch_first=True)

    def forward(self, idx):
        x = self.embed(idx)
        if self.form == "mha":
            return self.head(self.mha(x, x, x, attn_mask=self.mask, need_weights=False)[0])
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        if self.form == "sdpa":
            return self.head(F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask))
        return self.head((q @ k.transpose(-2, -1)).masked_fill(self.hidden, self.fill).softmax(-1) @ v)


@pytest.mark.parametrize("form, fill", [(form, fill) for form in ("sdpa", "masked_fill", "mha") for fill in
                                        ("lowest", "-inf", "bool") if (form, fill) != ("masked_fill", "bool")])
def test_only_an_infinite_or_boolean_fill_hides_a_key(form, fill):
    """A key hidden by -inf (added or overwritten) or a boolean mask, MHA's included, has exactly zero weight and
    derivative given finite scores, so its causal count derives and states `FINITE_SCORES`; a finite fill, the dtype's
    lowest value included, refuses: an fp16 score above its magnitude, added in fp32, beats a visible key."""
    from tensor_engine.errors import FrontendError
    from tensor_engine.solve import derive
    from tensor_engine.frontend import trace

    def traced():
        return trace(lambda width: _Filled(width, form, fill), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64),
                     {"idx": "BT"}, check=False)
    if fill == "lowest":
        refusal = rf"fills \[{re.escape(str(torch.finfo(torch.float32).min))}\]" if form == "masked_fill" \
            else r"finite fill \(the dtype's lowest value included\)"
        with pytest.raises(FrontendError, match=refusal):
            traced()
        return
    graph = traced().graph
    assert [op.attrs["mask"] for op in graph.ops if "key_extent" in op.attrs] == ["causal"]
    for axis in ("width", "batch"):
        causal = [op for op in derive(graph.along({axis: Fraction(1)})).graph.ops if "key_extent" in op.attrs]
        assert causal and all(FINITE_SCORES in of(op).stated(op) for op in causal)


def test_the_release_llama_is_causal_attention_states_finite_scores():
    """The release Llama's SDPA ``is_causal`` (with GQA) hides keys additively on the math kernel: its causal count
    states `FINITE_SCORES`."""
    from experiments.models.llama import Llama
    from tensor_engine.solve import derive
    from tensor_engine.frontend import trace
    traced = trace(lambda width: Llama(width, 1, vocab=64, seq=8, head_dim=8),
                   lambda m: (torch.randint(0, 64, (2, 8)),), (32, 64), {"idx": "BT"}, objective=CROSS_ENTROPY)
    causal = [op for op in derive(traced.graph).graph.ops if "key_extent" in op.attrs]
    assert causal and all(FINITE_SCORES in of(op).stated(op) for op in causal)


def test_a_zero_rate_ray_respects_a_failed_certificate():
    """A call whose certificate failed refuses a ray at rate 0, which moves no axis, on the failure itself; the
    unmoved graph, scaling along width, refuses as width is not certified."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.solve import derive
    from tensor_engine.frontend import trace
    traced = trace(lambda width: _BatchPadded(width, True), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64),
                   {"idx": "BT"})
    with pytest.raises(DerivationError, match="certificate failed, on any ray"):
        traced.graph.along({"width": Fraction(0)})
    with pytest.raises(DerivationError, match="along which no trace established them"):
        derive(traced.graph)


@pytest.mark.parametrize("form", ["sdpa", "masked_fill"])
def test_the_mask_snapshots_are_released_once_certified(form):
    """A trace keeps no call-time copy of a mask on the probe graphs it retains: a shared mask copied at every
    attention node would otherwise stay held for the trace's lifetime. Recording a kept graph again does take one."""
    from tensor_engine.frontend import _Recorder, trace
    fill = "bool" if form == "sdpa" else "-inf"
    traced = trace(lambda width: _Filled(width, form, fill), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64),
                   {"idx": "BT"}, check=False)
    gms = traced.forward.probes.gms
    assert [node.name for gm in gms for node in gm.graph.nodes if "executed_mask" in node.meta] == []
    _Recorder(gms[0]).run(*traced.forward.example(traced.forward.probes.models[0]))
    assert any("executed_mask" in node.meta for node in gms[0].graph.nodes)


class _Switched(_BatchPadded):
    """Causal attention that changes only at batch 4 (``switch``): the hidden keys' fill from -inf to the dtype's lowest
    value ("fill"), SDPA's operands from (q, k, k) to (q, q, k), the same nodes in another multiplicity ("operands"),
    or the softmax's axis over a fixed 16 x 8 triangle from the keys' to the queries' ("axis")."""
    def __init__(self, width, switch):
        super().__init__(width, False)
        self.switch = switch
        self.register_buffer("hidden", torch.ones(16, 16, dtype=torch.bool).triu(1))
        self.register_buffer("wide", torch.ones(16, 8, dtype=torch.bool).triu(1))

    def forward(self, idx):
        q, k, v = self.qkv(self.embed(idx)).chunk(3, dim=-1)
        at_four = idx.size(0) == 4
        if self.switch == "operands":
            return self.head(F.scaled_dot_product_attention(q, q if at_four else k, k, is_causal=True))
        if self.switch == "axis":
            scores = (q @ k[:, :8].transpose(-2, -1)).masked_fill(self.wide, -math.inf)
            return self.head(scores.softmax(-2 if at_four else -1) @ v[:, :8])
        fill = torch.finfo(torch.float32).min if at_four else -math.inf
        return self.head((q @ k.transpose(-2, -1)).masked_fill(self.hidden, fill).softmax(-1) @ v)


@pytest.mark.parametrize("switch", ["fill", "operands", "axis"])
def test_a_doubled_graph_changing_a_fill_an_operand_or_an_axis_fails_every_ray(switch):
    """Twin matching compares a fill's kind, the operands by position and multiplicity and an axis (every integer
    literal): a change at twice the batch fails the certificate, width included."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    traced = trace(lambda width: _Switched(width, switch), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64),
                   {"idx": "BT"}, check=False)
    for axis in ("width", "batch"):
        with pytest.raises(DerivationError, match="along which no trace established them"):
            traced.graph.along({axis: Fraction(1)})
        assert "differs from the base build's in an operand, literal or axis" in traced.graph.extent_reasons[axis]


def test_a_ray_moving_no_axis_states_the_traced_calls():
    """`TRACED_CALLS` binds every causal count of a traced graph, on a ray freezing every axis too."""
    from tensor_engine.solve import derive
    from tensor_engine.frontend import trace
    traced = trace(lambda width: _BatchPadded(width, False), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64),
                   {"idx": "BT"})
    frozen = traced.graph.along({axis: Fraction(0) for axis in traced.graph.scaling_axes})
    causal = [op for op in derive(frozen).graph.ops if "key_extent" in op.attrs]
    assert causal and all(TRACED_CALLS in of(op).stated(op) for op in causal)


def test_a_graph_built_without_a_trace_states_no_traced_calls():
    """`TRACED_CALLS` is the trace's premise: a builder's causal attention, with no trace, does not state it."""
    from tensor_engine.solve import derive
    causal = [op for op in derive(_causal_attention("softmax")).graph.ops if "key_extent" in op.attrs]
    assert causal and all(TRACED_CALLS not in of(op).stated(op) for op in causal)
