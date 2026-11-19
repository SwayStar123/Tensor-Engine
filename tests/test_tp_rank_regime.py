"""`tp.compare` refuses a derivation whose counted rank grows, which the limit's fixed batch does not realise (fuzz
report V5); the rank read at the limit's own counts compares and agrees."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import MUON, Mono, derive_for, parameterize
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.model_zoo.models import mlp
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp import compare as C
from tensor_engine.validate import at_measurement

from .tp_checks import growing_rank
from tensor_engine.errors import LimitRefusal

BASE = {"in": 8, "hidden": 16, "out": 8}
TOKENS, TARGETS = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])


def _derive(graph, optimizer):
    return derive_for(graph, optimizer, init_independent_of=("depth",))


def _compare(graph, d, optimizer):
    return C.compare(graph, d, parameterize(d, optimizer), optimizer.with_base(eps=BASE_EPS), BASE, TOKENS, TARGETS, 2,
                     base_lr=0.02, virtual=32, sample=128)


def _assert_refused(graph, d, optimizer):
    expected = growing_rank(graph, optimizer)
    assert expected and set(C.rank_regime_mismatches(d)) == set(expected)
    with pytest.raises(LimitRefusal, match="rank regime mismatch") as refused:
        _compare(graph, d, optimizer)
    assert all(f"{name}: counted rank r^{e}," in str(refused.value) for name, e in expected.items()), refused.value
    return expected


@pytest.mark.parametrize("rank", ["full", Mono.of(width=Fraction(1, 2))], ids=["full", "sqrt-width"])
def test_growing_counted_rank_is_refused(rank):
    graph = mlp(depth=2)
    optimizer = Chain(Orthogonal(rank=rank), "muon")
    _assert_refused(graph, _derive(graph, optimizer), optimizer)


def test_refusal_keeps_the_v5_rows_out(monkeypatch):
    """With the check planted off, exactly the refused parameters' update rows disagree at every step: the engine's
    order the full-rank derivation's, the limit's the rank-one derivation's."""
    graph = mlp(depth=2)
    d, one = _derive(graph, MUON), _derive(graph, MUON.with_settings(rank="one"))
    expected = _assert_refused(graph, d, MUON)
    monkeypatch.setattr(C, "rank_regime_mismatches", lambda derivation, ratios=None: {})
    bad = [r for r in _compare(graph, d, MUON) if r.verdict != "agree" and r.kind != "convention"]
    assert {(r.quantity, r.name, r.step, r.engine, r.tp) for r in bad} == {
        ("update", name, t, C.scalar_exp(d.params[name].mu), C.scalar_exp(one.params[name].mu))
        for name in expected for t in (1, 2)}
    assert all(r.verdict.startswith("TP smaller") for r in bad)


def test_rank_read_at_the_limits_counts_agrees_on_the_update_rows():
    """Counts declared at the limit's (`at_measurement`) and rank "auto": no mismatch, every update row agrees with the
    derivation's order, which differs from the full-rank one exactly where that rank grows."""
    graph = at_measurement(mlp(depth=2), BASE, {}, batch=TOKENS.shape[0], seq=TOKENS.shape[1])
    optimizer = MUON.with_settings(rank="auto")
    d, full = _derive(graph, optimizer), _derive(graph, MUON)
    assert C.rank_regime_mismatches(d) == {}
    rows = [r for r in _compare(graph, d, optimizer) if r.quantity == "update"]
    trained = {name for name, r in d.params.items() if r.mu is not None}
    assert {(r.name, r.step) for r in rows} == {(name, t) for name in trained for t in (1, 2)}
    assert all(r.verdict == "agree" and r.tp == r.engine == C.scalar_exp(d.params[r.name].mu) for r in rows), rows
    moved = {name for name in trained if C.scalar_exp(d.params[name].mu) != C.scalar_exp(full.params[name].mu)}
    assert moved == set(growing_rank(graph, MUON))
