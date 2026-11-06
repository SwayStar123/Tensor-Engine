"""`tp.compare` against a derivation in another gradient-rank regime than the limit's fixed batch (fuzz report V5):
refused with the reason, never reported as a disagreement; the derivation read at the limit's own counts agrees."""
import pytest
import torch

from tensor_engine import MUON, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp import compare as C
from tensor_engine.validate import at_measurement

BASE = {"in": 8, "hidden": 16, "out": 8}
TOKENS, TARGETS = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])


def growing_rank(graph, optimizer) -> set[str]:
    """The trained matrices whose transform counts a rank min(R, fan_in, fan_out) growing with the width, read off the
    transforms (`Orthogonal.counted`), not off the derivation's assumptions `rank_regime_mismatches` reads."""
    geometry = param_geometry(graph)
    out = set()
    for name, p in graph.params.items():
        if p.trainable and p.is_matrix:
            g = geometry[name]
            if optimizer.transform_for(p, g).counted(g.read_fan_in, g.fan_out).get("width") != 0:
                out.add(name)
    return out


def _compare(graph, d, optimizer):
    return C.compare(graph, d, parameterize(d, optimizer), optimizer, BASE, TOKENS, TARGETS, 2, base_lr=0.02,
                     base_eps=BASE_EPS, virtual=32, sample=128)


def test_full_rank_derivation_against_the_fixed_batch_limit_is_refused(monkeypatch):
    """Muon's default rank "full" counts r ~ n for the hidden matrix; the limit's R <= t B P is fixed. `compare` refuses
    naming those parameters (a NotImplementedError: the limit's declared gap, which the fuzzer's adapter triages as
    unsupported, not as a disagreement).
    With the check planted off, the same run reports exactly those parameters' update rows as real TP-smaller rows (the
    V5 symptom), so the check is what keeps them out."""
    graph = mlp(depth=2)
    d = derive_for(graph, MUON, init_independent_of=("depth",))
    expected = growing_rank(graph, MUON)
    assert expected and set(C.rank_regime_mismatches(d)) == expected
    with pytest.raises(NotImplementedError, match="rank regime mismatch") as refused:
        _compare(graph, d, MUON)
    assert all(f"{name}: the derivation reads rank full" in str(refused.value) for name in expected)

    monkeypatch.setattr(C, "rank_regime_mismatches", lambda derivation, ratios=None: {})
    bad = [r for r in _compare(graph, d, MUON) if r.verdict != "agree"]
    assert {(r.quantity, r.name) for r in bad} == {("update", name) for name in expected}
    assert all(r.verdict.startswith("TP smaller") and r.tp < r.engine for r in bad)


def test_rank_read_at_the_limits_counts_agrees_on_the_update_rows():
    """The same graph with the limit's counts declared (`at_measurement`: base sizes, B P uses per step) and Muon's rank
    read there (rank "auto"): no parameter is in another regime, and every update row agrees with the derivation's
    update order, where the full-rank derivation's differs."""
    graph = at_measurement(mlp(depth=2), BASE, {}, batch=TOKENS.shape[0], seq=TOKENS.shape[1])
    optimizer = MUON.with_settings(rank="auto")
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    full = derive_for(graph, MUON, init_independent_of=("depth",))
    assert C.rank_regime_mismatches(d) == {}
    rows = [r for r in _compare(graph, d, optimizer) if r.quantity == "update"]
    trained = {name for name, r in d.params.items() if r.mu is not None}
    assert {(r.name, r.step) for r in rows} == {(name, t) for name in trained for t in (1, 2)}
    assert all(r.verdict == "agree" and r.tp == r.engine == C.scalar_exp(d.params[r.name].mu) for r in rows), rows
    moved = {name for name in trained if C.scalar_exp(d.params[name].mu) != C.scalar_exp(full.params[name].mu)}
    assert moved == growing_rank(graph, MUON)
