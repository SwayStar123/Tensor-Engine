"""Generality audit 2, area assumptions (GA2-A2-*): xfail demonstrations of the must-fix findings."""
from __future__ import annotations

import pytest

from tensor_engine import SGD, SHAMPOO2, Assumptions, derive_for, parameterize, validate
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import lookup_mlp, mlp, transformer
from tensor_engine.provenance import change_coherence


def _lr_or_refused(graph, optimizer, param: str):
    """``param``'s derived lr under ``optimizer``, or None where the derivation refuses."""
    try:
        return parameterize(derive_for(graph, optimizer), optimizer)[param].lr
    except (ValueError, DerivationError):
        return None


def _full_rank_honoured(graph, param: str) -> bool:
    """Default-rank Shampoo2 either refuses or matches the engine's own rank reading (`calculus.read_rank`) at the
    graph's base counts."""
    full = _lr_or_refused(graph, SHAMPOO2, param)
    return full is None or full == _lr_or_refused(graph, SHAMPOO2.with_settings(rank="auto"), param)


@pytest.mark.xfail(strict=True, reason="GA2-A2-1: rank='full' states FULL_RANK_GRADIENT where the graph's own "
                                       "fixed input set (vocab 8 < growing fans) caps the gradient's rank")
def test_full_rank_premise_checked_against_input_set():
    """W_h reads E[token] over a fixed vocab, so its gradient has rank <= vocab = Theta(1) (`RANK_READING`'s input-set
    cap): the full-rank rule (lr n^-1/2) does not hold; the reading's (lr 1) does."""
    graph = validate.at_measurement(lookup_mlp(vocab_grows=False), {"vocab": 8, "hidden": 64, "out": 4}, {},
                                    batch=256, seq=1)
    assert _full_rank_honoured(graph, "W_h")


@pytest.mark.xfail(strict=True, reason="GA2-A2-1: rank='full' states FULL_RANK_GRADIENT where the graph's own "
                                       "per-step uses (1) are below the fans")
def test_full_rank_premise_checked_against_uses():
    """At one use per step (batch 1, no positions) every gradient is rank one, so W_h1's full-rank rule (lr n^-1/2) is
    off by n^1/2 from the rank reading's (lr 1), with no rank-one lift bound (`bounds._rank_one_lift`) to cover it."""
    graph = validate.at_measurement(mlp(), {"in": 32, "hidden": 32, "out": 32}, {}, batch=1, seq=1)
    assert _full_rank_honoured(graph, "W_h1")


@pytest.mark.xfail(strict=True, reason="GA2-A2-4: activation_alignment overrides the engine's own per-contraction "
                                       "derivation (`provenance.change_coherence`) without stating or refusing it")
def test_activation_alignment_override_reported():
    """The engine derives dq . k as aligned (dq ~ sum_k dS k) for both score contractions; read as independent, the SGD
    rules move (W_q0 lr 1 -> n^-1), so the derivation must refuse or state which contractions it overrides."""
    graph = transformer()
    assumptions = Assumptions(activation_alignment="independent")
    overridden = [c.op for c in change_coherence(graph, assumptions) if c.derived != c.configured]
    assert overridden == ["scores0", "scores1"]
    try:
        d = derive_for(graph, SGD, assumptions)
    except (ValueError, DerivationError):
        return
    reported = " ".join([s.statement for s in d.stated] + list(d.issues))
    assert all(name in reported for name in overridden)
