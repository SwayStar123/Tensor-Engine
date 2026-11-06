"""Generality audit 2, area assumptions: xfail demonstration of the must-fix finding (merged into GA2-O-2)."""
from __future__ import annotations

import pytest

from tensor_engine import SHAMPOO2, derive_for, parameterize, validate
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import lookup_mlp


def _lr_or_refused(graph, optimizer, param: str):
    """``param``'s derived lr under ``optimizer``, or None where the derivation refuses the rank premise; any other
    error propagates."""
    try:
        return parameterize(derive_for(graph, optimizer), optimizer)[param].lr
    except (ValueError, DerivationError) as refusal:
        if "rank 'full'" not in str(refusal):
            raise
        return None


def _full_rank_honoured(graph, param: str) -> bool:
    """Only for graphs whose base counts refute 'full': default-rank Shampoo2 then either refuses the premise or
    matches the engine's own rank reading (`calculus.read_rank`, rank='auto') at those base counts."""
    full = _lr_or_refused(graph, SHAMPOO2, param)
    return full is None or full == _lr_or_refused(graph, SHAMPOO2.with_settings(rank="auto"), param)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-O-2: rank='full' states FULL_RANK_GRADIENT where the graph's own fixed input set "
                          "(vocab 8 < growing fans) caps the gradient's rank")
def test_full_rank_premise_checked_against_input_set():
    """W_h reads E[token] over a fixed vocab, so its gradient has rank <= vocab = Theta(1) at the base counts
    (`RANK_READING`'s input-set cap): the full-rank rule (lr n^-1/2) does not hold; the reading's (lr 1) does."""
    graph = validate.at_measurement(lookup_mlp(vocab_grows=False), {"vocab": 8, "hidden": 64, "out": 4}, {},
                                    batch=256, seq=1)
    assert _full_rank_honoured(graph, "W_h")
