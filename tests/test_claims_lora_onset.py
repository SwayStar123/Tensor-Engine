"""Formal fixed-rank factor-onset claims and their shipped structural analysis tie."""
from tensor_engine.claims import (
    LORA_GAUSSIAN_PROJECTION_LAW,
    LORA_STRUCTURAL_ONSET,
)
from tensor_engine.onset import onset
from tests.tp_models import lora_block


def test_structural_onset_matches_engine():
    result = onset(lora_block())
    assert result.update["B"] == 1
    assert result.update["A"] == 2
    assert result.zero == frozenset({"B"})
