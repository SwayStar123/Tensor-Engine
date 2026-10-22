"""Formal fixed-rank factor-onset claims and their shipped structural analysis tie."""
from tensor_engine.claims import (
    LORA_GAUSSIAN_PROJECTION_LAW,
    LORA_SGD_HISTORY,
    LORA_STRUCTURAL_ONSET,
)
from tensor_engine.claims import lora_onset as area
from tensor_engine.onset import onset
from tests.tp_models import lora_block


def test_claims_are_the_area_headlines():
    assert area.AREA == "LoraOnset"
    assert area.CLAIMS == (
        LORA_GAUSSIAN_PROJECTION_LAW,
        LORA_STRUCTURAL_ONSET,
        LORA_SGD_HISTORY,
    )


def test_structural_onset_matches_engine():
    result = onset(lora_block())
    assert result.update["B"] == 1
    assert result.update["A"] == 2
    assert result.zero == frozenset({"B"})
