"""Formal fixed-rank factor-onset claims and their shipped structural analysis tie."""
from tensor_engine.claims import (
    LORA_GAUSSIAN_PROJECTION_LAW,
    LORA_FIXED_GRADIENT_HISTORY,
    LORA_STRUCTURAL_ONSET,
)
from tensor_engine.claims import lora_onset as area
from tensor_engine.onset import onset
from tests.tp_models import lora_block


def test_fixed_gradient_history_states_its_scope():
    assert LORA_FIXED_GRADIENT_HISTORY in area.CLAIMS
    assert LORA_FIXED_GRADIENT_HISTORY.name == "lora_fixed_gradient_history"
    assert "assuming the displayed fixed-upstream gradient formulas" in LORA_FIXED_GRADIENT_HISTORY.statement
    assert "No loss derivative" in LORA_FIXED_GRADIENT_HISTORY.statement


def test_structural_onset_matches_engine():
    result = onset(lora_block())
    assert result.update["B"] == 1
    assert result.update["A"] == 2
    assert result.zero == frozenset({"B"})
