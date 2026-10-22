"""Formal LoRA-onset claims tied to the shipped structural and transient analyses."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, derive_for
from tensor_engine.claims import (
    LORA_ADAM_TWO_STEP,
    LORA_ADAM_HISTORY,
    LORA_GAUSSIAN_PROJECTION_LAW,
    LORA_SGD_HISTORY,
    LORA_STRUCTURAL_ONSET,
    LORA_TWO_STEP_MOMENTS,
    LORA_TWO_STEP_ORDERS,
)
from tensor_engine.claims import lora_onset as area
from tensor_engine.onset import TRANSIENT_PROPAGATION, onset, orders
from tests.tp_models import lora_block


def test_claims_are_the_area_headlines():
    assert area.AREA == "LoraOnset"
    assert area.CLAIMS == (
        LORA_GAUSSIAN_PROJECTION_LAW,
        LORA_STRUCTURAL_ONSET,
        LORA_SGD_HISTORY,
        LORA_TWO_STEP_MOMENTS,
        LORA_ADAM_HISTORY,
        LORA_ADAM_TWO_STEP,
        LORA_TWO_STEP_ORDERS,
    )
    assert "product of centered Gaussians" in LORA_GAUSSIAN_PROJECTION_LAW.statement
    assert "Gaussian initialization alone does not establish" in LORA_STRUCTURAL_ONSET.statement
    assert "every n and fixed r" in LORA_SGD_HISTORY.statement
    assert "scaled chi-square-r rather than Gaussian" in LORA_TWO_STEP_MOMENTS.statement
    assert "epsilon/|h| must vanish" in LORA_ADAM_HISTORY.statement
    assert "etaA*etaB" in LORA_ADAM_TWO_STEP.statement
    assert "does not prove finite-width second moments" in LORA_TWO_STEP_ORDERS.statement


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda opt: opt.name)
def test_structural_onset_matches_engine(optimizer):
    graph = lora_block()
    result = onset(graph)
    assert result.update["B"] == 1
    assert result.update["A"] == 2
    assert result.zero == frozenset({"B"})


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda opt: opt.name)
def test_two_step_orders_match_engine(optimizer):
    graph = lora_block()
    result = orders(derive_for(graph, optimizer), optimizer, damping=False)
    assert result.update[0]["A"] is None
    assert result.update[1]["A"].get("width") == Fraction(-1)
    assert result.update[0]["B"].get("width") == 0
    assert result.delta[0]["B"].get("width") == 0
    assert TRANSIENT_PROPAGATION in result.stated
