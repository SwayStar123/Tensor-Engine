"""Formal LoRA-onset claims tied to the shipped structural and transient analyses."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, derive_for
from tensor_engine.claims import (
    LORA_ADAM_HISTORY,
    LORA_GAUSSIAN_PROJECTION_LAW,
    LORA_NONDEGENERATE_MOMENTS,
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
        LORA_TWO_STEP_ORDERS,
        LORA_NONDEGENERATE_MOMENTS,
    )


def test_structural_onset_matches_engine():
    graph = lora_block()
    result = onset(graph)
    assert result.update["B"] == 1
    assert result.update["A"] == 2
    assert result.zero == frozenset({"B"})


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda opt: opt.name)
def test_two_step_orders_match_engine(optimizer):
    graph = lora_block()
    derivation = derive_for(graph, optimizer)
    result = orders(derivation, optimizer, damping=False)
    s = -derivation.params["A"].sigma.get("width")
    a = -derivation.params["A"].mu.get("width")
    b = -derivation.params["B"].mu.get("width")
    step_one = Fraction(1, 2) - s - b
    step_two = 1 - a - b
    assert result.update[0]["A"] is None
    assert step_one == result.delta[0]["B"].get("width")
    assert step_two == result.delta[1]["A"].get("width")
    assert TRANSIENT_PROPAGATION in result.stated
