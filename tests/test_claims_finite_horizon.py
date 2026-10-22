from pathlib import Path

from tensor_engine.claims import trained_stack


ROOT = Path(__file__).parents[1]


def test_generated_claim_states_composed_stream_inequalities():
    generated = (ROOT / "formal/TensorEngine/Generated/TrainedStack.lean").read_text()
    proposition = generated.split("def finite_horizon_gain_block_identity", 1)[1]
    assert "‖f' l‖ ≤ F ∧ ‖f' l - f l‖ ≤ U * rL" in proposition
    assert "≤ ‖h0‖ + ET + F" in proposition
    assert "≤ ET + U * rL" in proposition
    assert "ET + 2 * F" not in proposition


def test_generated_proof_applies_composition_theorem():
    proof = (ROOT / "formal/TensorEngine/Proofs/TrainedStack.lean").read_text()
    body = proof.split("theorem finite_horizon_gain_block_identity_holds", 1)[1]
    assert "Rules.TrainedDeep.finite_block_stream_bounds" in body
    assert "rfl" not in body.split("end TensorEngine", 1)[0]
    assert "Rules.TrainedDeep.finite_block_stream_bounds" in trained_stack.EXTRA_THEOREMS
