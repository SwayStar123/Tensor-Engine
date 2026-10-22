from tensor_engine.claims import AREAS, CLAIMS, shift_exp


def test_shift_exp_claim_is_registered_with_executed_ops():
    assert AREAS["ShiftExp"] is shift_exp
    claim = CLAIMS["shift_activation_lipschitz"]
    for op in ("Ops.tanhAct", "Ops.sigmoid", "Ops.silu", "Ops.gelu"):
        assert op in claim.lean_identity
    expected = {
        "Ops.tanhVjp 1 x - Ops.tanhVjp 1 y": "(4 / 5 : ℝ)",
        "Ops.sigmoidVjp 1 x - Ops.sigmoidVjp 1 y": "(1 / 10 : ℝ)",
        "Ops.siluVjp 1 x - Ops.siluVjp 1 y": "(1 / 2 : ℝ)",
        "Ops.geluVjp 1 x - Ops.geluVjp 1 y": "(4 / 5 : ℝ)",
    }
    for derivative, constant in expected.items():
        assert f"|{derivative}| ≤ {constant}" in claim.lean_identity
