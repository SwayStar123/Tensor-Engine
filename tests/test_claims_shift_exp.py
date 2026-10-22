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


def test_shift_gaussian_moments_are_exact_and_nondegenerate():
    claim = CLAIMS["shift_gaussian_moments"]
    assert "τ ≠ 0" in claim.lean_identity
    assert "u ^ 2" in claim.lean_identity
    assert "|u| ^ 3" in claim.lean_identity
    assert "2 * Real.sqrt (2 / Real.pi)" in claim.lean_identity


def test_shift_sgd_expectation_uses_the_product_gaussian_law():
    claim = CLAIMS["shift_sgd_expectation"]
    assert "τ ≠ 0" in claim.lean_identity
    assert "0 ≤ c" in claim.lean_identity
    assert ".prod" in claim.lean_identity
    assert "F (z.1 - c * F' z.1 * z.2) - F z.1" in claim.lean_identity
    assert "1 - S2 * Real.sqrt (2 / Real.pi) * c * τ" in claim.lean_identity


def test_shift_adam_expectation_uses_the_product_gaussian_law():
    claim = CLAIMS["shift_adam_expectation"]
    assert "τ ≠ 0" in claim.lean_identity
    assert "0 < B" in claim.lean_identity
    assert "0 ≤ k" in claim.lean_identity
    assert ".prod" in claim.lean_identity
    assert "|k * F' z.1 * z.2| + ε" in claim.lean_identity
    assert "((∫ s, F' s ^ 2" in claim.lean_identity
    assert "/ B - S2 * k * η / 2" in claim.lean_identity


def test_monotone_shift_claims_match_the_certificate_formula():
    pointwise = CLAIMS["shift_monotone_pointwise"].lean_identity
    expectation = CLAIMS["shift_monotone_expectation"].lean_identity
    assert "min m L * max (F' s - L * S2 / 2) 0" in pointwise
    assert "0 < L → L ≤ k * η / 2" in expectation
    assert "L * (k * (Real.sqrt (2 / Real.pi) * τ)" in expectation
    assert "/ B - L * S2 / 2" in expectation


def test_shift_nonvacuity_has_strict_witnesses_for_all_expectations():
    claim = CLAIMS["shift_expectation_nonvacuity"]
    assert claim.lean_identity.count("0 <") >= 5
    assert "0 ≤ c" in claim.lean_identity
    assert "L ≤ k * η / 2" in claim.lean_identity
