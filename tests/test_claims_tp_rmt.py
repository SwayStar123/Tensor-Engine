"""Registration and generated-file checks for the TP3 matrix laws."""

from tensor_engine.claims import AREAS, AXIOMS_DIR, CLAIMS, GENERATED_DIR, axioms_lean, generated_lean, tp_rmt


def test_tp3_rmt_claims_registered():
    assert AREAS["TPRMT"] is tp_rmt
    assert {claim.name for claim in tp_rmt.CLAIMS} == {
        "tp3_semicircle_trace_moments",
        "tp3_semicircle_esd",
        "tp3_marchenko_pastur_trace_moments",
        "tp3_marchenko_pastur_esd",
        "tp3_netsor_asymptotically_free",
        "tp3_gaussian_deterministic_free",
        "tp3_independent_sign_diagonals_counterexample",
        "tp3_wishart_column_normalization",
        "tp3_relu_zero_input_body_nondifferentiable",
    }
    assert all(CLAIMS[claim.name] is claim for claim in tp_rmt.CLAIMS)
    pending = {claim.name for claim in tp_rmt.PENDING_PLANAR}
    assert pending == {
        "tp3_body_gram_trace_moments",
        "tp3_mlp_body_gate_spectra",
        "tp3_mlp_body_derivative_esd",
        "tp3_linear_gate_square_counterexample",
        "tp3_identity_two_weights_counterexample",
    }
    assert pending.isdisjoint(CLAIMS)


def test_tp3_rmt_generated_statements_are_current():
    area = tp_rmt.AREA
    assert (GENERATED_DIR / f"{area}.lean").read_text(encoding="utf-8") == generated_lean(area)
    assert (AXIOMS_DIR / f"{area}.lean").read_text(encoding="utf-8") == axioms_lean(area)
