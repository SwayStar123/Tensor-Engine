"""Finite-width Adam groundwork for the RMS-normalised MLP."""
from tensor_engine.claims import NORM_MLP_ADAM_MOMENTS_EXECUTED


def test_norm_adam_moment_claim_is_finite_width_and_nontrivial():
    statement = NORM_MLP_ADAM_MOMENTS_EXECUTED.statement
    assert "every width and every parameter value" in statement
    assert "six stored first/second moments" in statement
    assert "NormNet.netGradUN/WN/VN" in statement
    assert "does not yet" in statement
