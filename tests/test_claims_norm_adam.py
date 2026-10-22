"""Finite-width Adam groundwork for the RMS-normalised MLP."""
from tensor_engine.claims import (
    NORM_MLP_ADAM_BACKWARD_ROW,
    NORM_MLP_ADAM_GRADIENT_FACTORIZATION,
    NORM_MLP_ADAM_MOMENTS_EXECUTED,
    NORM_MLP_ADAM_PARAMETERS_EXECUTED,
)


def test_norm_adam_moment_claim_is_finite_width_and_nontrivial():
    statement = NORM_MLP_ADAM_MOMENTS_EXECUTED.statement
    assert "every width and every parameter value" in statement
    assert "six stored first/second moments" in statement
    assert "NormNet.netGradUN/WN/VN" in statement
    assert "does not yet" in statement


def test_norm_adam_parameter_claim_covers_the_executed_update_without_overclaiming():
    statement = NORM_MLP_ADAM_PARAMETERS_EXECUTED.statement
    assert "every entry of U, W, and v" in statement
    assert "shipped, bias-corrected Adam updates" in statement
    assert "precisely the executed μP learning rates and epsilons" in statement
    assert "not yet a GenX program identity or an infinite-width prediction" in statement


def test_norm_adam_gradient_factorization_names_moment_and_outer_rows():
    statement = NORM_MLP_ADAM_GRADIENT_FACTORIZATION.statement
    assert "every finite width and every parameter value" in statement
    assert "RMS statistic" in statement
    assert "outer product of a left backprop row" in statement
    assert "does not yet construct that program" in statement


def test_norm_adam_backward_row_claim_is_exact_and_conditional_on_run_events():
    statement = NORM_MLP_ADAM_BACKWARD_ROW.statement
    assert "Exact at every finite width" in statement
    assert "radial inner-product event" in statement
    assert "arbitrary nonconstant rows are permitted" in statement
    assert "does not yet prove the complete executed-run" in statement
