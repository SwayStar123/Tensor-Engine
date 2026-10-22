from fractions import Fraction

import pytest

from tensor_engine.claims import AREAS, CLAIMS, coefficient_certificates as cc, shift_exp
from tools.coefficient_certificates import CERTIFIED, SHIPPED, certify


def _theta(name):
    return cc.Q(cc.theta(name))


def _certificate_target(name):
    assert name in CERTIFIED
    return next(t for t in certify(SHIPPED[name])[2] if t.target == "sigma[W_out]")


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


@pytest.mark.parametrize("name, activation", [
    ("MlpTanhAdam", "tanh"),
    ("MlpSigmoidMuon", "sigmoid"),
])
def test_monotone_shift_claim_data_matches_certificate_expression(name, activation):
    bound = shift_exp.CERTIFICATE_SHIFT_BOUNDS[activation]
    assert bound.family == "monotone_adam"

    one = cc.C(1)
    classes = _theta("classes[out]")
    variance = cc.Q(cc.gauss(f"{activation}_sq", (_theta("std[W_in]").sq()).e)) * _theta("std[W_h1]").sq()
    moment = cc.Q(cc.gauss(bound.derivative_moment, variance.e))
    selected_l = Fraction(1, 20_000)
    factor = cc.Q(cc.sub(
        (cc.C(1 / bound.derivative_sup) * moment).e,
        cc.C(bound.derivative_lipschitz * selected_l / 2).e,
    ))
    gaussian_abs = cc.C(2).sqrt() * cc.Q(cc.inv(cc.sqrt(cc.PI)))
    gradient_abs = cc.Q(cc.sub(one.e, classes.inv().e)).sqrt() * gaussian_abs
    gradient_abs = gradient_abs * _theta("size[hidden]").sqrt().inv() * _theta("std[W_out]")
    expected = cc.q_sub(gradient_abs * factor, _theta("eps"))

    target = _certificate_target(name)
    assert expected is not None
    assert target.entries[1].expr == expected.e


def test_smooth_sgd_shift_claim_data_matches_certificate_expression():
    bound = shift_exp.CERTIFICATE_SHIFT_BOUNDS["silu"]
    assert bound.family == "smooth_sgd"

    one = cc.C(1)
    gaussian_abs = cc.C(2).sqrt() * cc.Q(cc.inv(cc.sqrt(cc.PI)))
    tau = (_theta("eta") * cc.Q(cc.sub(one.e, _theta("classes[out]").inv().e)).sqrt()
           * _theta("size[hidden]").sqrt().inv() * _theta("std[W_out]"))
    expected = cc.Q(cc.sub(one.e, (cc.C(bound.derivative_lipschitz) * gaussian_abs * tau).e))

    target = _certificate_target("MlpSiluSgd")
    assert target.entries[1].expr == expected.e
