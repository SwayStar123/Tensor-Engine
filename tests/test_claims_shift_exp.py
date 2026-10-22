from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine.claims import AREAS, CLAIMS, coefficient_certificates as cc, shift_exp
from tools.coefficient_certificates import CERTIFIED, SHIPPED, certify


def _theta(name):
    return cc.Q(cc.theta(name))


def _certificate_target(name):
    assert name in CERTIFIED
    return next(t for t in certify(SHIPPED[name])[2] if t.target == "sigma[W_out]")


def _normal(text):
    return " ".join(text.split())


def _conclusion_left(claim):
    conclusion = claim.lean_identity.rsplit("→", 1)[1]
    return _normal(conclusion.split("≤", 1)[0])


ADAM_LEAN_VARIABLES = {
    "gradient_abs": "k * (Real.sqrt (2 / Real.pi) * τ)",
    "moment": "(∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v))",
    "B": "B", "S2": "L", "shift": "S2", "eps": "ε",
}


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
    assert shift_exp.SGD_CERTIFICATE_BOUND.lean({
        "one": "1", "S2": "S2", "gaussian_abs": "Real.sqrt (2 / Real.pi)", "shift": "c * τ",
    }) in claim.lean_identity


def test_shift_adam_expectation_uses_the_product_gaussian_law():
    claim = CLAIMS["shift_adam_expectation"]
    assert "τ ≠ 0" in claim.lean_identity
    assert "0 < B" in claim.lean_identity
    assert "0 ≤ k" in claim.lean_identity
    assert ".prod" in claim.lean_identity
    assert "|k * F' z.1 * z.2| + ε" in claim.lean_identity
    rendered = shift_exp.ADAM_CERTIFICATE_BOUND.lean({**ADAM_LEAN_VARIABLES, "S2": "S2", "shift": "k * η"})
    assert rendered in claim.lean_identity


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
    gaussian_abs = cc.C(2).sqrt() * cc.Q(cc.inv(cc.sqrt(cc.PI)))
    gradient_abs = cc.Q(cc.sub(one.e, classes.inv().e)).sqrt() * gaussian_abs
    gradient_abs = gradient_abs * _theta("size[hidden]").sqrt().inv() * _theta("std[W_out]")
    expected = cc._shift_bound(bound.expression, {
        "gradient_abs": gradient_abs, "moment": moment, "B": cc.C(bound.derivative_sup),
        "S2": cc.C(selected_l), "shift": cc.C(bound.derivative_lipschitz), "eps": _theta("eps"),
    })

    target = _certificate_target(name)
    assert expected is not None
    assert target.entries[1].expr == expected.e
    rendered = bound.expression.lean(ADAM_LEAN_VARIABLES)
    assert _normal(f"L * {rendered} / k") in _conclusion_left(shift_exp.SHIFT_MONOTONE_EXPECTATION)


def test_smooth_sgd_shift_claim_data_matches_certificate_expression():
    bound = shift_exp.CERTIFICATE_SHIFT_BOUNDS["silu"]
    assert bound.family == "smooth_sgd"

    one = cc.C(1)
    gaussian_abs = cc.C(2).sqrt() * cc.Q(cc.inv(cc.sqrt(cc.PI)))
    tau = (_theta("eta") * cc.Q(cc.sub(one.e, _theta("classes[out]").inv().e)).sqrt()
           * _theta("size[hidden]").sqrt().inv() * _theta("std[W_out]"))
    expected = cc._shift_bound(bound.expression, {
        "one": one, "S2": cc.C(bound.derivative_lipschitz), "gaussian_abs": gaussian_abs, "shift": tau,
    })

    target = _certificate_target("MlpSiluSgd")
    assert expected is not None
    assert target.entries[1].expr == expected.e
    rendered = bound.expression.lean({
        "one": "1", "S2": "S2", "gaussian_abs": "Real.sqrt (2 / Real.pi)", "shift": "c * τ",
    })
    assert rendered in _conclusion_left(shift_exp.SHIFT_SGD_EXPECTATION)


def test_mutating_shared_bound_changes_lean_and_certificate_outputs():
    bound = shift_exp.CERTIFICATE_SHIFT_BOUNDS["tanh"]
    changed_expression = shift_exp.BoundExpression(
        "sub", (bound.expression.args[0], shift_exp.BoundExpression("lit", (Fraction(1),))))
    changed = replace(bound, expression=changed_expression)
    assert changed.expression.lean(ADAM_LEAN_VARIABLES) != bound.expression.lean(ADAM_LEAN_VARIABLES)

    values = {
        "gradient_abs": cc.C(3), "moment": cc.C(2), "B": cc.C(bound.derivative_sup),
        "S2": cc.C(bound.derivative_lipschitz), "shift": cc.C(Fraction(1, 20_000)), "eps": cc.C(0),
    }
    original_certificate = cc._shift_bound(bound.expression, values)
    changed_certificate = cc._shift_bound(changed.expression, values)
    assert original_certificate is not None and changed_certificate is not None
    assert original_certificate.e != changed_certificate.e
