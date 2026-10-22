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


LEAN_VARS = {"c": "c", "k": "k", "eta": "η", "eps": "ε", "tau": "τ", "L": "L",
             "moment": "(∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v))", "B": "B", "S2": "S2",
             "gaussian_abs": "Real.sqrt (2 / Real.pi)"}


def _symbolic_bound(builder):
    common = dict(tau=cc.Q(cc.theta("tau")), moment=cc.Q(cc.theta("moment")),
                  derivative_lipschitz=cc.Q(cc.theta("S2")), gaussian_abs=cc.Q(cc.theta("gaussian_abs")))
    if builder is shift_exp.sgd_expectation_bound:
        return builder(c=cc.Q(cc.theta("c")), **common)
    if builder is shift_exp.adam_expectation_bound:
        return builder(k=cc.Q(cc.theta("k")), eta=cc.Q(cc.theta("eta")), eps=cc.Q(cc.theta("eps")),
                       derivative_sup=cc.Q(cc.theta("B")), **common)
    return builder(k=cc.Q(cc.theta("k")), eps=cc.Q(cc.theta("eps")), derivative_sup=cc.Q(cc.theta("B")),
                   selected_l=cc.Q(cc.theta("L")), **common)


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
    assert _conclusion_left(claim) == _normal(cc.render_lean(
        _symbolic_bound(shift_exp.sgd_expectation_bound).e, LEAN_VARS))


def test_shift_adam_expectation_uses_the_product_gaussian_law():
    claim = CLAIMS["shift_adam_expectation"]
    assert "τ ≠ 0" in claim.lean_identity
    assert "0 < B" in claim.lean_identity
    assert "0 ≤ k" in claim.lean_identity
    assert ".prod" in claim.lean_identity
    assert "|k * F' z.1 * z.2| + ε" in claim.lean_identity
    assert _conclusion_left(claim) == _normal(cc.render_lean(
        _symbolic_bound(shift_exp.adam_expectation_bound).e, LEAN_VARS))


def _certificate_inputs(activation):
    one = cc.C(1)
    classes = _theta("classes[out]")
    variance = cc.Q(cc.gauss(f"{activation}_sq", (_theta("std[W_in]").sq()).e)) * _theta("std[W_h1]").sq()
    bound = shift_exp.CERTIFICATE_SHIFT_BOUNDS[activation]
    moment = cc.gauss(bound.derivative_moment, variance.e)
    gaussian_abs = cc.C(2).sqrt() * cc.Q(cc.inv(cc.sqrt(cc.PI)))
    class_contrast = cc.Q(cc.sub(one.e, classes.inv().e))
    ms_u = class_contrast * _theta("std[W_out]").sq() * _theta("size[hidden]").inv()
    loss_ms = class_contrast * classes.inv()
    return bound, moment, gaussian_abs, loss_ms, ms_u


@pytest.mark.parametrize("name,activation,builder", [
    ("MlpSiluSgd", "silu", shift_exp.sgd_expectation_bound),
    ("MlpGeluAdam", "gelu", shift_exp.adam_expectation_bound),
    ("MlpTanhAdam", "tanh", shift_exp.monotone_expectation_bound),
    ("MlpSigmoidMuon", "sigmoid", shift_exp.monotone_expectation_bound),
])
def test_shift_claim_bound_matches_certified_coefficient(name, activation, builder):
    bound, moment, gaussian_abs, delta_ms, ms_u = _certificate_inputs(activation)
    common = dict(tau=ms_u.sqrt(), moment=cc.Q(moment),
                  derivative_lipschitz=cc.C(bound.derivative_lipschitz), gaussian_abs=gaussian_abs)
    if builder is shift_exp.sgd_expectation_bound:
        mean = builder(c=_theta("eta"), **common)
    elif builder is shift_exp.adam_expectation_bound:
        mean = builder(k=cc.C(1), eta=_theta("eta"), eps=_theta("eps"),
                       derivative_sup=cc.C(bound.derivative_sup), **common)
    else:
        mean = builder(k=cc.C(1), eps=_theta("eps"),
                       derivative_sup=cc.C(bound.derivative_sup), selected_l=cc.C(Fraction(1, 20_000)), **common)
    rotated_init = _theta("std[W_out]").sq()
    expected = (rotated_init * mean * ms_u.inv()).sq() * delta_ms
    actual = _certificate_target(name).entries[0].expr
    assert actual == expected.e
    assert cc.value(actual, cc.point_of(cc.thetas(actual))) == pytest.approx(
        cc.value(expected.e, cc.point_of(cc.thetas(expected.e))))


def test_monotone_claim_conclusion_is_rendered_from_complete_bound():
    assert _conclusion_left(shift_exp.SHIFT_MONOTONE_EXPECTATION) == _normal(cc.render_lean(
        _symbolic_bound(shift_exp.monotone_expectation_bound).e, LEAN_VARS))


@pytest.mark.parametrize("claim,builder", [
    (shift_exp.SHIFT_SGD_EXPECTATION, shift_exp.sgd_expectation_bound),
    (shift_exp.SHIFT_ADAM_EXPECTATION, shift_exp.adam_expectation_bound),
    (shift_exp.SHIFT_MONOTONE_EXPECTATION, shift_exp.monotone_expectation_bound),
])
def test_dropping_outer_factor_makes_generated_claim_stale(monkeypatch, claim, builder):
    monkeypatch.setattr(shift_exp, builder.__name__, lambda **kwargs: cc.C(1))
    mutated = getattr(shift_exp, builder.__name__)
    with pytest.raises(AssertionError):
        assert _conclusion_left(claim) == _normal(cc.render_lean(_symbolic_bound(mutated).e, LEAN_VARS))
