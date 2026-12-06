"""The AdamSde claims beyond per-entry Adam (`claims/adam_sde_variants.py`): the executed AdEMAMix and Adam-mini steps
are the claims' row forms (the ties to the shipped code), and the claims reach `sde.schedule` through the transforms'
declared data only."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine.calculus import Elementwise
from tensor_engine.filter_transforms import AdEMAMix
from tensor_engine.sde import TrainingScale, schedule

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon

B1, B2, EPS = 0.9, 0.99, 1e-3


def bias_corrected(beta, t):
    """The bias-corrected EMA row at step t (1-based) over steps 1..t."""
    k = np.arange(1, t + 1)
    return (1 - beta) * beta ** (t - k) / (1 - beta ** t)


def row_form(a, c, history, square_mean=lambda s: s):
    """Σ_k a_k g_k / (√(Σ_k c_k mean(g_k²)) + eps) over the history (steps, rows, cols), the claims' form."""
    numerator = np.tensordot(a, history, axes=1)
    return numerator / (np.sqrt(np.tensordot(c, square_mean(history ** 2), axes=1)) + EPS)


def run(transform, history, betas):
    state = {}
    return [transform.execute(torch.from_numpy(g), state, t, betas, EPS).numpy() for t, g in enumerate(history, 1)]


@pytest.mark.parametrize("moment, axis", [("entry", None), ("rows", 2)])
def test_ademamix_step_is_adam_plus_its_scaled_slow_adam_and_the_mixture_rows(moment, axis):
    """`adam_sde_mixture_tie`'s left side (Adam at (beta1, beta2) plus alpha (1 - beta3^t) Adam at (beta3, beta2)) and
    its rows (bias-corrected beta1 row plus alpha (1 - beta3) beta3^(t-k)) are the executed AdEMAMix step; over a row
    block, the centring claim's form with the block's mean of g^2."""
    ademamix = AdEMAMix(Elementwise(moment=moment, memory_class="fixed"), alpha=3.0, memory=20.0)
    b3 = ademamix.mixture(0, B1)[1]
    history = np.random.default_rng(0).normal(0.3, 1.0, size=(25, 3, 4))
    executed = run(ademamix, history, (B1, B2))
    fast, slow = (run(Elementwise(moment=moment), history, betas) for betas in ((B1, B2), (b3, B2)))
    square_mean = (lambda s: s) if axis is None else (lambda s: s.mean(axis=axis, keepdims=True))
    for t, step in enumerate(executed, 1):
        np.testing.assert_allclose(step, fast[t - 1] + 3.0 * (1 - b3 ** t) * slow[t - 1], rtol=1e-12, atol=1e-14)
        a = bias_corrected(B1, t) + 3.0 * (1 - b3) * b3 ** (t - np.arange(1, t + 1))
        np.testing.assert_allclose(a.sum(), 1 + 3.0 * (1 - b3 ** t), rtol=1e-12)
        np.testing.assert_allclose(step, row_form(a, bias_corrected(B2, t), history[:t], square_mean), rtol=1e-12,
                                   atol=1e-14)


@pytest.mark.parametrize("moment, axis", [("rows", 2), ("columns", 1)])
def test_adam_mini_step_is_the_row_form_over_its_block(moment, axis):
    """One entry of a row (column) block steps by its own numerator over √ of the c-weighted block mean of g², the
    centring claim's form with the block's other innovations in V at a = 0 and c_k / block size."""
    history = np.random.default_rng(1).normal(0.0, 1.0, size=(15, 3, 5)) * np.array([1.0, 2.0, 0.5, 3.0, 1.5])
    executed = run(Elementwise(moment=moment), history, (B1, B2))
    for t, step in enumerate(executed, 1):
        expected = row_form(bias_corrected(B1, t), bias_corrected(B2, t), history[:t],
                            lambda s: s.mean(axis=axis, keepdims=True))
        np.testing.assert_allclose(step, expected, rtol=1e-12, atol=1e-14)


def test_the_claims_are_keyed_on_the_ratio_form_not_names():
    """Each claim group reads the step's derived ratio form (`ratio_form.ratio_claims`), whatever transform built it."""
    adam = Elementwise(memory_class="fixed")
    ademamix = AdEMAMix(adam)
    assert [c.name for c in adam.centring_claims] == ["adam_sde_executed_tie", "adam_sde_centring"]
    assert [c.name for c in ademamix.centring_claims] == ["adam_sde_mixture_tie", "adam_sde_centring"]
    assert {"adam_sde_scaled_susceptibility_bounds", "adam_sde_scaled_linear_response", "adam_sde_mixture_linear_response",
            "adam_sde_scaled_var_m_lower", "adam_sde_integrated_covariance", "adam_sde_cross_covariance",
            "adam_sde_susceptibility", "adam_sde_mixture_efree",
            "adam_sde_mixture_covariance_efree"} <= {c.name for c in ademamix.response_claims}
    for name in ("adam_sde_mixture_efree", "adam_sde_mixture_covariance_efree"):
        assert name in ademamix.response_scope.proved
    # alpha = 0 adds no slow EMA: the step is Adam's, and so are its claims
    assert (AdEMAMix(adam, alpha=0.0).response_claims, AdEMAMix(adam, alpha=0.0).response_scope) == (
        adam.response_claims, adam.response_scope)
    untied = AdEMAMix(adam, warmup=10)       # alpha_t, beta3_t move: no fixed filter
    assert (untied.centring_claims, untied.response_claims, untied.response_scope) == ((), (), None)
    for block in (Elementwise(moment="rows"), Elementwise(moment="columns"), AdEMAMix(Elementwise(moment="rows"))):
        assert [c.name for c in block.centring_claims] == ["adam_sde_centring"], block
        assert (block.response_claims, block.response_scope) == ((), None)
    for other in (Elementwise(moment="block"), Elementwise(power=2, moment="factored"), Elementwise(power=2),
                  Elementwise(damped=False)):
        assert (other.centring_claims, other.response_claims, other.response_scope) == ((), (), None), other


def test_ademamix_window_is_a_second_moment_with_memory():
    """`adam_sde_mixture_linear_response` is uniform in t for any beta2 > 0, whatever beta1, beta3 (no beta3^2 < beta2)."""
    scope = AdEMAMix(memory=10.0).response_scope       # beta3 = 0.99 at beta1 = 0.9
    assert scope.window_holds((0.9, 0.99)) and scope.window_holds((0.9, 0.98))
    assert AdEMAMix().response_scope.window_holds((0.9, 0.999))     # the paper's beta3 = 0.9999
    assert not scope.window_holds((0.9, 0.0))


def test_ademamix_response_is_derived_wherever_the_second_moment_has_memory():
    transform = AdEMAMix(Elementwise(memory_class="fixed"), memory=10.0)
    inside = schedule(transform, MATCHED_SCALE, betas=(0.9, 0.98))     # beta3^2 > beta2: no longer a limit
    outside = schedule(transform, MATCHED_SCALE, betas=(0.9, 0.0))
    assert inside.response_source == "derived"
    assert any("adam_sde_mixture_linear_response" in s.statement for s in inside.assumes)
    assert outside.response_source == "transform_declared"
    assert any("beta2 > 0" in s.statement for s in outside.assumes)
    assert (inside.lr, inside.eps) == (outside.lr, outside.eps)


def test_adam_mini_offset_is_certified_by_the_centring_claim():
    exps = schedule(Elementwise(moment="rows", memory_class="fixed"), MATCHED_SCALE, betas=(0.9, 0.99))
    assert exps.offset_certificate_status.value == "passed"
    assert exps.response_source == "transform_declared"
    assert any("adam_sde_centring" in s.statement for s in exps.assumes)
