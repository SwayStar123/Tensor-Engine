import pytest

from tests.step_constants_cases import (
    test_a_drawn_first_step_is_stated_where_a_transform_reads_the_draw,
    test_a_drawn_first_step_is_stated_exactly_where_a_transform_reads_the_draw,
    test_a_spectral_read_of_one_rank_one_pair_states_no_drawn_step,
    test_the_rank_cap_range_reads_the_claims_constants,
    test_the_rank_cap_range_counts_the_executed_normalisation_and_steps,
    test_a_spectral_probe_corrects_muons_gain_for_many_uses,
    test_a_probe_leaves_the_flat_default_where_the_spectrum_is_not_identified,
    test_large_correlated_gradient_draw_keeps_rank_one,
    test_op_scales_are_composed_in_forward_and_backward_constants,
    test_dense_input_default_is_gaussian_and_can_be_stated_explicitly,
    test_a_gradient_read_as_a_gaussian_law_is_stated_where_a_trained_parameter_reads_it,
    test_first_step_random_map_states_its_exact_clt_constant,
    test_a_gaussian_sum_states_only_its_gaussian_law_where_it_is_read,
    test_the_clt_constant_is_stated_by_a_random_linear_maps_read_only,
    test_a_loss_without_a_first_step_law_is_refused,
    test_probe_group_constants_use_unprobed_theory,
    test_depth_tied_constants_raise_before_any_uses_are_dropped,
    test_scaled_attention_metadata_is_explicitly_unsupported,
    test_input_override_names_must_be_graph_inputs,
    test_selecting_input_overrides_are_reported,
    test_input_report_identifies_default_gaussian_law,
    test_input_reports_identify_supplied_correlations,
    test_mixed_use_correlations_absorb_rounding_only,
    test_drawn_steps_execute_the_transform_on_the_gradients_draw,
    test_block_and_factored_first_steps_are_their_maps_on_the_draw,
    test_sign_orthogonal_takes_the_sign_outer_product_on_one_use,
    test_post_second_moment_first_step_is_each_block_at_unit_rms,
    test_an_entry_moment_first_step_is_the_sign_step_with_the_inners_agreement,
    test_a_block_step_on_one_use_is_the_closed_form_of_its_signals_law,
    test_a_block_step_on_one_use_is_the_mean_of_executed_gains,
    test_a_block_step_on_a_one_hot_or_constant_input_reads_its_l1_norm,
    test_one_use_direction_is_what_the_executed_step_does,
    test_one_use_mis_declarations_fail_the_check,
    test_keeps_sign_is_what_the_executed_step_does,
    test_keeps_sign_mis_declarations_fail_the_check,
    test_a_post_moment_first_step_on_one_use_is_its_closed_form,
    test_a_population_mean_reads_the_draw,
    test_drawn_steps_refuse_what_they_cannot_read,
    test_a_trust_ratio_first_step_is_the_inner_at_the_init_rms,
    test_mlp_gains_of_the_factored_block_relative_and_post_moment_steps,
    test_shipped_optimizers_take_a_first_step_on_a_multi_position_model,

)

pytestmark = pytest.mark.torch_threads(1)    # small matrices: intra-op threads only add contention


def test_fixed_trace_spectral_integral_without_a_draw(monkeypatch):
    """For 2 x 2, singular fractions cos a, sin a have density 2 cos(2a), 0 < a < pi/4
    (real SVD Jacobian |s1²-s2²| on the unit circle). Independent integration of the executed polynomial."""
    import math
    import numpy as np
    from scipy.integrate import quad
    from tensor_engine import step_constants as sc
    from tensor_engine.newton_schulz import newton_schulz_polynomial
    from tensor_engine.step_spectrum import ORDER

    monkeypatch.setattr(np.random, "default_rng", lambda *args: pytest.fail("unexpected Gaussian draw"))
    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    law = sc.GradientLaw(2, (sc.Column(2, 1.0, 1.0),), 0.5, sc.Stat(1.0), 2, context=context)

    def integral(f):
        return quad(lambda a: 2 * math.cos(2 * a) * (f(math.cos(a)) + f(math.sin(a))), 0, math.pi / 4,
                    epsabs=1e-12, epsrel=1e-12)[0]

    response = sc.muon_spectrum_response(law)
    assert response.gain == pytest.approx(integral(lambda t: t * newton_schulz_polynomial(t)), rel=1e-12)
    assert response.fro ** 2 == pytest.approx(integral(lambda t: newton_schulz_polynomial(t) ** 2), rel=1e-12)
    polar = sc.spectral_response(law, 0)
    # Twice the absolute tail of sqrt(x) per mode, |c_j| = 1/(pi (j² - 1/4)).
    assert polar.gain == pytest.approx((4 * math.sqrt(2) - 2) / 3, abs=4 / (math.pi * (ORDER - 0.5)))
    assert polar.fro == pytest.approx(math.sqrt(2))
    lower, upper = sc.muon_rank_cap_range(law)
    assert 0 < lower <= response.fro <= upper
    assert sc.GAUSSIAN_STEP in context.stated and sc.DRAWN_STEP not in context.stated


def test_fixed_trace_moments_and_active_block_lengths():
    """The many-use Gaussian model and a padded lookup with the same live rectangle. Stored widths
    include dead coordinates for block RMS, not for the Gram moments or the chi ratios."""
    import math
    import numpy as np
    from scipy.stats import chi
    from tensor_engine import step_constants as sc
    from tensor_engine.calculus import Elementwise
    from tensor_engine.torch_optim import DEFAULT_BETAS
    from tests.step_constants_cases import _law

    m, n = 8, 4
    padded = sc.GradientLaw(10, (sc.Column(16, 0.25, 0.25, 0.25),), 1.0,
                            sc.Stat(1.0, profile=np.array([1.25] * m + [0.0, 0.0])), 4)
    for law in (_law(128, m, n), padded):
        spectrum = sc.spectral_law(law)
        energy = law.grad_f2()
        assert spectrum.rank == n
        gain, fro = spectrum.response(lambda t: t, normalised=True)
        assert (gain, fro) == pytest.approx((math.sqrt(energy), 1))
        fourth, _ = spectrum.response(lambda t: t ** 3, normalised=True)
        assert fourth == pytest.approx(math.sqrt(energy) * (m + n + 1) / (m * n + 2))
        assert sc.spectral_response(law, -1).fro ** 2 == pytest.approx(n * (m * n - 2) / (m - n - 1) / energy)
        for moment, count, live, stored in (("rows", m, n, law.cols), ("columns", n, m, law.rows)):
            step = Elementwise(moment=moment).first_step(law, DEFAULT_BETAS)
            expected = count * math.sqrt(stored * energy) * chi.mean(live) / chi.mean(m * n)
            assert step.gain == pytest.approx(expected)
            assert step.fro == pytest.approx(math.sqrt(count * stored))
