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
    test_one_use_direction_is_what_the_executed_step_does,
    test_one_use_mis_declarations_fail_the_check,
    test_a_post_moment_first_step_on_one_use_is_its_closed_form,
    test_a_population_mean_reads_the_draw,
    test_drawn_steps_refuse_what_they_cannot_read,
    test_a_trust_ratio_first_step_is_the_inner_at_the_init_rms,
    test_mlp_gains_of_the_factored_block_relative_and_post_moment_steps,
    test_shipped_optimizers_take_a_first_step_on_a_multi_position_model,

)

pytestmark = pytest.mark.torch_threads(1)    # small matrices: intra-op threads only add contention
