from tests.step_constants_cases import (
    test_function_space_groups_aligned_part_matches_measurement,
    test_layer_norm_first_step_uses_centring_and_recorded_epsilon,
    test_constant_rms_norm_gain_scales_prediction_and_backward,
    test_constant_and_learned_norm_gains_multiply_in_prediction,
    test_norm_prediction_includes_epsilon_and_layer_centring,
    test_parameterless_default_epsilon_uses_model_dtype_for_prediction_and_execution,
    test_l2_prediction_matches_torch_across_dimensions_and_epsilon,
    test_layer_norm_states_its_centring_assumption,
    test_constant_norm_gain_scales_learned_gain_gradient_law,
    test_layer_norm_backward_centring_constant_matches_torch,
    test_first_step_rules_of_the_covered_primitives_match_the_measured_step,
    test_spectral_transforms_first_steps_match_the_measured_step,
    test_muons_step_size_is_inside_the_proved_rank_cap_bracket,

)

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_function_space_groups_aligned_part_matches_measurement"})
