"""Rulecheck differential tests grouped for loadfile distribution."""
from tests.rulecheck_differential_shared import (
    test_pool_forward_sees_mean_term_and_value_independence,
    test_pool_delta_sees_independent_activation_gain,
    test_pool_delta_sees_logits_or_bias_change_without_values_change,
    test_hyper_residual_branch_gradient_rejects_always_coherent,
    test_hyper_residual_growing_branch_gradients_match_model,
    test_delta_rule_same_qk_uses_coherent_growing_key_contraction,
    test_mix_growing_sum_gains_are_distinct,
    test_mix_delta_isolates_each_input,
    test_depth_read_delta_isolates_each_input,
    test_depth_read_delta_separates_query_contributions,
    test_depth_push_delta_uses_growing_dilution,
    test_depth_push_delta_isolates_each_input,
    test_shortconv_growing_kernel_isolates_each_delta_contribution,
    test_sink_softmax_growing_keys_isolates_each_delta_contribution,
    test_grouped_routing_encodes_absent_valid_and_invalid_distinctly,
    test_linear_output_routing_changes_query_and_answer,
)
