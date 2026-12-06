from tests.rulecheck_differential_shared import (
    test_copy_axis_name_is_encoded,
    test_each_propagated_channel_is_its_own_query,
    test_comparison_sees_the_grown_map_channel,
    test_sweep_compares_both_stream_values,
    test_pool_forward_sees_mean_term_and_value_independence,
    test_pool_delta_sees_independent_activation_gain,
    test_pool_delta_sees_logits_or_bias_change_without_values_change,
    test_hyper_residual_delta_reads_the_deviation_and_the_defect,
    test_fixed_sum_mix_delta_reads_the_values_deviation,
    test_delta_rule_same_qk_uses_coherent_growing_key_contraction,
    test_mix_growing_sum_gains_are_distinct,
    test_a_per_op_activation_alignment_is_queried_as_that_ops_alignment,
    test_a_per_op_activation_alignment_agrees_with_the_lean_rules,
    test_mix_delta_isolates_each_input,
    test_depth_read_delta_isolates_each_input,
    test_depth_read_delta_separates_query_contributions,
    test_depth_push_delta_isolates_each_input,
    test_shortconv_growing_kernel_isolates_each_delta_contribution,
    test_sink_softmax_growing_keys_isolates_each_delta_contribution,
    test_grouped_routing_encodes_absent_valid_and_invalid_distinctly,
    test_linear_output_routing_changes_query_and_answer,
)
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/primitives/", "tensor_engine/rules.py", "tensor_engine/rulelang/",
                                   "formal/TensorEngine/Ops/", "formal/TensorEngine/Rules/",
                                   "tensor_engine/torch_ops.py", "tests/rulecheck_differential_shared.py")
