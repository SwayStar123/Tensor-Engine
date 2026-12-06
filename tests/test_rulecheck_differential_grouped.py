from tests.rulecheck_differential_shared import (
    test_grouped_backward_position_override_changes_query_and_answer,
    test_grouped_action_position_override_changes_forward_query_and_answer,
    test_batched_grouped_output_routing_is_distinct_and_sparse,
    test_broadcast_grouped_output_routing_is_an_error,
    test_grouped_lookup_uses_one_selected_column_and_dense_uses_member_fan_in,
    test_sweep_comparison_sees_a_loop_change,
    test_comparison_sees_a_lookup_wiring_bug,
)
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/primitives/", "tensor_engine/rules.py", "tensor_engine/rulelang/",
                                   "formal/TensorEngine/Ops/", "formal/TensorEngine/Rules/",
                                   "tensor_engine/torch_ops.py", "tests/rulecheck_differential_shared.py")
