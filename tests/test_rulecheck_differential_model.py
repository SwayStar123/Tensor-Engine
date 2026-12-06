from tests.rulecheck_differential_shared import (
    test_comparison_sees_a_wiring_bug,
    test_comparison_sees_the_tied_and_copy_sum_readings,
    test_comparison_sees_a_dropout_wiring_bug,
    test_comparison_sees_each_depth_stack_direction_mutated,
)
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/primitives/", "tensor_engine/rules.py", "tensor_engine/rulelang/",
                                   "formal/TensorEngine/Ops/", "formal/TensorEngine/Rules/",
                                   "tensor_engine/torch_ops.py", "tests/rulecheck_differential_shared.py")
