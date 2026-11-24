"""The depth-stack mutation that needs a separate xdist worker."""
import pytest

from tests.test_conformance import DEPTH_STACK_DELTA_UP, _assert_mutation_seen, _case_mutations


@pytest.mark.parametrize("kind,rule,sign", [DEPTH_STACK_DELTA_UP])
def test_primitive_case_fires_on_a_mutated_own_rule(kind, rule, sign):
    """Negative control of `test_primitive_case`: see `_assert_mutation_seen`."""
    _assert_mutation_seen(kind, rule, sign, _case_mutations(kind, rule, sign))
