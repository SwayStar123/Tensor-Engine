from tests.rulecheck_differential_shared import (
    test_finite_rank_helper_attribute_read_fails_encoding_coverage,
)

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_finite_rank_helper_attribute_read_fails_encoding_coverage"})
