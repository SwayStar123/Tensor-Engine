from tests.rulecheck_differential_shared import helper_only_attribute_read_test

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_helper_only_attribute_read_fails_encoding_coverage"})

test_helper_only_attribute_read_fails_encoding_coverage = helper_only_attribute_read_test("contains")
