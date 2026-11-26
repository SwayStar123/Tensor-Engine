from tests.rulecheck_differential_shared import (
    helper_only_attribute_read_test,
    test_every_attribute_witness_pair_is_consumed_by_protocol,
    test_every_modelled_rule_attribute_has_a_protocol_encoding,
)

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_every_modelled_rule_attribute_has_a_protocol_encoding",
    "test_helper_only_attribute_read_fails_encoding_coverage",
})

test_helper_only_attribute_read_fails_encoding_coverage = helper_only_attribute_read_test("subscript")
