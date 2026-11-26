from tests.rulecheck_differential_shared import (
    test_a_call_answers_what_expected_answer_does,
    test_a_mutated_corpus_stream_leaves_later_streams_untouched,
    test_attribute_witness_search_restores_owner_attributes,
    test_supplemental_calls_are_built_independently,
)

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_a_mutated_corpus_stream_leaves_later_streams_untouched",
    "test_attribute_witness_search_restores_owner_attributes",
})
