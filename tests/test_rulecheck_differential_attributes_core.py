from tests.rulecheck_differential_shared import (
    test_attribute_discovery_query_paths_cover_corpus_assumptions,
    test_attribute_corpus_preserves_mutated_query_owners,
    test_slots_attribute_witness_encoding,
    test_sweep_carries_the_copy_deviations,
    test_record_skips_only_repeated_calls_of_the_recording_rules,
    test_record_of_only_one_rule_and_kind_records_the_full_runs_calls_of_it,
    test_sweep_query_reuses_recorded_propagation,
    test_every_attribute_read_is_owed_a_witness,
    test_attribute_discovery_tracks_graph_and_other_owner_snapshots,
    test_attribute_snapshots_reuse_owners_across_read_sets,
    test_rule_attribute_values_cannot_be_discarded,
    test_every_branch_of_a_modelled_rule_is_exercised,
    test_every_rule_set_branch_is_exercised,
    test_lean_rule_model_equals_rules_py,
    test_attribute_reads_are_recorded_only_while_a_rule_executes_and_only_for_attrs,
    test_serialization_caches_equal_fresh_formatting,
    test_shared_copies_share_a_graph_until_a_copied_object_changes,
    test_corpus_with_shared_copies_equals_the_corpus_with_a_fresh_deepcopy_per_version,
)

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_attribute_corpus_preserves_mutated_query_owners",
    "test_attribute_discovery_query_paths_cover_corpus_assumptions",
    "test_every_branch_of_a_modelled_rule_is_exercised",
    "test_every_rule_set_branch_is_exercised",
})
