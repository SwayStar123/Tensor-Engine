from tests.rulecheck_differential_shared import (
    helper_only_attribute_read_test,
    test_a_coherent_mean_witnessed_on_a_snapshot_of_its_op_agrees_with_lean,
    test_term_chart_reaches_lean,
    test_term_broadcast_pullbacks_reach_lean,
    test_every_attribute_witness_pair_is_consumed_by_protocol,
    test_every_modelled_rule_attribute_has_a_protocol_encoding,
    test_every_scale_a_rule_reads_is_moved,
)

test_helper_only_attribute_read_fails_encoding_coverage = helper_only_attribute_read_test("subscript")
