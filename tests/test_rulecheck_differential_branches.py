"""Branch-gate checks that do not read the attribute corpus (its consumers live in
`test_rulecheck_differential_attributes_core.py`, so `--dist loadfile` builds it once)."""
from tests.rulecheck_differential_shared import (
    test_lean_takes_the_flag_arms_python_takes_on_the_range_graph,
    test_regime_evaluators_agree_on_nonzero_gain_and_missing_gain,
    test_the_gate_catches_a_rule_branch_no_query_reaches,
)

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_the_gate_catches_a_rule_branch_no_query_reaches"})
