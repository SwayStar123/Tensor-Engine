"""Adam derivation and trace structure of the Kimi K3 replica with AttnRes."""

from tests import frontier_replicas_shared as shared

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
})


shared.define_tests(globals())
