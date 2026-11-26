"""DeepSeek-V4 replica: the DUAL and HyperP derivations (see `test_frontier_replicas.py`)."""

from tests import frontier_replicas_shared as shared

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    # the same reading of V4's fused mHC block (replica classes, MLP body) is fast under every optimizer in
    # test_mhc_depth.py::test_fused_mhc_projection_has_no_upper_bound_gradient_under_every_frontier_optimizer;
    # the replica's attention / MoE bodies stay fast only in the Muon replica's case
    "test_mhc_mixing_only_gradients_are_upper_bounds",
    "test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
})


shared.define_tests(globals())
