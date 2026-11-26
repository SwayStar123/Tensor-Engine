"""Adam derivation and trace structure of the Kimi K3 replica with a plain residual stream."""

import pytest

from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import registry, rules
from tests.propagation_prereg_shared import GROWN_MAP_ISSUE, MOE_ISSUES, Issue

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_k3_norms_on_vanishing_inputs_carry_the_eps_crossover",
    "test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
})


shared.define_tests(globals())


def _grown(d):
    """The replica's uncertified grown maps (`MOE_ISSUES`): its only unresolved issues."""
    return [Issue(pattern, use) for pattern, use in MOE_ISSUES["kimi_k3_residual/adam"]
            if pattern is GROWN_MAP_ISSUE and use in d.graph.params]


@pytest.mark.full_replica
@shared.reading("kimi_k3_residual", "adam")
def test_k3_norms_on_vanishing_inputs_carry_the_eps_crossover():
    """K3's vanishing norm inputs carry an eps crossover along every dominant-epsilon axis. The KDA layers' head-wise
    norms read per-head stacks of n^-1/2 init (`grouped.PROPAGATION_FAN_OUT`): O(1), no crossover."""
    d, _ = rules("kimi_k3_residual", "adam", "full")
    notes = sorted(d.eps_crossovers())
    expected = sorted([("blocks.0.layers.3.mixer.kv_norm.weight", "width"),
                       *((f"blocks.0.layers.{k}.moe.norm.weight", "granularity") for k in range(4))])
    assert d.unresolved == _grown(d) and notes == expected


@pytest.mark.slow
@shared.reading("kimi_k3_residual", "adam")
def test_k3_norms_on_vanishing_inputs_carry_the_eps_crossover_per_layer(replica_tier):
    """The same crossovers generated from the replica's layers: the MLA layer's KV norm along width, each LatentMoE's
    norm along granularity."""
    d, _ = rules("kimi_k3_residual", "adam", replica_tier)
    rep = registry(replica_tier)["kimi_k3_residual"]
    layers = len(rep.build(**rep.defaults).blocks[0].layers)
    notes = sorted(d.eps_crossovers())
    expected = sorted([(f"blocks.0.layers.{layers - 1}.mixer.kv_norm.weight", "width"),
                       *((f"blocks.0.layers.{k}.moe.norm.weight", "granularity") for k in range(layers))])
    assert d.unresolved == _grown(d) and notes == expected
