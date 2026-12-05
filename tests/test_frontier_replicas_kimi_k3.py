"""Adam derivation and trace structure of the Kimi K3 replica with a plain residual stream."""

import pytest

from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import registry, rules


shared.define_tests(globals())


@pytest.mark.full_replica
@shared.reading("kimi_k3_residual", "adam")
def test_k3_norms_on_vanishing_inputs_carry_the_eps_crossover():
    """K3's vanishing norm inputs carry an eps crossover along every dominant-epsilon axis. The KDA layers' head-wise
    norms read per-head stacks of n^-1/2 init (`grouped.PROPAGATION_FAN_OUT`): O(1), no crossover."""
    d, _ = rules("kimi_k3_residual", "adam", "full")
    notes = sorted(d.eps_crossovers())
    expected = sorted([("blocks.0.layers.3.mixer.kv_norm.weight", "width"),
                       *((f"blocks.0.layers.{k}.moe.norm.weight", "granularity") for k in range(4))])
    assert not d.unresolved and notes == expected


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
    assert not d.unresolved and notes == expected
