"""Kimi K3 replica, with AttnRes and with a plain residual stream: the Adam derivations, K3's HyperP derivation and the
trace structure (see `test_frontier_replicas.py`)."""

import pytest

from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import registry, rules


shared.define_tests(globals())


@pytest.mark.full_replica
def test_k3_norms_on_vanishing_inputs_carry_the_eps_note():
    """K3's vanishing norm inputs report every dominant-epsilon axis."""
    d, _ = rules("kimi_k3_residual", "adam", "full")
    notes = sorted((i.split()[0], i.split(" along ", 1)[1].split(" (stated ", 1)[0]) for i in d.assumed)
    expected = sorted([
        ("blocks.0.layers.3.mixer.kv_norm.weight", "width"), ("rms_norm", "width"), ("rms_norm_1", "width"),
        ("rms_norm_2", "width"), *((f"normalize{s}", "width") for s in ("", "_1", "_2", "_3", "_4", "_5")),
        *((f"blocks.0.layers.{k}.moe.norm.weight", "granularity") for k in range(4))])
    assert d.issues == [] and notes == expected


@pytest.mark.slow
def test_k3_norms_on_vanishing_inputs_carry_the_eps_note_per_layer(replica_tier):
    """The same notes generated from the replica's layers: each KDA layer's head-wise RMSNorm and L2-normalised q / k
    and the MLA layer's KV norm along width, each LatentMoE's norm along granularity (functional ops numbered in
    order)."""
    d, _ = rules("kimi_k3_residual", "adam", replica_tier)
    rep = registry(replica_tier)["kimi_k3_residual"]
    layers = len(rep.build(**rep.defaults).blocks[0].layers)
    kda = layers - 1

    def numbered(op, count):
        return [op + (f"_{i}" if i else "") for i in range(count)]

    notes = sorted((i.split()[0], i.split(" along ", 1)[1].split(" (stated ", 1)[0]) for i in d.assumed)
    expected = sorted([(f"blocks.0.layers.{kda}.mixer.kv_norm.weight", "width"),
                       *((op, "width") for op in numbered("rms_norm", kda) + numbered("normalize", 2 * kda)),
                       *((f"blocks.0.layers.{k}.moe.norm.weight", "granularity") for k in range(layers))])
    assert d.issues == [] and notes == expected
