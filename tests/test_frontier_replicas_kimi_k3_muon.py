"""Kimi K3 replica, with AttnRes and with a plain residual stream: the Muon derivations, K3's own optimizer assignment
(`geometry.MOONLIGHT`) and the AttnRes comparison (see `test_frontier_replicas.py`)."""

from tensor_engine import Mono

from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import rules

F = Mono.of


shared.define_tests(globals())


@shared.reading("kimi_k3", "moonlight")
def test_rms_matched_muon_does_not_transfer_across_width_on_its_own(replica_tier):
    """Moonlight / Kimi / DeepSeek's update-RMS matching (gamma sqrt(max(n, m)) NS(M)) pins the update's entries, so
    the engine's maximal-update lr for a hidden matrix goes as n^-1/2 (published: one width-independent lr)."""
    _, r = rules("kimi_k3", "moonlight", replica_tier)
    assert r["blocks.0.layers.0.moe.shared.0.w1.weight"].lr.get("width") == F(width="-1/2").get("width")


@shared.reading("kimi_k3", "muon")
def test_attnres_takes_its_pre_norm_twins_rules(replica_tier):
    """A depth stack is a residual stream read over n (findings 2026-11-19): every parameter AttnRes shares with its
    plain residual twin gets the twin's init and lr, depth factors included."""
    _, stacked = rules("kimi_k3", "muon", replica_tier)
    _, residual = rules("kimi_k3_residual", "muon", replica_tier)
    assert residual["blocks.0.layers.0.mixer.o_proj.weight"].lr.get("depth") == -1
    shared = stacked.keys() & residual.keys()
    assert shared
    for name in shared:
        assert (stacked[name].init_std, stacked[name].lr) == (residual[name].init_std, residual[name].lr), name
