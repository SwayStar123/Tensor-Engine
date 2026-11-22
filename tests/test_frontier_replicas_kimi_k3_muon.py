"""Kimi K3 replica, with AttnRes and with a plain residual stream: the Muon derivations, K3's own optimizer assignment
(`geometry.MOONLIGHT`); the AttnRes comparison is on the frozen rows (`test_propagation_prereg.py`)."""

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
