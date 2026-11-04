"""Kimi K3 replica, with AttnRes and with a plain residual stream: the Muon derivations, K3's own optimizer assignment
(`geometry.MOONLIGHT`) and the AttnRes comparison (see `test_frontier_replicas.py`)."""

from tensor_engine import Mono

from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import rules

F = Mono.of


shared.define_tests(globals())


def test_rms_matched_muon_does_not_transfer_across_width_on_its_own(replica_tier):
    """Moonlight / Kimi / DeepSeek's update-RMS matching (gamma sqrt(max(n, m)) NS(M)) pins the update's entries, so
    the engine's maximal-update lr for a hidden matrix goes as n^-1/2 (published: one width-independent lr)."""
    _, r = rules("kimi_k3", "moonlight", replica_tier)
    assert r["blocks.0.layers.0.moe.shared.0.w1.weight"].lr.get("width") == F(width="-1/2").get("width")


def test_attnres_rules_carry_no_depth_factor_in_lr(replica_tier):
    _, r = rules("kimi_k3", "muon", replica_tier)
    assert all(rule.lr is None or rule.lr.get("depth") == 0 for rule in r.values())
    _, r = rules("kimi_k3_residual", "muon", replica_tier)
    assert r["blocks.0.layers.0.mixer.o_proj.weight"].lr.get("depth") == -1
