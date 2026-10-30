"""Kimi K3 replica, with AttnRes and with a plain residual stream: the derivation under every optimizer assignment and
the AttnRes comparison (see `test_frontier_replicas.py`)."""

from tensor_engine import Mono

from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import rules

F = Mono.of


shared.define_tests(globals(), "kimi_k3")


def test_rms_matched_muon_does_not_transfer_across_width_on_its_own():
    """Moonlight / Kimi / DeepSeek's update-RMS matching (gamma sqrt(max(n, m)) NS(M)) pins the update's entries, so
    the engine's maximal-update lr for a hidden matrix goes as n^-1/2 (published: one width-independent lr)."""
    _, r = rules("kimi_k3", "moonlight")
    assert r["blocks.0.layers.0.moe.shared.0.w1.weight"].lr.get("width") == F(width="-1/2").get("width")


def test_k3_norms_on_vanishing_inputs_carry_the_eps_note():
    """K3's vanishing norm inputs report every dominant-epsilon axis."""
    d, _ = rules("kimi_k3_residual", "adam")
    notes = sorted((i.split()[0], i.split(" along ", 1)[1].split(" (stated ", 1)[0]) for i in d.assumed)
    expected = sorted([
        ("blocks.0.layers.3.mixer.kv_norm.weight", "width"), ("rms_norm", "width"), ("rms_norm_1", "width"),
        ("rms_norm_2", "width"), *((f"normalize{s}", "width") for s in ("", "_1", "_2", "_3", "_4", "_5")),
        *((f"blocks.0.layers.{k}.moe.norm.weight", "granularity") for k in range(4))])
    assert d.issues == [] and notes == expected


def test_attnres_rules_carry_no_depth_factor_in_lr():
    _, r = rules("kimi_k3", "muon")
    assert all(rule.lr is None or rule.lr.get("depth") == 0 for rule in r.values())
    _, r = rules("kimi_k3_residual", "muon")
    assert r["blocks.0.layers.0.mixer.o_proj.weight"].lr.get("depth") == -1
