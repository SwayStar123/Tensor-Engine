"""Kimi K3 replica with a plain residual stream: its derivations and the AttnRes comparison (see
`test_frontier_replicas.py`)."""
import pytest

from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import rules


PAIRS = [("kimi_k3_residual", "adam"),
         ("kimi_k3_residual", "muon"),
         ("kimi_k3_residual", "dual")]


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_replica_issues_are_exactly_the_known_degenerate_reads(model, optimizer):
    shared.check_replica_issues(model, optimizer)


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate(model, optimizer):
    shared.check_sinkhorn_reads(model, optimizer)


@pytest.mark.parametrize("model", ["kimi_k3_residual"])
def test_moe_replica_runs_and_traces_along_each_axis(model):
    shared.check_moe_replica_runs_and_traces_along_each_axis(model)


@pytest.mark.parametrize("model", ["kimi_k3_residual"])
def test_liveness_matches_the_replica_modules_gradients(model):
    shared.check_liveness_matches_the_replica_modules_gradients(model)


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
