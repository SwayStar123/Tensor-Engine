"""Kimi K3 replica: the derivation under every optimizer assignment (see `test_frontier_replicas.py`)."""
import pytest

from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import F, rules


PAIRS = [("kimi_k3", "adam"),
         ("kimi_k3", "muon"),
         ("kimi_k3", "dual"),
         ("kimi_k3", "hyperp"),
         ("kimi_k3", "moonlight")]


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_replica_issues_are_exactly_the_known_degenerate_reads(model, optimizer):
    shared.check_replica_issues(model, optimizer)


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate(model, optimizer):
    shared.check_sinkhorn_reads(model, optimizer)


@pytest.mark.parametrize("model", ["kimi_k3"])
def test_moe_replica_runs_and_traces_along_each_axis(model):
    shared.check_moe_replica_runs_and_traces_along_each_axis(model)


@pytest.mark.parametrize("model", ["kimi_k3"])
def test_liveness_matches_the_replica_modules_gradients(model):
    shared.check_liveness_matches_the_replica_modules_gradients(model)


def test_rms_matched_muon_does_not_transfer_across_width_on_its_own():
    """Moonlight / Kimi / DeepSeek's update-RMS matching (gamma sqrt(max(n, m)) NS(M)) pins the update's entries, so
    the engine's maximal-update lr for a hidden matrix goes as n^-1/2 (published: one width-independent lr)."""
    _, r = rules("kimi_k3", "moonlight")
    assert r["blocks.0.layers.0.moe.shared.0.w1.weight"].lr.get("width") == F(width="-1/2").get("width")
