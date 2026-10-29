"""DeepSeek-V4.1-Flash replica: the Muon derivation and the model's own optimizer assignment (see
`test_frontier_replicas.py`)."""
import pytest

from tests import frontier_replicas_shared as shared


PAIRS = [("deepseek_v41", "muon"),
         ("deepseek_v41", "deepseek_v41")]


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_replica_issues_are_exactly_the_known_degenerate_reads(model, optimizer):
    shared.check_replica_issues(model, optimizer)


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate(model, optimizer):
    shared.check_sinkhorn_reads(model, optimizer)

