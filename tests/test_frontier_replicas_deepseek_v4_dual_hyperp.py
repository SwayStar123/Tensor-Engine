"""DeepSeek-V4 replica: the DUAL and HyperP derivations (see `test_frontier_replicas.py`)."""
import pytest

from tests import frontier_replicas_shared as shared


PAIRS = [("deepseek_v4", "dual"),
         ("deepseek_v4", "hyperp")]


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_replica_issues_are_exactly_the_known_degenerate_reads(model, optimizer):
    shared.check_replica_issues(model, optimizer)


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate(model, optimizer):
    shared.check_sinkhorn_reads(model, optimizer)

