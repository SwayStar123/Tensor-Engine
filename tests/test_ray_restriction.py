"""The rules derived on separate axes restrict, on every diagonal of their axes, to the rules derived there, up to a gauge,
or say why not (`tests.ray_restriction_audit`)."""
import pytest

from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.ray_restriction_audit import check_ray_restriction, diagonals

CASES = (
    ("readout_stack", "sgd"),       # a zero-init writer's per-axis product kept and stated; a multiplier free on depth
    ("deep_alpha_half", "adam"),    # the score multiplier free on width alone: a gauge against the q / k norm gains
    ("deep_modern_tied_pos", "adam"),   # three axes, positions among them
    ("deep_biases_posembed", "sgd"),    # a pruned key bias
    ("hourglass", "adam"),          # crossed fans: a coupled init
    ("moe", "sgd"),                 # experts, width and tokens
)


@pytest.mark.parametrize("graph,optimizer", CASES, ids=["/".join(case) for case in CASES])
def test_separate_rules_restrict_to_the_rules_derived_on_each_diagonal(graph, optimizer):
    g = GRAPHS[graph]()
    assert not (found := check_ray_restriction(g, OPTIMIZERS[optimizer], diagonals(g))), found
