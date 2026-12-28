"""The scales derived on separate axes restrict, on every diagonal of their axes, to those derived there, up to a
gauge, or say why not (`tests.ray_restriction_audit`)."""
from fractions import Fraction

import pytest

from tensor_engine import derive_for
from tensor_engine.exponents import ray_label
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.ray_restriction_audit import check_ray_restriction, diagonals, stated_conflict

CASES = (
    ("readout_stack", "sgd"),       # a zero-init writer, its joint solve the per-axis product; a multiplier free on depth
    ("deep_alpha_half", "adam"),    # the score multiplier free on width alone: a gauge against the q / k norm gains
    ("deep_modern_tied_pos", "adam"),   # three axes, positions among them; tied unembed lazy jointly on positions-width
    ("deep_biases_posembed", "sgd"),    # a pruned key bias
    ("hourglass", "adam"),          # crossed fans: a coupled init
    ("moe", "sgd"),                 # experts, width and tokens
)


@pytest.mark.parametrize("graph,optimizer", CASES, ids=["/".join(case) for case in CASES])
def test_separate_rules_restrict_to_the_rules_derived_on_each_diagonal(graph, optimizer):
    g = GRAPHS[graph]()
    stated = derive_for(g, OPTIMIZERS[optimizer]).desiderata_conflicts
    found = check_ray_restriction(g, OPTIMIZERS[optimizer], diagonals(g))
    unstated = {ray: why for ray, why in found.items()
                if ray_label(rays := dict.fromkeys(ray, Fraction(1))) not in stated
                or why != [stated_conflict(stated[ray_label(rays)])]}
    assert not unstated, unstated


@pytest.mark.parametrize("rates,free", [({"depth": 1, "outer": 1}, ("t",)), ({"inner": 1, "outer": 1}, ())])
def test_a_multiplier_stays_free_on_a_ray_one_of_its_free_axes_grows_on(rates, free):
    along = GRAPHS["readout_stack"]().along({axis: Fraction(rate) for axis, rate in rates.items()})
    assert [op.free_axes for op in along.ops if op.free_axes is not None] == [free]
