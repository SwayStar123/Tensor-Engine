"""The scales derived on separate axes restrict, on every diagonal of their axes, to those derived there, up to a
gauge, or say why not (`tests.ray_restriction_audit`)."""
from fractions import Fraction

import pytest

from tensor_engine import derive_for
from tensor_engine.exponents import ray_label
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.ray_restriction_audit import check_ray_restriction, diagonals

CASES = (
    ("readout_stack", "sgd"),       # a zero-init writer, its joint solve the per-axis product; a multiplier free on depth
    ("deep_alpha_half", "adam"),    # the score multiplier free on width alone: a gauge against the q / k norm gains
    ("deep_modern_tied_pos", "adam"),   # three axes, positions among them; tied unembed lazy jointly on positions-width
    ("deep_biases_posembed", "sgd"),    # a pruned key bias
    ("hourglass", "adam"),          # crossed fans: a coupled init
    ("moe", "sgd"),                 # experts, width and tokens
)


# Diagonals where the separate point differs and the separate derivation keeps its order solution (its desideratum's
# witness falls short there, no conflict proved), with the parameters whose init or update differ there.
# deep_modern_tied_pos: the tied unembed's attained change max(positions^-1/2, n^-1/2) is lazy on that diagonal only;
# the joint solve meets it with ln_f's init t^-1/2.
CONFLICTED = {("deep_modern_tied_pos", "adam"): {
    ("positions", "width"): ["ln_f's init and update move apart: t^(-1/2), 1 to 1, 1"]}}


@pytest.mark.parametrize("graph,optimizer", CASES, ids=["/".join(case) for case in CASES])
def test_separate_rules_restrict_to_the_rules_derived_on_each_diagonal(graph, optimizer):
    g = GRAPHS[graph]()
    separate = derive_for(g, OPTIMIZERS[optimizer])
    found = check_ray_restriction(g, OPTIMIZERS[optimizer], diagonals(g))
    expected = CONFLICTED.get((graph, optimizer), {})
    assert set(found) == set(expected), found
    for ray, moved in expected.items():
        label = ray_label(dict.fromkeys(ray, Fraction(1)))
        assert label in separate.coupled_unmet and label not in separate.desiderata_conflicts
        assert [p for p in found[ray] if "move apart" in p] == moved, found[ray]


@pytest.mark.parametrize("rates,free", [({"depth": 1, "outer": 1}, ("t",)), ({"inner": 1, "outer": 1}, ())])
def test_a_multiplier_stays_free_on_a_ray_one_of_its_free_axes_grows_on(rates, free):
    along = GRAPHS["readout_stack"]().along({axis: Fraction(rate) for axis, rate in rates.items()})
    assert [op.free_axes for op in along.ops if op.free_axes is not None] == [free]
