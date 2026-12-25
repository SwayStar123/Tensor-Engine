"""The scales derived on separate axes restrict, on every diagonal of their axes, to those derived there, up to a
gauge, or say why not (`tests.ray_restriction_audit`)."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, parameterize
from tensor_engine.errors import DerivationError
from tensor_engine.parameterization import require_branch
from tensor_engine.sde import Undetermined
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.ray_restriction_audit import check_ray_restriction, diagonals

CASES = (
    ("readout_stack", "sgd"),       # a zero-init writer, its joint solve the per-axis product; a multiplier free on depth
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


@pytest.mark.parametrize("rates,free", [({"depth": 1, "outer": 1}, ("t",)), ({"inner": 1, "outer": 1}, ())])
def test_a_multiplier_stays_free_on_a_ray_one_of_its_free_axes_grows_on(rates, free):
    along = GRAPHS["readout_stack"]().along({axis: Fraction(rate) for axis, rate in rates.items()})
    assert [op.free_axes for op in along.ops if op.free_axes is not None] == [free]



def _heads_fan():
    """in -> a -> b -> a -> out with a = width, b = width * heads."""
    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1, heads=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), a, "W_in"), "relu")
    h = g.act(g.linear(g.act(g.linear(h, b, "W_ab"), "relu"), a, "W_ba"), "relu")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def test_a_ray_or_build_with_a_shrinking_axis_is_refused_by_every_reader():
    """Scales are exact on the nonnegative orthant only: along width^1 heads^(-1/2) every size grows, yet the per-axis
    rules read there (W_ba's init std heads^-1 n^(-1/2) gives 1 at width x256, heads /16, not fan_in^(-1/2) = 1/4).
    The orthant's diagonal restricts to its own derivation."""
    g = _heads_fan()
    d = derive_for(g, ADAM)
    ray = {"width": Fraction(1), "heads": Fraction(-1, 2)}
    readings = (d.ray_refusal(ray), d.exponent_at("sigma", "W_ba", ray), d.exponent_at("forward", "W_ba", ray),
                d.rules_along(ray), d.unsound_along(ray))
    assert all(isinstance(r, Undetermined) and "heads shrink" in r.reason for r in readings), readings
    rule = parameterize(d, ADAM)["W_ba"]
    with pytest.raises(DerivationError, match="heads below the base"):
        require_branch(rule, {"width": 256, "heads": Fraction(1, 16)}, ("init_std",))
    require_branch(rule, {"width": 256, "heads": 16}, ("init_std",))
    assert not (found := check_ray_restriction(g, ADAM, diagonals(g))), found
