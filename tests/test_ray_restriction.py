"""The scales derived on separate axes restrict, on every diagonal of their axes, to those derived there, up to a
gauge, or say why not (`tests.ray_restriction_audit`)."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import mlp_with_positions
from tensor_engine.parameterization import COEFFICIENTS, require_branch
from tensor_engine.sde import Undetermined
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.joint_router import heads_fan, joint_router
from tests.ray_restriction_audit import check_ray_restriction, diagonals

CASES = (
    ("readout_stack", "sgd"),       # a zero-init writer, its joint solve the per-axis product; a multiplier free on depth
    ("deep_alpha_half", "adam"),    # the score multiplier free on width alone: a gauge against the q / k norm gains
    ("deep_modern_tied_pos", "adam"),   # three axes, positions among them
    ("deep_biases_posembed", "sgd"),    # a pruned key bias
    ("hourglass", "adam"),          # crossed fans: a coupled init
)


@pytest.mark.parametrize("graph,optimizer", CASES, ids=["/".join(case) for case in CASES])
def test_separate_rules_restrict_to_the_rules_derived_on_each_diagonal(graph, optimizer):
    g = GRAPHS[graph]()
    assert not (found := check_ray_restriction(g, OPTIMIZERS[optimizer], diagonals(g))), found


@pytest.mark.parametrize("rates,free", [({"depth": 1, "outer": 1}, ("t",)), ({"inner": 1, "outer": 1}, ())])
def test_a_multiplier_stays_free_on_a_ray_one_of_its_free_axes_grows_on(rates, free):
    along = GRAPHS["readout_stack"]().along({axis: Fraction(rate) for axis, rate in rates.items()})
    assert [op.free_axes for op in along.ops if op.free_axes is not None] == [free]



def test_a_mixed_transfer_reads_only_the_coefficients_checked_on_its_direction():
    """Exponents are piecewise linear in the direction. Wider with fewer heads (b = width heads still grows) is read on
    its cone: W_ba's init std heads^-1 n^(-1/2) gives 1 at width x256, heads /16 where fan_in^(-1/2) is 1/4, refused;
    its lr is the cone's, read. Wider with fewer experts (no size mixes them) is read from the smaller corner: every
    coefficient holds. A router whose fan-in mixes them has neither reading. The orthant's diagonal restricts to its
    own derivation."""
    g = heads_fan()
    d = derive_for(g, ADAM)
    ray = {"width": Fraction(1), "heads": Fraction(-1, 2)}
    own = derive_for(g.along(ray), ADAM)
    assert d.exponent_at("sigma", "W_ba", ray) == own.params["W_ba"].sigma.get("t") == Fraction(-1, 4)
    assert d.rules_along(ray) == own.rules_along({"t": Fraction(1)})
    rule = parameterize(d, ADAM)["W_ba"]
    build = {"width": 256, "heads": Fraction(1, 16)}
    with pytest.raises(DerivationError, match=r"W_ba at heads=1/16, width=256 init_std: heads\^-1 n\^\(-1/2\) does not "
                                              "hold with heads below the base"):
        require_branch(rule, build, ("init_std",))
    require_branch(rule, build, ("lr",))
    corner = {"width": 4, "experts": Fraction(1, 2)}
    for rule in parameterize(derive_for(joint_router(), ADAM), ADAM).values():
        require_branch(rule, corner, COEFFICIENTS)
    with pytest.raises(DerivationError, match="experts\\^-1 n mix a growing and a shrinking axis"):
        require_branch(parameterize(derive_for(joint_router(-1), ADAM), ADAM)["W_logits"], corner, ("lr",))
    assert not (found := check_ray_restriction(g, ADAM, diagonals(g))), found


def test_a_joint_reading_its_own_ray_derivation_disagrees_with_is_refused_by_every_reader():
    """mlp_with_positions holds W_out's init at its per-axis product n^-1, read t^-1 on the diagonal, where the
    diagonal's own derivation gives t^(-3/4) at the same update: no rescaling, so every joint reading there is refused,
    naming both; each axis alone reads as before. With the inits independent of positions alone no ray derivation
    keeps that request: refused too."""
    d = derive_for(mlp_with_positions(), ADAM)
    ray = {"positions": Fraction(1), "width": Fraction(1)}
    readings = (d.ray_refusal(ray), d.exponent_at("sigma", "W_out", ray), d.exponent_at("forward", "W_out", ray),
                d.rules_along(ray), d.unsound_along(ray))
    assert all(isinstance(r, Undetermined) and "t^(-3/4), t^(-1/2) to t^-1, t^(-1/2)" in r.reason
               for r in readings), readings
    assert all(d.ray_refusal({axis: Fraction(1)}) is None for axis in ray)
    independent = derive_for(mlp_with_positions(), ADAM, init_independent_of=("positions",)).ray_refusal(ray)
    assert "cannot keep the inits independent of positions alone" in independent.reason


def test_a_moe_router_init_held_against_its_width_diagonals_is_refused_there_only():
    """moe under SGD holds W_router's init, a crossed fan's, at n^-1; each diagonal width grows on derives it at
    t^(-1/2): those readings are refused, naming both; experts with granularity restrict to their own derivation."""
    g = GRAPHS["moe"]()
    found = check_ray_restriction(g, OPTIMIZERS["sgd"], diagonals(g))
    assert set(found) == {("experts", "width"), ("granularity", "width")}, found
    assert all("W_router's init and update move apart: t^(-1/2), t^-1 to t^-1, t^-1" in why for (why,) in
               found.values()), found

