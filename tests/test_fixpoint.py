"""`fixpoint.least_fixed_point`: closed forms, refusals, and random monotone systems against a long exact Kleene
iteration (iterates stay below the least fixed point, converge to it, and it is an exact fixed point)."""
import random
from fractions import Fraction

import pytest

from tensor_engine import Mono
from tensor_engine.exponents import ONE, mono_max, mono_min
from tensor_engine.fixpoint import Unsolved, least_fixed_point

n = Mono.of
x, y = n(x=1), n(y=1)
RAYS = [{"width": Fraction(1), "depth": Fraction(0)}, {"width": Fraction(0), "depth": Fraction(1)},
        {"width": Fraction(1), "depth": Fraction(2)}]


def test_a_contraction_with_a_floor_solves_to_the_geometric_sum():
    """x = max(a, b + x/2): x >= a and x >= 2b (x/2 + b <= x iff x >= 2b)."""
    a, b = n(width=1), n(depth=1)
    assert least_fixed_point({"x": mono_max([a, b + x / 2])}) == {"x": mono_max([a, b * 2])}


def test_a_capped_contraction_is_capped_at_its_threshold():
    """x = max(a, min(c, b + x/2)): the group's least pre-fixed point is min(c, 2b)."""
    a, b, c = n(width=1), n(depth=1), n(depth=3)
    system = {"x": mono_max([a, mono_min([c, b + x / 2])])}
    assert least_fixed_point(system) == {"x": mono_max([a, mono_min([c, b * 2])])}


def test_a_two_variable_cycle_with_slopes_one_half():
    """x = max(a, y/2), y = max(b, x/2): x = max(a, b/2, x/4) = max(a, b/2), and symmetrically y = max(b, a/2)."""
    a, b = n(width=1), n(depth=1)
    solved = least_fixed_point({"x": mono_max([a, y / 2]), "y": mono_max([b, x / 2])})
    assert solved == {"x": mono_max([a, b / 2]), "y": mono_max([b, a / 2])}


def test_an_identity_piece_leaves_the_range_floor():
    """x = max(x, a): every x >= 0 with a <= x is a fixed point, the least one is max(0, a)."""
    a = n(width=1)
    assert least_fixed_point({"x": mono_max([x, a])}) == {"x": mono_max([ONE, a])}


def test_a_hidden_slope_two_branch_does_not_raise_the_least_fixed_point_to_two():
    """x = max(x, 1, min(1 + x/2, max(31/16, 2x - 2))), in width exponents: the iterates from 1 approach 2, the fixed
    point of 1 + x/2, but there the min is already on its 2x - 2 piece and 31/16 is a fixed point below it."""
    one = n(width=1)
    inner = mono_min([one + x / 2, mono_max([n(width="31/16"), x * 2 - n(width=2)])])
    assert least_fixed_point({"x": mono_max([x, one, inner])}) == {"x": n(width="31/16")}


@pytest.mark.parametrize("system, why", [
    ({"x": mono_max([ONE, x + n(width=1)])}, "slope-1 piece of undecided sign"),
    ({"x": n(x=-1, width=1)}, "not monotone"),
    ({"x": mono_max([n(width=1), x * 2 - n(width=1)])}, "least solution is not decided on every ray"),
])
def test_systems_outside_the_class_are_refused_with_their_reason(system, why):
    """A slope-1 piece with a positive constant (x = max(1, x + n)), a negative variable power, and an expansive
    piece (2x - n) no other group covers."""
    with pytest.raises(Unsolved, match=why):
        least_fixed_point(system)


def _random_system(rng: random.Random) -> dict[str, list[list[tuple[dict, dict]]]]:
    """variable -> groups of monomials (axis powers, variable powers), each monomial's variable powers summing to at
    most 3/4 (slope < 1 in the sup norm), plus the variable's identity piece and the floor 0."""
    names = ["x", "y", "z"][:rng.randint(1, 3)]
    powers = [Fraction(k, 4) for k in range(4)]
    axis_powers = [Fraction(k, 2) for k in range(-2, 3)]

    def monomial():
        axes = {a: rng.choice(axis_powers) for a in ("width", "depth")}
        slopes = {v: rng.choice(powers) for v in names}
        return axes, (slopes if sum(slopes.values()) <= Fraction(3, 4) else {})

    system = {}
    for v in names:
        groups = [[monomial() for _ in range(rng.randint(1, 2))] for _ in range(rng.randint(1, 3))]
        system[v] = groups + [[({}, {v: Fraction(1)})], [({}, {})]]
    return system


def _scale(groups):
    def mono(axes, slopes):
        return Mono.from_dict({**axes, **slopes})
    return mono_max([mono_min([mono(*m) for m in g]) for g in groups])


def _applied(system, ray, values):
    """The system's map at ``values`` on ``ray``, evaluated exactly from its spec."""
    return {v: max(min(sum(p * ray[a] for a, p in axes.items()) + sum(p * values[w] for w, p in slopes.items())
                       for axes, slopes in g) for g in groups) for v, groups in system.items()}


@pytest.mark.parametrize("seed", range(30))
def test_random_systems_match_a_long_exact_kleene_iteration(seed):
    system = _random_system(random.Random(seed))
    solved = least_fixed_point({v: _scale(groups) for v, groups in system.items()})
    for ray in RAYS:
        star = {v: solved[v].at(ray) for v in system}
        assert _applied(system, ray, star) == star
        iterate = dict.fromkeys(system, Fraction(0))
        for _ in range(200):
            iterate = _applied(system, ray, iterate)
            assert all(iterate[v] <= star[v] for v in system)
        assert all(star[v] - iterate[v] < Fraction(1, 2 ** 40) for v in system)
