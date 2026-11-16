"""`fixpoint.least_fixed_point`: closed forms, refusals, and random monotone systems against a long exact Kleene
iteration (iterates stay below the least fixed point, converge to it, and it is an exact fixed point)."""
import random
from fractions import Fraction

import pytest

from tensor_engine import Mono
from tensor_engine.exponents import ONE, mono_max, mono_min
from tensor_engine.fixpoint import Unsolved, bounded, least_fixed_point

n = Mono.of
x, y = n(x=1), n(y=1)
RAYS = [{"width": Fraction(1), "depth": Fraction(0)}, {"width": Fraction(0), "depth": Fraction(1)},
        {"width": Fraction(1), "depth": Fraction(2)}]
GRID = [{"width": Fraction(w), "depth": Fraction(d)} for w in range(7) for d in range(7) if w or d]    # 48 rays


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


def test_different_nonzero_slopes_in_one_min():
    """x = max(n, min(L + x/2, n + x/4)): the group's thresholds 2L and 4n/3, its least pre-fixed point their min."""
    system = {"x": mono_max([n(width=1), mono_min([n(depth=1) + x / 2, n(width=1) + x / 4])])}
    assert least_fixed_point(system) == {"x": mono_max([n(width=1), mono_min([n(depth=2), n(width="4/3")])])}


def test_slope_one_channel_cycles():
    """x = max(n, y), y = max(L, x): x = y = max(n, L); with y - L feeding x instead, the cycle loses L (the slope-1
    piece's constant -L <= 0 constrains nothing): x = n, y = max(L, n)."""
    assert least_fixed_point({"x": mono_max([n(width=1), y]), "y": mono_max([n(depth=1), x])}) == {
        "x": mono_max([n(width=1), n(depth=1)]), "y": mono_max([n(width=1), n(depth=1)])}
    assert least_fixed_point({"x": mono_max([n(width=1), y - n(depth=1)]), "y": mono_max([n(depth=1), x])}) == {
        "x": n(width=1), "y": mono_max([n(width=1), n(depth=1)])}


def test_an_expansive_piece_whose_down_set_holds_the_floor_cuts_nothing():
    """x = max(n, 2x - n): 2x - n <= x iff x <= n, so the floor n is a fixed point, the least."""
    assert least_fixed_point({"x": mono_max([n(width=1), x * 2 - n(width=1)])}) == {"x": n(width=1)}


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
    ({"x": mono_max([n(width=1), x * 2 - n(depth=1)])}, "not decided by the threshold rule: .* an expansive piece"),
    ({"x": n(width=-1)}, "negative on some ray: no floor at 0"),
    ({"x": x / 2 - n(width=1)}, "negative on some ray: no floor at 0"),
    ({"x": mono_max([ONE, mono_min([x + n(width=1), n(width=2)])])}, "not decided by the threshold rule"),
])
def test_systems_outside_the_class_are_refused_with_their_reason(system, why):
    """A slope-1 piece with a positive constant (x = max(1, x + n)), a negative variable power, an expansive piece
    (2x - L) whose down-set (x <= L) misses the floor n on the width ray, maps without their floor at 0 (n^-1 and
    x/2 - n: not self-maps of x >= 0, so no least fixed point there), and max(0, min(x + w, 2w)) in exponents (w
    the width's), whose least fixed point 2w (the scale n^2) the threshold rule does not decide (a sound refusal)."""
    with pytest.raises(Unsolved, match=why):
        least_fixed_point(system)


def _random_system(rng: random.Random, steep: bool) -> dict[str, list[list[tuple[dict, dict]]]]:
    """variable -> groups of monomials (axis powers, variable powers), plus the variable's identity piece and the floor
    0: each monomial's variable powers sum to at most 3/4 (a contraction), or, ``steep``, a monomial can carry one
    slope of 1, 3/2 or 2 (slope-1 and expansive pieces)."""
    names = ["x", "y", "z"][:rng.randint(1, 3)]
    powers = [Fraction(k, 4) for k in range(4)]
    axis_powers = [Fraction(k, 2) for k in range(-2, 3)]

    def monomial():
        axes = {a: rng.choice(axis_powers) for a in ("width", "depth")}
        if steep and rng.random() < 0.3:
            return axes, {rng.choice(names): rng.choice([Fraction(1), Fraction(3, 2), Fraction(2)])}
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


def _matches_kleene(system, solved, steps: int) -> None:
    """On each ray: the solution is an exact fixed point and bounds the exact Kleene iterates from 0, which reach
    within 2^-40 of it."""
    for ray in RAYS:
        star = {v: solved[v].at(ray) for v in system}
        assert _applied(system, ray, star) == star
        iterate = dict.fromkeys(system, Fraction(0))
        for _ in range(steps):
            iterate = _applied(system, ray, iterate)
            assert all(iterate[v] <= star[v] for v in system)
        assert all(star[v] - iterate[v] < Fraction(1, 2 ** 40) for v in system)


@pytest.mark.parametrize("seed", range(30))
def test_random_contractions_match_a_long_exact_kleene_iteration(seed):
    """Slopes below 1: always solved."""
    system = _random_system(random.Random(seed), steep=False)
    _matches_kleene(system, least_fixed_point({v: _scale(groups) for v, groups in system.items()}), 200)


def test_random_steep_systems_are_solved_at_the_kleene_limit_or_refused():
    """Slope-1 and expansive pieces too: each system is refused (`Unsolved`) or its solution is the Kleene limit
    (a slope-1 piece settles in finitely many steps; the contracting parts converge geometrically)."""
    solved = 0
    for seed in range(200):
        system = _random_system(random.Random(seed), steep=True)
        try:
            found = least_fixed_point({v: _scale(groups) for v, groups in system.items()})
        except Unsolved:
            continue
        _matches_kleene(system, found, 300)
        solved += 1
    assert 0 < solved < 200     # both outcomes occur: the steep pieces are exercised either way


def test_a_jumping_least_fixed_point_is_bounded_by_its_threshold_inside_bounded():
    """x = max(0, min(x + w - d, w)) in exponents (w, d the width's and the depth's): the least fixed point is w where
    w > d and 0 where w <= d, a jump no envelope is. Refused exactly; inside `bounded`, the threshold w: exact on the
    width ray, a pre-fixed point above 0 on the depth-heavy ray (w + w - d <= w there), and the group reported."""
    system = {"x": mono_max([ONE, mono_min([x + n(width=1, depth=-1), n(width=1)])])}
    with pytest.raises(Unsolved, match="slope-1 piece of undecided sign"):
        least_fixed_point(system)
    with bounded() as raised:
        assert least_fixed_point(system) == {"x": n(width=1)}
    assert raised == ["x: its group min(L^-1 n x, n) holds a slope-1 piece of undecided sign; read at its threshold n"]


def test_bounded_solves_are_pre_fixed_points_above_the_kleene_limit_and_exact_where_decided():
    """The steep random systems: inside `bounded` a system the exact rule solves gets the same solution and reports
    nothing; one it refuses gets, where a threshold exists, a pre-fixed point (its map at the solution is at most the
    solution on every ray) above the Kleene iterates, or is refused as before."""
    exact = bound = 0
    for seed in range(200):
        system = _random_system(random.Random(seed), steep=True)
        scales = {v: _scale(groups) for v, groups in system.items()}
        try:
            solved = least_fixed_point(scales)
        except Unsolved:
            solved = None
        with bounded() as raised:
            try:
                found = least_fixed_point(scales)
            except Unsolved:
                assert solved is None
                continue
        if solved is not None:
            assert found == solved and raised == []
            exact += 1
            continue
        assert raised
        for ray in GRID:
            star = {v: found[v].at(ray) for v in system}
            assert all(value <= star[v] for v, value in _applied(system, ray, star).items())
            iterate = dict.fromkeys(system, Fraction(0))
            for _ in range(300):
                iterate = _applied(system, ray, iterate)
                assert all(iterate[v] <= star[v] for v in system)
        bound += 1
    assert exact and bound      # both outcomes occur
