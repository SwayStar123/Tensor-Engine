"""`fixpoint.least_fixed_point`: closed forms, refusals, and random monotone systems against a long exact Kleene
iteration (iterates stay below the least fixed point, converge to it, and it is an exact fixed point)."""
import random
from fractions import Fraction

import pytest

from tensor_engine import Mono
from tensor_engine.exponents import ONE, mono_max, mono_min
from tensor_engine.fixpoint import Diverges, Jumps, Unsolved, bounded, least_fixed_point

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
    ({"x": n(x=-1, width=1)}, "not monotone"),
    ({"x": n(width=-1)}, "negative on some ray: no floor at 0"),
    ({"x": x / 2 - n(width=1)}, "negative on some ray: no floor at 0"),
])
def test_systems_outside_the_class_are_refused_with_their_reason(system, why):
    """A negative variable power, and maps without their floor at 0 (n^-1 and x/2 - n: not self-maps of x >= 0, so no
    least fixed point there)."""
    with pytest.raises(Unsolved, match=why):
        least_fixed_point(system)


def test_a_capped_slope_one_piece_rises_to_its_cap():
    """max(0, min(x + w, 2w)) in exponents (w the width's): from 0 the slope-1 piece climbs to the cap 2w on every ray
    with w > 0, and at w = 0 both are 0. The threshold rule alone refused it."""
    system = {"x": mono_max([ONE, mono_min([x + n(width=1), n(width=2)])])}
    solved = least_fixed_point(system)
    assert solved == {"x": n(width=2)}
    _matches_kleene(system_spec(system), solved, 10)


@pytest.mark.parametrize("system", [
    {"x": mono_max([ONE, x + n(width=1)])},                         # x + w climbs without bound where w > 0
    {"x": mono_max([n(width=1), x * 2 - n(depth=1)])},              # 2x - L <= x needs x <= L, below the floor w
])
def test_a_variable_with_no_pre_fixed_point_on_a_cell_diverges(system):
    """Derived divergence: on the witness ray the exact Kleene iterates from 0 grow without bound."""
    with pytest.raises(Diverges) as found:
        least_fixed_point(system)
    assert _grows_unboundedly(system_spec(system), found.value.ray)


@pytest.mark.parametrize("slope", [10000, 10 ** 400], ids=["narrow", "past floats"])
def test_divergence_witness_is_inside_a_narrow_cell(slope):
    """max(1, x, min(x + p, x + q - slope p)) diverges only where q > slope p > 0: the witness ray lies there exactly
    (a rounded LP point would sit on the face p = 0, where x = 0 is fixed; past floats none rounds at all)."""
    system = {"x": mono_max([ONE, x, mono_min([x + n(p=1), x + n(q=1, p=-slope)])])}
    with pytest.raises(Diverges) as found:
        least_fixed_point(system)
    ray = found.value.ray
    assert ray["p"] > 0 and ray["q"] > slope * ray["p"]
    assert _grows_unboundedly(system_spec(system), ray)


def test_a_variable_diverging_with_its_parameter_at_zero_diverges_at_every_value():
    """x = max(1, x + n, y), y = max(1, x): x's equation, y a parameter, has no pre-fixed point where n > 1 even at
    y = 0, and the map rises with y: derived divergence; y's own jump-or-not is never reached."""
    with pytest.raises(Diverges, match=r"after substituting 0 for y") as found:
        least_fixed_point({"x": mono_max([ONE, x + n(width=1), y]), "y": mono_max([ONE, x])})
    assert _grows_unboundedly(system_spec({"x": mono_max([ONE, x + n(width=1), y]), "y": mono_max([ONE, x])}),
                              found.value.ray)


def test_a_jump_with_a_parameter_at_zero_derives_nothing():
    """x's equation jumps with y at 0, but y = max(n, L) > 0 lifts it: not a derived jump. x waits for y's elimination
    (Bekić's lemma holds in any order), so either order gives x = n^2."""
    w, depth, y = n(width=1), n(depth=1), n(y=1)
    sx = mono_max([ONE, mono_min([x + w - depth + y * 2, w * 2]), x + y - w - depth])
    sy = mono_max([w, depth])
    for system in ({"y": sy, "x": sx}, {"x": sx, "y": sy}):
        assert least_fixed_point(system) == {"y": sy, "x": n(width=2)}


@pytest.mark.parametrize("slope", [1, 10 ** 400], ids=["unit", "past floats"])
def test_a_slope_one_piece_whose_constant_changes_sign_under_a_cap_jumps(slope):
    """max(0, min(x + w - slope L, 2w)): the cap 2w where w > slope L, 0 where w <= slope L, so 2w at a ray with
    w > slope L and 0 on the face w = slope L, where 2w > 0: derived, not refused; each value is the exact Kleene limit
    on its witness ray (past floats too: the rays are exact)."""
    system = {"x": mono_max([ONE, mono_min([x + n(width=1) - n(depth=slope), n(width=2)])])}
    with pytest.raises(Jumps) as found:
        least_fixed_point(system)
    (inside, face), (high, low) = found.value.rays, found.value.values
    assert (high, low) == (n(width=2), ONE) and face["width"] == slope * face["depth"] and \
        inside["width"] > slope * inside["depth"]
    for ray, value in ((inside, high), (face, low)):
        assert sum(ray.values()) == 1 and all(rate >= 0 for rate in ray.values())
        iterate = {"x": Fraction(0)}
        for _ in range(100):
            iterate = _applied(system_spec(system), ray, iterate)
        assert iterate["x"] == value.at(ray)
    assert high.at(face) != low.at(face)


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


def _grows_unboundedly(system, ray) -> bool:
    """Whether the exact Kleene iterates from 0 on ``ray`` gain at least as much over steps 1000-2000 as over 500-1000
    (and something): no fixed point or geometric approach to one does after its transient."""
    iterate, seen = dict.fromkeys(system, Fraction(0)), {}
    for step in range(1, 2001):
        iterate = _applied(system, ray, iterate)
        seen[step] = max(iterate.values())
    return seen[2000] - seen[1000] >= seen[1000] - seen[500] > 0


def system_spec(system):
    """``system`` (variable -> scale over axes and variables) in `_random_system`'s spec form."""
    names = set(system)
    return {v: [[({a: p for a, p in m.powers if a not in names}, {a: p for a, p in m.powers if a in names})
                 for m in g] for g in (scale.groups if hasattr(scale, "groups") else ((scale,),))]
            for v, scale in system.items()}


def _applied(system, ray, values):
    """The system's map at ``values`` on ``ray`` (an axis it omits at 0), evaluated exactly from its spec."""
    return {v: max(min(sum(p * ray.get(a, 0) for a, p in axes.items()) + sum(p * values[w] for w, p in slopes.items())
                       for axes, slopes in g) for g in groups) for v, groups in system.items()}


def _matches_kleene(system, solved, steps: int, rays=RAYS) -> None:
    """On each ray: the solution is an exact fixed point and bounds the exact Kleene iterates from 0, which reach
    within 2^-40 of it."""
    for ray in rays:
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


FACES = [{"width": Fraction(1), "depth": Fraction(1)}, {"width": Fraction(2), "depth": Fraction(1)},
         {"width": Fraction(1), "depth": Fraction(2)}, {"width": Fraction(3), "depth": Fraction(1)}]


def test_random_steep_systems_are_solved_or_derived_divergent_or_jumping():
    """Slope-1 and expansive pieces too: each system with one variable is solved (the Kleene limit on rays along each
    axis and between them), or derived to diverge (Kleene grows without bound on its witness ray) or to jump (each value
    the Kleene limit on its witness ray, the two different on the face); several variables can be refused where a
    parameter's cell decides nothing. Each outcome occurs."""
    outcomes = set()
    for seed in range(200):
        system = _random_system(random.Random(seed), steep=True)
        scales = {v: _scale(groups) for v, groups in system.items()}
        try:
            found = least_fixed_point(scales)
        except Unsolved:
            assert len(system) > 1
            outcomes.add("unsolved")
            continue
        except Diverges as error:
            assert _grows_unboundedly(system, error.ray)
            outcomes.add("diverges")
            continue
        except Jumps as error:
            if len(system) == 1:
                (v,) = system
                for ray, value in zip(error.rays, error.values):
                    iterate = {v: Fraction(0)}
                    for _ in range(300):
                        iterate = _applied(system, ray, iterate)
                    assert 0 <= value.at(ray) - iterate[v] < Fraction(1, 2 ** 40)
                assert error.values[0].at(error.rays[1]) != error.values[1].at(error.rays[1])
            outcomes.add("jumps")
            continue
        _matches_kleene(system, found, 300, RAYS + FACES)
        outcomes.add("solved")
    assert {"solved", "diverges", "jumps"} <= outcomes


def test_a_jumping_least_fixed_point_is_bounded_by_its_threshold_inside_bounded():
    """x = max(0, min(x + w - d, w)) in exponents (w, d the width's and the depth's): the least fixed point is w where
    w > d and 0 where w <= d, a jump no envelope is. Derived a jump; inside `bounded`, the threshold w: exact on the
    width ray, a pre-fixed point above 0 on the depth-heavy ray (w + w - d <= w there), and the group reported."""
    system = {"x": mono_max([ONE, mono_min([x + n(width=1, depth=-1), n(width=1)])])}
    with pytest.raises(Jumps):
        least_fixed_point(system)
    with bounded() as raised:
        assert least_fixed_point(system) == {"x": n(width=1)}
    assert raised == ["x: its group min(L^-1 n x, n) holds a slope-1 piece of undecided sign; read at its threshold n"]


def test_a_divergence_after_a_bounded_wait_is_unsolved():
    """x = min(x + y, w), y = x + y: (0, 0) is the least fixed point on every ray. Both equations wait; inside
    `bounded` x is read at its threshold w, after which y = y + w diverges: the bound's divergence, refused, not
    derived."""
    w = n(w=1)
    system = {"x": mono_max([ONE, mono_min([x + y, w])]), "y": mono_max([ONE, x + y])}
    with pytest.raises(Unsolved, match="with y as parameters"):
        least_fixed_point(system)
    with bounded():
        with pytest.raises(Unsolved, match=r"bounded substitution \(the last: x: .*threshold w\)"):
            least_fixed_point(system)
        with pytest.raises(Diverges):
            least_fixed_point({"y": mono_max([ONE, y + w])})

    spec = system_spec(system)
    zero = dict.fromkeys(system, Fraction(0))
    for rate in (Fraction(0), Fraction(1), Fraction(2)):
        assert _applied(spec, {"w": rate}, zero) == zero


def test_a_jump_after_a_bounded_wait_is_read_at_a_pre_fixed_point():
    """x = min(x + y, w), y = min(y + x - L, 2w): x is read at its threshold w, then y's equation jumps and is read at
    its threshold too; the back-substituted values are a pre-fixed point of the original system on every ray."""
    w, d = n(w=1), n(depth=1)
    system = {"x": mono_max([ONE, mono_min([x + y, w])]),
              "y": mono_max([ONE, mono_min([y + x - d, w * 2])])}
    with bounded() as raised:
        found = least_fixed_point(system)
    assert len(raised) == 2
    spec = system_spec(system)
    for ray in ({"w": Fraction(1)}, {"depth": Fraction(1)}, {"w": Fraction(1), "depth": Fraction(1)},
                {"w": Fraction(2), "depth": Fraction(1)}):
        at = {v: found[v].at(ray) for v in system}
        assert all(_applied(spec, ray, at)[v] <= at[v] for v in system)


def test_bounded_solves_are_pre_fixed_points_above_the_kleene_limit_and_exact_where_decided():
    """The steep random systems: inside `bounded` a system the exact rules solve gets the same solution and reports
    nothing; one they do not gets, where a threshold exists, a pre-fixed point (its map at the solution is at most the
    solution on every ray) above the Kleene iterates, or is not solved either."""
    exact = bound = 0
    for seed in range(200):
        system = _random_system(random.Random(seed), steep=True)
        scales = {v: _scale(groups) for v, groups in system.items()}
        try:
            solved = least_fixed_point(scales)
        except (Unsolved, Diverges, Jumps):
            solved = None
        with bounded() as raised:
            try:
                found = least_fixed_point(scales)
            except (Unsolved, Diverges, Jumps):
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


def test_divergence_witness_is_a_cycle_of_the_input_system_or_the_failed_scalar_solve():
    from tensor_engine.fixpoint import NoCandidate, PositiveCycle
    a, b, step = n(a=1), n(b=1), n(width=1)
    for system, cycle in [
        ({"unrelated": ONE, "a": b, "b": a + step}, {("a", "b", 1), ("b", "a", 0)}),
        ({"unrelated": ONE, "a": ONE, "b": b + step}, {("b", "b", 1)}),
        ({"a": a + step, "b": b + step * 2}, {("a", "a", 1)}),
    ]:
        with pytest.raises(Diverges) as result:
            least_fixed_point(system)
        witness = result.value.witness
        assert isinstance(witness, PositiveCycle) and set(witness.edges) == cycle
        assert all(t == u for (_, t, _), (u, _, _) in zip(witness.edges, witness.edges[1:] + witness.edges[:1]))
    affine = {"a": (a + b) / 2 + step, "b": (a + b) / 2 + step}
    with pytest.raises(Diverges) as result:
        least_fixed_point(affine)
    witness = result.value.witness
    assert isinstance(witness, NoCandidate)
    assert dict(witness.system) == affine and witness.scalar == b + step * 2
