"""`solve._sweep_changes`: the streams settle at their least fixed point, the sweeps' or, where they only approach it
(a route's flip term reads half its step's exponent), `fixpoint`'s exact solution. Where that is refused too, the
evaluation is unsettled and its coefficients are refused."""
import contextlib
import random
import re
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import (ADAM, SGD, Assumptions, Graph, Mono, Propagation, derive_for, exponents, fixpoint, primitives,
                           solve)
from tensor_engine.assumptions import Checked, Verdict
from tensor_engine.errors import DerivationError, ScaleTooComplex
from tensor_engine.exponents import NotUniform, mono_max, mono_min, swept
from tensor_engine.model_zoo import models as M
from tensor_engine import onset
from tensor_engine.onset import REFUSED_RECURRENCE
from tensor_engine.model_zoo.models import slow_stream
from tensor_engine.parameterization import parameterize
from tensor_engine.rules import ParamScales
from tests.sweep_context import SweepContext, count_every_sweep

n = Mono.of


def routed_stream(rng: random.Random | None = None) -> tuple[Graph, dict]:
    """A stream whose block routes over experts with scores read off the stream: the route's flip term reads half the
    stream's change, so each sweep halves the distance to the fixed point (at these scales, which a derivation of the
    graph evaluates on its way). ``rng``: random route and step exponents instead."""
    def pick(*options) -> Fraction:
        return Fraction(rng.choice(options) if rng else options[0], 4)
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    members = g.dim("members", base_size=1, experts=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=n(depth=1))
    x = g.norm(h, "ln", gain=False)
    routed = g.route(g.linear(x, members, "W_scores"), g.linear(x, (members, d), "W_values"), members,
                     n(experts=pick(2, 1, 3)), "routed", top_base_size=1)
    g.loss(g.linear(g.residual(h, routed, "res"), vocab, "head"))
    step = n(depth=-1, experts=pick(-1, 0, -2))
    return g, {"embed": ParamScales(n(), step + n(width=pick(-2, -3, -4)), n()),
               "W_scores": ParamScales(n(width=-1), step + n(width=pick(-6, -7, -8)), n(width=-1)),
               "W_values": ParamScales(n(width=-1), step + n(width=pick(-8, -9, -10)), n(width="-3/2")),
               "head": ParamScales(n(width=-1), None, n(width=-1))}


def _spy_solver(monkeypatch) -> list:
    """Records each `solve._least_fixed_point` call that returned with every channel of the state solved."""
    solves = []
    exact = solve._least_fixed_point

    def spied(sweep, streams, solved):
        found = exact(sweep, streams, solved)
        if solved == {p for p, v in solve._leaves(streams).items() if v is not None}:
            solves.append(found)
        return found
    monkeypatch.setattr(solve, "_least_fixed_point", spied)
    return solves


def _kleene(g, scales, assumptions, factors, sweeps: int) -> dict:
    """The streams after ``sweeps`` plain sweeps (`solve._pass`) from no change, at exact copies."""
    weak = solve.unattained_gradients(g, assumptions, {name for name, p in g.params.items() if p.zero_init})
    streams = {}
    for _ in range(sweeps):
        streams = solve._pass(g, scales, assumptions, factors, None, {}, None, None, streams, weak)[3]
    return streams


def _settles_at_the_kleene_limit(g, scales, monkeypatch) -> bool:
    """Its derivation settles, and its streams bound the plain sweeps' iterates (60 sweeps) from above, within 2^-40 on
    rays along each axis and a mixed one. Whether the solver returned with every channel solved (a refusal is not a
    solve)."""
    assumptions = solve.resolve_assumptions(g, Assumptions(propagation=Propagation(), grown_starts=()))
    solves = _spy_solver(monkeypatch)
    d = solve.evaluate_resolved(g, scales, assumptions, {"res": n(depth=-1)})
    assert d.settled and not d.unsettled
    kleene = _kleene(g, scales, assumptions, {"res": n(depth=-1)}, 60)
    rays = [{"width": Fraction(1)}, {"depth": Fraction(1)}, {"experts": Fraction(1)},
            {"width": Fraction(1), "depth": Fraction(2), "experts": Fraction(3)}]
    for stream, by_channel in d.streams.items():
        for channel, solved in by_channel.items():
            iterate = kleene[stream][channel]
            assert iterate.le(solved)
            assert all(solved.at(ray) - iterate.at(ray) < Fraction(1, 2 ** 40) for ray in rays)
    return bool(solves)


def test_a_route_flip_stream_settles_at_its_least_fixed_point(monkeypatch):
    """The flip term's geometric approach is solved exactly, at the plain sweeps' limit."""
    assert _settles_at_the_kleene_limit(*routed_stream(), monkeypatch)


@pytest.mark.parametrize("seed", range(8))
def test_random_routed_streams_settle_at_the_kleene_limit(seed, monkeypatch):
    """Random route and step exponents: solved exactly, at the plain sweeps' limit."""
    assert _settles_at_the_kleene_limit(*routed_stream(random.Random(seed)), monkeypatch)


def test_a_free_pass_outgrowing_the_size_bound_is_solved_exactly(monkeypatch):
    """Under a 12-monomial bound the route-flip stream's states fit (11) and its solver's free pass (16) outgrows it,
    which a `free` block's scales, and the map's own (formed uncapped), are not held to: solved exactly at the plain
    sweeps' limit, not left approaching."""
    sizes = {True: 0, False: 0}
    normal = exponents.normal

    def spied(groups):
        out = normal(groups)
        free = bool(exponents.freed()) or exponents._UNCAPPED.get()
        sizes[free] = max(sizes[free], sum(map(len, exponents._groups(out))))
        return out
    monkeypatch.setattr(exponents, "normal", spied)
    monkeypatch.setattr(exponents, "MAX_MONOMIALS", 12)
    assert _settles_at_the_kleene_limit(*routed_stream(), monkeypatch)
    assert sizes[False] <= 12 < sizes[True]


def _five_pieces(x):
    """max(4 + x/8, 18/5 + x/4, 13/5 + x/2, 1 + 7x/8) in width exponents: the sweeps approach its fixed point 8 by
    7/8 a sweep; above their fourth iterate two pieces lead (the last and the kept x)."""
    x = n() if x is None else x
    return mono_max([n(width=4) + x / 8, n(width="18/5") + x / 4, n(width="13/5") + x / 2, n(width=1) + x * Fraction(7, 8)])


def test_the_map_read_off_a_free_pass_is_held_to_no_cap(monkeypatch):
    """Under a 1-monomial cap `_five_pieces`' states fit (one axis: monomials) and the map read off the free pass has
    two pieces: master formed it under the cap and refused ("a reduced scale of 2 monomials (more than 1)"); it is
    formed as the pass's scales are, and solved at 8, which the plain sweeps only approach."""
    iterate = n()
    for _ in range(200):
        iterate = mono_max([iterate, _five_pieces(iterate)])
    assert iterate.strictly_below(n(width=8)) and Fraction(8) - iterate.get("width") < Fraction(1, 2 ** 30)
    monkeypatch.setattr(exponents, "MAX_MONOMIALS", 1)
    assert _swept(_five_pieces, monkeypatch) == (True, n(width=8))


Y_PIECES = [(1, "1/8"), ("1/2", "1/4"), (-1, "3/8"), ("-7/2", "1/2"), (-7, "5/8"), ("-23/2", "3/4")]


def _many_pieces(x, y):
    """x' = max(x, 1 + x/2, c + b y over `Y_PIECES`), y' = max(y, 1/2 + y/2) in width exponents: y approaches 1 and x
    approaches 2 by halves; the six pieces in y each lead somewhere above y = 1 (they cross at 4, 12, 20, 28, 36)."""
    return (mono_max([x, n(width=1) + x / 2, *(n(width=c) + y * Fraction(b) for c, b in Y_PIECES)]),
            mono_max([y, n(width="1/2") + y / 2]))


def test_a_map_of_more_pieces_than_the_deleted_free_pass_budget_is_solved_exactly(monkeypatch):
    """Under a 1-monomial cap `_many_pieces`' states fit (one axis: monomials) and its free pass forms a scale of more
    than 4 monomials, the budget a `free` block had on master (four times the cap; master refused: "a reduced scale
    of 7 monomials (more than 4)"): solved at (2, 1), which the plain sweeps only approach. A seam: no real graph
    past the old budget is known (DeepSeek-V4's free passes hold at most 22 monomials under the cap of 32)."""
    state = (n(), n())
    for _ in range(200):
        state = _many_pieces(*state)
    assert all(v.strictly_below(limit) for v, limit in zip(state, (n(width=2), n(width=1))))
    largest = [0]
    normal = exponents.normal

    def spied(groups):
        out = normal(groups)
        if exponents.freed():
            largest[0] = max(largest[0], sum(map(len, exponents._groups(out))))
        return out
    monkeypatch.setattr(exponents, "normal", spied)
    monkeypatch.setattr(exponents, "MAX_MONOMIALS", 1)
    ctx, solved = _swept_channels(_many_pieces, monkeypatch)
    assert ctx.settled and solved == {"x": n(width=2), "y": n(width=1)}
    assert largest[0] > 4 * exponents.MAX_MONOMIALS


CAPPED = "a reduced scale of 4 monomials (more than 3)"


def capped_stream(monkeypatch):
    """Evaluates the route-flip stream under a 3-monomial cap (restored on return): its sweeps and the exact solve
    outgrow it, so this raises `ScaleTooComplex` (`CAPPED`)."""
    g, scales = routed_stream()
    assumptions = solve.resolve_assumptions(g, Assumptions(propagation=Propagation(), grown_starts=()))
    with monkeypatch.context() as m:
        m.setattr(exponents, "MAX_MONOMIALS", 3)
        solve.evaluate_resolved(g, scales, assumptions, {"res": n(depth=-1)}, unsettled=True)


def test_a_stream_outgrowing_the_scale_cap_unsolved_is_too_complex_not_unsettled(monkeypatch):
    """Under a 3-monomial cap the route-flip stream's sweeps outgrow it at their fourth piece and the solver's swept
    pass does too: the cap is the engine's limit, refused as such (`ScaleTooComplex`), not recorded as a stream that
    does not settle (which `provenance.derive_propagation` would read per axis)."""
    with pytest.raises(ScaleTooComplex, match=re.escape(CAPPED)):
        capped_stream(monkeypatch)


def _capped_inside(monkeypatch, caller, refused):
    """Every `solve.evaluate_resolved` call made inside `solve.<caller>` with assumptions ``refused`` accepts outgrows
    the scale cap (`capped_stream`'s refusal)."""
    with pytest.raises(ScaleTooComplex) as cap:
        capped_stream(monkeypatch)
    real, inside = solve.evaluate_resolved, []
    outer = getattr(solve, caller)

    def evaluate(graph, scales, assumptions, factors, unsettled=False):
        if inside and refused(assumptions):
            raise cap.value
        return real(graph, scales, assumptions, factors, unsettled)

    def wrapped(*args, **kwargs):
        inside.append(caller)
        try:
            return outer(*args, **kwargs)
        finally:
            inside.pop()
    monkeypatch.setattr(solve, "evaluate_resolved", evaluate)
    monkeypatch.setattr(solve, caller, wrapped)


def test_a_peak_recurrence_outgrowing_the_scale_cap_leaves_the_derivation_unsettled(monkeypatch):
    """SGD's steps are sized by the run's peak, read off onset's recurrence (`onset.peak_gradients`): where its states
    outgrow the scale cap no lr is derived, so the derivation is unsettled with the refusal as the reason and no rule is
    rendered; the attainment it rests on is stated refused (`REFUSED_RECURRENCE`)."""
    with pytest.raises(ScaleTooComplex) as cap:
        capped_stream(monkeypatch)

    def capped(*args, **kwargs):
        raise cap.value
    monkeypatch.setattr(onset, "state", capped)
    d = derive_for(M.mlp(2), SGD)
    why = f"the onset recurrence the steps are sized by was refused: {CAPPED}"
    assert d.unsettled == (why,) and why in d.issues
    assert all(REFUSED_RECURRENCE.refused_by(cap.value) in d.param_stated[name] for name in d.stepped)
    with pytest.raises(DerivationError, match="did not settle"):
        parameterize(d, SGD)


def test_a_copy_sum_read_alone_outgrowing_the_scale_cap_states_its_reading_for_every_parameter(monkeypatch):
    """The coherent reading of the copy sum is stated for each parameter whose gradient changes when the sum alone is
    read as independent; where that evaluation outgrows the scale cap, for every parameter (as where it does not
    settle), the cap's message an issue (an engine limit, not a completed comparison), the statement kept once."""
    _capped_inside(monkeypatch, "_copy_param_stated", lambda a: True)
    d = derive_for(M.copy_sum(), ADAM)
    site = solve._copy_stated("v_rep")
    assert d.params and all(site in d.param_stated.get(name, ()) for name in d.params)
    assert [s for s in d.stated if s.name == site.name] == [site]
    assert [i for i in d.issues if i.startswith(site.name)] == [
        f"{site.name}: the reading without it was refused ({CAPPED}): stated for every trained parameter"]


def test_an_unsettled_derivation_s_coefficients_are_refused():
    """slow_stream's fixed point jumps across the cone (derived): the evaluation is unsettled and parameterize renders
    no rule from it."""
    g, scales = slow_stream(-5)
    d = solve.evaluate(g, scales, unsettled=True)
    assert not d.settled
    assert d.unsettled[0].startswith("residual stream changes jump (derived): ")
    with pytest.raises(DerivationError, match="coefficients not derived: the derivation's fixed points did not settle "
                                         r"\(residual stream changes jump \(derived\)"):
        parameterize(d, ADAM)


def test_the_refusal_carries_every_unsettled_reason():
    """parameterize names `Derivation.unsettled` as recorded, a reason without "settle" in its text too (an injected
    proved-divergence text: the refusal once filtered the issues for "settle")."""
    g, scales = slow_stream(-5)
    d = solve.evaluate(g, scales, unsettled=True)
    why = "residual stream changes diverge: from sweep 2 on, each sweep multiplies stream prop by n"
    with pytest.raises(DerivationError, match=re.escape(f"did not settle ({'; '.join(d.unsettled + (why,))})")):
        parameterize(replace(d, unsettled=d.unsettled + (why,)), ADAM)


def test_a_prediction_off_an_unsettled_evaluation_is_refused():
    """`evaluate` refuses slow_stream's unsettled evaluation unless asked for the diagnostic, and a reader taking
    predictions off one (`tests.slope_null.predicted`) is refused too, not handed the last iterate's exponents."""
    from tests import slope_null
    g, scales = slow_stream(-5)
    with pytest.raises(solve.Unsettled, match=r"residual stream changes jump \(derived\)"):
        solve.evaluate(g, scales)
    d = solve.evaluate(g, scales, unsettled=True)
    assert not d.settled
    with pytest.raises(solve.Unsettled):
        slope_null.predicted(d, {})


def _swept(writes, monkeypatch) -> tuple[bool, Mono]:
    """`solve._sweep_changes` on one stream swept x -> max(x, writes(x)) from no change: (settled, its value)."""
    def sweep(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, weak, checking, held):
        x = streams.get("s", {}).get("prop")
        new = mono_max([v for v in (x, writes(x)) if v is not None])
        # a test seam: stands in for the engine's propagation, whose free-axis pass attests its map (`solve._pass`)
        return SweepContext(issues=[], certified_map=True), None, None, {"s": {"prop": new}}

    monkeypatch.setattr(solve, "_pass", sweep)
    ctx, _, _, streams = solve._sweep_changes(Graph(), {}, Assumptions(), {}, None, {})
    return ctx.settled, streams["s"]["prop"]


def _refused(*args):
    raise fixpoint.Unsolved("off")


def _creeping(x):
    """min(1 + 99/100 x, max(50, 2x - 100)) in width exponents: the slope piece's fixed point is 100, but the hidden
    slope-2 piece meets it there and 50 is a fixed point below: the least one, 69 sweeps up."""
    x = n() if x is None else x
    return (n(width=1) + x * Fraction(99, 100)).min(mono_max([n(width=50), x * 2 - n(width=100)]))


def test_sweeps_settle_at_the_least_fixed_point_and_the_solver_takes_a_geometric_approach(monkeypatch):
    """Writes min(1 + x/2, max(31/16, 2x - 2)): iterates 1, 3/2, 7/4, 15/8 reach the least fixed point 31/16, not 2, the
    fixed point of 1 + x/2 that uncapped sweeps only approach: solved exactly there, settled."""
    def writes(capped):
        def step(x):
            x = n() if x is None else x
            out = n(width=1) + x / 2
            return out.min(mono_max([n(width="31/16"), x * 2 - n(width=2)])) if capped else out
        return step

    assert _swept(writes(True), monkeypatch) == (True, n(width="31/16"))
    assert _swept(writes(False), monkeypatch) == (True, n(width=2))


def test_the_solver_finds_the_least_fixed_point_the_sweeps_reach_only_after_69(monkeypatch):
    """`_creeping`'s least fixed point 50 is 69 sweeps up: the exact solver gives 50, not the slope piece's 100;
    refused, the run is unsettled with the refusal as its reason and its last iterate below 50, not swept on."""
    assert _swept(_creeping, monkeypatch) == (True, n(width=50))
    monkeypatch.setattr(solve, "_least_fixed_point", _refused)
    settled, last = _swept(_creeping, monkeypatch)
    assert not settled and last.le(n(width=50)) and last != n(width=50)


def test_moves_halving_into_a_capping_piece_are_solved_at_its_fixed_point(monkeypatch):
    """x' = min(1 + x/2, 127/64): each move is half the last until the cap piece binds at 127/64 on the eighth sweep;
    the solver gives it after the fifth (the first sweep reaches the channel: not counted). Refused, no sweep count
    reaches it: unsettled, with the refusal named."""
    cap = n(width=Fraction(127, 64))
    halving = lambda x: (n(width=1) + (n() if x is None else x) / 2).min(cap)      # noqa: E731
    assert _swept(halving, monkeypatch) == (True, cap)
    monkeypatch.setattr(solve, "_least_fixed_point", _refused)
    assert _swept(halving, monkeypatch) == (False, n(width=Fraction(31, 16)))


def test_an_unsettled_derivation_samples_no_coupled_rule_and_says_so(monkeypatch):
    """A refused stream solve leaves the per-axis product unchecked and samples no coupled rule."""
    from tensor_engine.model_zoo.models import deep_transformer
    settled = derive_for(deep_transformer(), ADAM)
    assert settled.settled and settled.held_inits
    monkeypatch.setattr(solve, "SOLVE_AFTER", 1)
    monkeypatch.setattr(solve._Sweeps, "count", count_every_sweep)
    monkeypatch.setattr(solve, "_least_fixed_point", _refused)
    d = derive_for(deep_transformer(), ADAM)
    assert d.unsettled and not d.coupled and not d.held_inits
    assert d.joint_optimality_unchecked == [
        Verdict(Checked.KEPT, None, "every coupled rule: not sampled, the derivation did not settle")]


def _swept_channels(writes, monkeypatch, ceiling: dict | None = None) -> tuple[SweepContext, dict]:
    """`solve._sweep_changes` on one stream "s" with channels x, y (Mono() while absent), each sweep mapping
    (x, y) to ``writes(x, y)``, given ``ceiling`` (channels): (its context, the stream's channels)."""
    def sweep(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, weak, checking, held):
        old = streams.get("s", {})
        x, y = writes(old.get("x", Mono()), old.get("y", Mono()))
        # a test seam: stands in for the engine's propagation, whose free-axis pass attests its map (`solve._pass`)
        return SweepContext(issues=[], certified_map=True), None, None, {"s": {"x": x, "y": y}}

    monkeypatch.setattr(solve, "_pass", sweep)
    ctx, _, _, streams = solve._sweep_changes(Graph(), {}, Assumptions(), {}, None, {},
                                              ceiling=None if ceiling is None else {"s": ceiling})
    return ctx, streams["s"]


def _non_monotone_held(x, y):
    """x' = max(x, 1 + x/2, 40y - 77/2), y' = max(1, min(x - 23/25, 74/25 - x)): y bumps to 407/400 as x passes 2 and
    feeds back through x; the Kleene iterates (x: 1, 3/2, 7/4, 15/8, 31/16, 63/32, 11/5; y: 1, ..., 407/400, 1) end at
    x = 11/5, y = 1. (x, y) = (2, 1) is a fixed point too (y' = 24/25 floors at 1, 40 - 77/2 = 3/2 < 2), but not the
    least one above the iterates, which a solver trusting y's monotonicity returned."""
    return (mono_max([x, n(width=1) + x / 2, y * 40 - n(width="77/2")]),
            mono_max([n(width=1), (x - n(width="23/25")).min(n(width="74/25") - x)]))


def test_a_non_monotone_held_channel_does_not_move_the_least_fixed_point_to_a_lower_one(monkeypatch):
    """The held channel y is not monotone in x: the solver is tried and refuses (y's map, solved too, decreases in x),
    so the run is unsettled with that reason at its fifth iterate, never settled at x = 2 (no sweep goes on to the
    Kleene limit 11/5: the refusal is the result)."""
    solves = _spy_solver(monkeypatch)
    tried = []
    spied = solve._least_fixed_point
    monkeypatch.setattr(solve, "_least_fixed_point", lambda *args: tried.append(args[2]) or spied(*args))
    ctx, state = _swept_channels(_non_monotone_held, monkeypatch)
    assert not ctx.settled and tried and not solves
    assert ctx.unsettled[0].startswith("residual stream changes are refused: no exact least fixed point: s[s y]'s map "
                                       "is not monotone: its piece s[s x]^-1 n^(9/400) decreases in a variable")
    assert state == {"x": n(width="31/16"), "y": n(width=1)}


def _falling(x, y, keep_x: bool):
    """x' = max([x,] 1 + x/2, 40y - 42), y' = max(1, min(x - 3/4, 3 - x)[, x - 15/8]): y rises to 9/8 at x = 31/16
    and falls back, so the iterate (31/16, 9/8) is not below its sweep. Without x kept, (3, 9/8) is a fixed point the
    solver took for the limit; with it, the solver's (3, 9/8) is no fixed point (the check sweep raised)."""
    bump = (x - n(width="3/4")).min(n(width=3) - x)
    return (mono_max(([x] if keep_x else []) + [n(width=1) + x / 2, y * 40 - n(width=42)]),
            mono_max([n(width=1), bump] + ([] if keep_x else [x - n(width="15/8")])))


def test_an_iterate_above_its_sweep_is_refused_not_solved(monkeypatch):
    """Non-inflationary writes, with x kept or not: y falls along the iterates, so the solver refuses the falling
    iterate (no least fixed point above it in its class) at the fifth iterate (31/16, 9/8); neither run reads (3, 9/8)
    off it, nor sweeps on (with x kept the sweeps would settle at (3, 1): the refusal is the result)."""
    for keep_x in (True, False):
        ctx, state = _swept_channels(lambda x, y: _falling(x, y, keep_x), monkeypatch)
        assert not ctx.settled and ctx.unsettled[0].startswith(
            "residual stream changes are refused: no exact least fixed point: the iterate is not below its sweep")
        assert state == {"x": n(width="31/16"), "y": n(width="9/8")}


def test_a_held_channel_that_moves_later_is_solved_with_the_others(monkeypatch):
    """x' = max(x, 1 + x/2), y' = max(y, 1, x - 4/5): y moves again after x's approach (x < 2 until the limit), so the
    exact solver runs on every channel and returns the Kleene limit x = 2, y = 6/5."""
    def writes(x, y):
        return mono_max([x, n(width=1) + x / 2]), mono_max([y, n(width=1), x - n(width="4/5")])

    solves = _spy_solver(monkeypatch)
    ctx, state = _swept_channels(writes, monkeypatch)
    assert ctx.settled
    assert state == {"x": n(width=2), "y": n(width="6/5")}
    assert solves == [{"s": state}]


def _undecided(x, y):
    """x' = max(x, 1 + x/2), y' = max(y, min(y + 1, x + depth 1)): y's slope-1 piece climbs to its cap where width > 0
    and stands still on the face width = 0, so its least fixed point jumps there (derived)."""
    return (mono_max([x, n(width=1) + x / 2]),
            mono_max([y, (y + n(width=1)).min(x + n(depth=1))]))


def test_the_solver_s_refusal_refuses_a_nested_proof_and_only_marks_a_plain_run_unsettled(monkeypatch):
    """Inside `swept` anything but a solution raises `NotUniform` (a slice could solve); outside any proof the run is
    unsettled with the derived jump as its reason."""
    with swept([":t"]), pytest.raises(NotUniform, match="refused inside a swept step"):
        _swept_channels(_undecided, monkeypatch)
    ctx, _ = _swept_channels(_undecided, monkeypatch)
    assert not ctx.settled
    assert ctx.unsettled[0].startswith("residual stream changes jump (derived): ")


def test_inside_bounded_an_undecided_channel_is_read_at_its_threshold(monkeypatch):
    """`_undecided` inside `fixpoint.bounded`: y's group min(y + 1, x + depth 1) is read at its threshold x + depth,
    a pre-fixed point, with x at its exact limit 2; the bound is recorded."""
    with fixpoint.bounded() as raised:
        ctx, state = _swept_channels(_undecided, monkeypatch)
    assert ctx.settled and state == {"x": n(width=2), "y": n(width=2, depth=1)}
    assert len(raised) == 1 and "read at its threshold" in raised[0]


def _halving(x, y):
    """x' = max(x, 1 + x/2), y' = 1: x approaches 2 and never reaches it in the sweeps' cap."""
    return mono_max([x, n(width=1) + x / 2]), n()


def _solve_refused(monkeypatch):
    """`solve._least_fixed_point` refuses every solve; its map check below a ceiling runs."""
    real = solve._least_fixed_point
    monkeypatch.setattr(solve, "_least_fixed_point", lambda sweep, streams, solved, ceiling=None: (
        _refused() if ceiling is None else real(sweep, streams, solved, ceiling)))


@pytest.mark.parametrize("ceiling, bounded, settled", [({"x": n(width=3), "y": n()}, True, True),
                                                       ({"x": n(width=3), "y": n()}, False, False),
                                                       ({"x": n(width="3/2"), "y": n()}, True, False)],
                         ids=["a pre-fixed ceiling", "outside bounded", "a ceiling below the iterates"])
def test_a_refused_solve_reads_the_streams_at_a_pre_fixed_ceiling_inside_bounded_only(ceiling, bounded, settled,
                                                                                       monkeypatch):
    """The solver refused, `_halving` does not settle within the cap. Inside `fixpoint.bounded` the sweep at a ceiling
    above the last iterate whose sweep stays below it (x: 3 -> 3), the map checked monotone, is returned, an upper bound
    recorded; outside it, or at a ceiling the iterates passed (3/2), the run is unsettled."""
    _solve_refused(monkeypatch)
    with fixpoint.bounded() if bounded else contextlib.nullcontext([]) as raised:
        ctx, state = _swept_channels(_halving, monkeypatch, ceiling)
    assert ctx.settled == settled
    assert (state == ceiling and len(raised) == 1 and "read at the pre-fixed point" in raised[0]) == settled


@pytest.mark.parametrize("dip, settled", [(5, True), ("7/2", False)], ids=["past the ceiling", "below the ceiling"])
def test_a_ceiling_is_read_where_the_sweep_falls_only_past_it(monkeypatch, dip, settled):
    """x -> max(x, w sqrt(x)) (limit w^2) with y -> min(w, max(w^dip / x, 1)), the solver refused, inside
    `fixpoint.bounded` with the ceiling (w^3, w): y's sweep falls below its iterate w where x passes w^(dip - 1). Past
    the ceiling the sweeps never get there: read at the ceiling, a bound recorded. Below it: unsettled."""
    def writes(x, y):
        return mono_max([x, n(width=1) + x / 2]), mono_min([n(width=1), mono_max([n(width=dip) - x, n()])])
    _solve_refused(monkeypatch)
    with fixpoint.bounded() as raised:
        ctx, state = _swept_channels(writes, monkeypatch, {"x": n(width=3), "y": n(width=1)})
    assert ctx.settled == settled and (len(raised) == 1) == settled
    assert not settled or state == {"x": n(width=3), "y": n(width=1)}


def _bumped(x, y, z):
    """x' = max(x, 1 + x/2, 100y - 99, min(x/2 + 5/2, 10z)), y' = max(1, min(x - 17/20, 59/20 - x)),
    z' = max(z, 100y - 100): y bumps above 1 as x passes 1.85, which lifts z and then x past 4, though at x = 3,
    y = 1, z = 0 the sweep returns at most the state (3 -> 3): not monotone in x."""
    bump = mono_min([x - n(width="17/20"), n(width="59/20") - x])
    return (mono_max([x, n(width=1) + x / 2, y * 100 - n(width=99), mono_min([x / 2 + n(width="5/2"), z * 10])]),
            mono_max([n(width=1), bump]), mono_max([z, y * 100 - n(width=100)]))


def test_a_ceiling_is_not_read_on_a_sweep_that_is_not_monotone(monkeypatch):
    """`_bumped` with the solver refused, inside `fixpoint.bounded`: the ceiling x = 3 is a pre-fixed point of the sweep
    but the iterates pass it (x > 4 after 60): it is not read, the run is unsettled, nothing recorded."""
    def sweep(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, weak, checking, held):
        old = streams.get("s", {})
        x, y, z = _bumped(old.get("x", Mono()), old.get("y", Mono()), old.get("z", Mono()))
        return SweepContext(issues=[], certified_map=True), None, None, {"s": {"x": x, "y": y, "z": z}}

    state = (Mono(), Mono(), Mono())
    for _ in range(60):
        state = _bumped(*state)
    assert state[0].get("width") > 4
    monkeypatch.setattr(solve, "_pass", sweep)
    _solve_refused(monkeypatch)
    with fixpoint.bounded() as raised:
        ctx, *_ = solve._sweep_changes(Graph(), {}, Assumptions(), {}, None, {},
                                       ceiling={"s": {"x": n(width=3), "y": n(width=1), "z": Mono()}})
    assert not ctx.settled and raised == []


def test_a_ceiling_with_a_change_the_iterate_lacks_is_not_read(monkeypatch):
    """x' = max(x, 1 + x/2) while y has no change; from a change y, x' also reads 5 - 2y, decreasing in y. The ceiling
    (3, 1) is a pre-fixed point (5 - 2 = 3) above the iterate (x < 2, y None), but the map check frees x only, so y's
    effect is unchecked: the ceiling is not read, the run is unsettled."""
    def sweep(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, weak, checking, held):
        x, y = streams.get("s", {}).get("x", Mono()), streams.get("s", {}).get("y")
        grown = [x, n(width=1) + x / 2] + ([] if y is None else [n(width=5) - y * 2])
        return SweepContext(issues=[], certified_map=True), None, None, {"s": {"x": mono_max(grown), "y": y}}

    monkeypatch.setattr(solve, "_pass", sweep)
    _solve_refused(monkeypatch)
    with fixpoint.bounded() as raised:
        ctx, *_ = solve._sweep_changes(Graph(), {}, Assumptions(), {}, None, {},
                                       ceiling={"s": {"x": n(width=3), "y": n(width=1)}})
    assert not ctx.settled and raised == []


@pytest.mark.parametrize("writes, y, monotone", [(_halving, n(), True), (_non_monotone_held, n(width=1), False)])
def test_the_ceiling_s_map_check_refuses_a_sweep_that_is_not_monotone(writes, y, monotone):
    """`above`'s check (`solve._least_fixed_point` below a ceiling, x = 3) above the iterate x = 3/2, y = 1:
    `_halving`'s map is monotone; `_non_monotone_held`'s y decreases in x past 2, so a ceiling is never read on it
    (y: each one's own floor)."""
    def sweep(state, checking):
        x, y = writes(state["s"]["x"], state["s"]["y"])
        return SweepContext(issues=[], certified_map=True), None, None, {"s": {"x": x, "y": y}}
    streams = {"s": {"x": n(width="3/2"), "y": y}}
    paths, ceiling = set(solve._leaves(streams)), {"s": {"x": n(width=3), "y": y}}
    if monotone:
        assert solve._least_fixed_point(sweep, streams, paths, ceiling) == streams
    else:
        with pytest.raises(fixpoint.Unsolved, match="not monotone"):
            solve._least_fixed_point(sweep, streams, paths, ceiling)


def test_inside_bounded_a_solve_that_bounded_nothing_must_be_a_fixed_point(monkeypatch):
    """A wrong solve (x = 5 for x' = max(1, 1 + x/2): a strict pre-fixed point, not the least fixed point 2) that read
    no group at its threshold raises inside `fixpoint.bounded` as outside it: only a bounded solve may be pre-fixed."""
    monkeypatch.setattr(solve, "_least_fixed_point", lambda sweep, streams, solved: {"s": {"x": n(width=5), "y": n()}})
    with fixpoint.bounded(), pytest.raises(RuntimeError, match="is not one of the sweep"):
        _swept_channels(lambda x, y: (mono_max([n(width=1), n(width=1) + x / 2]), n()), monkeypatch)


def test_a_free_pass_s_solve_forms_scales_of_any_size():
    """A scale of 34 monomials (17 mins of two axes each) outgrows the cap, but not inside `exponents.uncapped` (where
    `solve._least_fixed_point` solves a free pass's map) or `exponents.free`."""
    pairs = [mono_min([n(**{f"a{i}": -1}), n(**{f"b{i}": -1})]) for i in range(17)]
    with pytest.raises(ScaleTooComplex):
        mono_max(pairs)
    with exponents.uncapped():
        assert sum(map(len, exponents._groups(mono_max(pairs)))) == 34
    with exponents.free(["a0"]):
        assert sum(map(len, exponents._groups(mono_max(pairs)))) == 34
    with pytest.raises(ScaleTooComplex):
        mono_max(pairs)


def _counted(sweep):
    """``sweep`` and the list of its calls' ``checking`` flags."""
    calls = []

    def counted(state, checking):
        calls.append(checking)
        return sweep(state, checking)
    return counted, calls


def _flip(state, checking):
    """x -> 1 - x in width exponents: from 0 the plain iterates are 1, 0, 1, 0, ... for ever."""
    x = state["s"]["c"]
    return SweepContext(issues=[], certified_map=True), {"s": {"c": n(width=1) - x}}


def test_an_oscillating_sweep_is_refused_as_not_monotone_in_finite_time():
    """The plain iterates of `_flip` never settle; `solve.least_swept` stops them after `solve.SOLVE_AFTER` sweeps, the
    iterate there (0) is below its sweep (1), so the solve's monotonicity check is what refuses: the reason names it,
    the state returned is that iterate and the sweeps run are those and the solve's one free pass."""
    sweep, calls = _counted(_flip)
    results, state, (why, kind) = solve.least_swept(sweep, {"s": {"c": Mono()}})
    assert state == results[-1] == {"s": {"c": Mono()}}
    assert kind == solve.REFUSED and why.startswith("are refused: no exact least fixed point: ")
    assert "is not monotone" in why
    assert calls == [True] * solve.SOLVE_AFTER + [False]


def test_a_sweep_whose_live_leaves_oscillate_is_refused_in_finite_time():
    """A leaf b that appears and disappears every sweep (a: constant): a leaf no earlier state had resets the sweep
    count once (b, at the first sweep), so the plain sweeps stop after `solve.SOLVE_AFTER` + 1 sweeps, under the bound
    `solve.SOLVE_AFTER` times (leaves + 1); the solve then refuses a map that changes which channels carry a change."""
    def oscillating(state, checking):
        return SweepContext(issues=[], certified_map=True), {
            "a": n(width=1), "b": None if state["b"] is not None else n(width=1)}

    sweep, calls = _counted(oscillating)
    results, state, (why, kind) = solve.least_swept(sweep, {"a": n(width=1), "b": None})
    leaves = 2
    assert calls.count(True) == solve.SOLVE_AFTER + 1 <= solve.SOLVE_AFTER * (leaves + 1)
    assert calls == [True] * (solve.SOLVE_AFTER + 1) + [False]
    assert kind == solve.REFUSED
    assert why.startswith("are refused: no exact least fixed point: the swept map changes which channels carry a "
                          "change")
    assert state == results[-1] and state["b"] is not None


def test_a_sweep_outgrowing_the_scale_cap_raises_first_and_goes_to_the_solve_after_a_valued_state():
    """`solve.least_swept`: a sweep raising `ScaleTooComplex` at its first call raises it; one raising after a state
    with a value goes to the solve (as the last counted sweep does), whose refusal then names the cap."""
    def outgrown(after):
        calls = []

        def sweep(state, checking):
            calls.append(checking)
            if len(calls) > after:
                raise ScaleTooComplex("planted: a reduced scale of 99 monomials")
            return SweepContext(issues=[], certified_map=True), {"s": {"c": n(width=len(calls))}}
        return sweep, calls

    sweep, calls = outgrown(0)
    with pytest.raises(ScaleTooComplex, match="planted"):
        solve.least_swept(sweep, {"s": {"c": Mono()}})
    assert calls == [True]
    sweep, calls = outgrown(1)
    results, state, (why, kind) = solve.least_swept(sweep, {"s": {"c": Mono()}})
    assert state == {"s": {"c": n(width=1)}} and results[-1] == state
    assert kind == solve.REFUSED and why.startswith("are refused: no exact least fixed point: ")
    assert why.count("(a sweep outgrew the scale cap: planted") == 1
    assert calls == [True, True, False]


def test_a_solved_state_that_is_not_a_sweep_fixed_point_raises(monkeypatch):
    """The solver's answer is checked against one more sweep: a state the sweep does not return is a bug, not a
    result."""
    def writes(x, y):
        return mono_max([x, n(width=1) + x / 2]), y

    def wrong(sweep, streams, solved):
        return {"s": {"x": n(width=1), "y": Mono()}}

    monkeypatch.setattr(solve, "_least_fixed_point", wrong)
    with pytest.raises(RuntimeError, match="is not one of the sweep"):
        _swept_channels(writes, monkeypatch)


def _type_branch(x):
    """x' = max(x, 1 + a x) with t = min(x, 50) and a = 1/2 where t is a `Mono`, 99/100 where it is an envelope (width
    exponents): the concrete iterates (monomials) approach 2, the swept state's t is an envelope (limit 100)."""
    x = n() if x is None else x
    t = x.min(n(width=50))
    return n(width=1) + x * (Fraction(1, 2) if type(t) is Mono else Fraction(99, 100))


def test_a_sweep_not_the_engine_s_propagation_is_refused_not_solved(monkeypatch):
    """A Python sweep body (here one reading a scale's form, `type(t) is Mono`, which no `isinstance` guard sees) does
    not carry the engine's pass attestation: refused, never solved at 100 (the concrete iterates approach 2)."""
    def sweep(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, weak, checking, held):
        x = streams.get("s", {}).get("prop")
        new = mono_max([v for v in (x, _type_branch(x)) if v is not None])
        return SweepContext(issues=[], certified_map=False), None, None, {"s": {"prop": new}}

    monkeypatch.setattr(solve, "_pass", sweep)
    ctx, _, _, streams = solve._sweep_changes(Graph(), {}, Assumptions(), {}, None, {})
    assert not ctx.settled and "its map is not certified" in ctx.unsettled[0]
    assert streams["s"]["prop"].le(n(width=2))


@pytest.mark.parametrize("direction", ["forward", "delta", "backward", "copy_backward"])
def test_a_primitive_rule_of_its_own_python_is_refused_by_the_registry(direction):
    """A route whose rule is a Python method (wrapping the rule set's, which no guard can tell from one reading a
    scale's form) is refused as the registry is built, so the free pass runs only rule sets; the shipped one passes."""
    route = primitives.PRIMITIVES["route"]
    own = type("OwnRule", (type(route),), {direction: lambda self, *args: getattr(route, direction)(*args)})
    primitives.check_rule_sets(primitives.PRIMITIVES)
    why = "copy_backward must be a shipped" if direction == "copy_backward" else "forward, delta and backward must run"
    with pytest.raises(TypeError, match=f"^route: {why}"):
        primitives.check_rule_sets(primitives.PRIMITIVES | {"route": own()})


def mutual_noise_streams() -> tuple[Graph, dict]:
    """Two streams at init n^-3, each seeded by a dropout's noise n^-8, written by a scaled RMS norm of itself (the
    noise min(x + 1, -2)) and by a capped product of both, norm(h1 h2 + bias) n^-1 (min(x + y - 1, -1)); the streams
    are read detached, so their gradients do not grow through those writes."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    streams = []
    for i in (1, 2):
        start = g.scale(g.input(f"x{i}", d, encoding="dense"), n(width=-3), name=f"start{i}")
        streams.append(g.stream(g.dropout(start, name=f"drop{i}", ratio=n(width=-5)), f"h{i}", depth=Mono()))
    reads = [g.stop_gradient(h, name=f"read{i}") for i, h in enumerate(streams, 1)]
    product = g.add(g.mul(*reads, name="prod"), g.input("bias", d, encoding="dense"), name="biased")
    cap = g.norm(product, "capped", gain=False)
    outs = []
    for i, (h, read) in enumerate(zip(streams, reads), 1):
        own = g.scale(g.norm(read, f"ln{i}", gain=False), n(width=-2), name=f"own{i}")
        h = g.residual(h, own, f"self{i}", scale=Mono())
        outs.append(g.residual(h, g.scale(cap, n(width=-1), name=f"cross{i}"), f"crossres{i}", scale=Mono()))
    g.loss(g.linear(g.add(*outs, name="sum"), vocab, "head"))
    return g, {"head": ParamScales(n(width=-1), n(width=-1), n(width=-1))}


def test_mutually_waiting_noise_streams_settle_at_the_plain_sweeps_limit(monkeypatch):
    """`mutual_noise_streams`: holding y, the least x jumps from -2 to -1 as y crosses 1, and y's mirrors it, so every
    equation of the exact solve waits on the other (once refused: unsettled). Settled at the fixed point the plain
    sweeps of the same noise pass reach, more than `solve.SOLVE_AFTER` sweeps up (the capped sweeps' result)."""
    enforced, swept = [], []
    enforce, exact = fixpoint._enforced, solve.least_swept

    def spied_enforced(system, eliminated):
        enforced.append(set(system))
        return enforce(system, eliminated)

    def spied_swept(sweep, state):
        found = exact(sweep, state)
        if sweep.__qualname__ == "_propagate_noise.<locals>.sweep":
            swept.append((sweep, found[1:]))
        return found
    monkeypatch.setattr(fixpoint, "_enforced", spied_enforced)
    monkeypatch.setattr(solve, "least_swept", spied_swept)
    d = solve.evaluate(*mutual_noise_streams(), unsettled=True)
    assert d.unsettled == () and d.settled
    assert enforced and all(len(variables) == 2 for variables in enforced)     # each stream waited on the other
    assert swept
    for sweep, (solved, why) in swept:
        state, passes = {}, 0
        while (after := sweep(state, True)[-1]) != state:
            state, passes = after, passes + 1
        assert why is None and solved == state == {h: d.noise[h] for h in state} and passes > solve.SOLVE_AFTER
