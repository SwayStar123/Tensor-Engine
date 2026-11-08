"""`solve._sweep_changes`: the streams settle at their least fixed point, the sweeps' or, where they only approach it
(a route's flip term reads half its step's exponent), `fixpoint`'s exact solution. Where that is refused too, the
evaluation is unsettled and its coefficients are refused."""
import random
import re
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Assumptions, Graph, Mono, Propagation, fixpoint, solve
from tensor_engine.exponents import mono_max
from tensor_engine.model_zoo.models import slow_stream
from tensor_engine.parameterization import parameterize
from tensor_engine.rules import ParamScales
from tests.sweep_context import SweepContext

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


def _settles_at_the_kleene_limit(g, scales, monkeypatch) -> bool:
    """Its derivation settles, and its streams bound the plain sweeps' iterates (exact solver off, 60 sweeps) from
    above, within 2^-40 on rays along each axis and a mixed one. Whether the solver was needed."""
    assumptions = solve.resolve_assumptions(g, Assumptions(propagation=Propagation(), grown_starts=()))
    solves = []
    exact = solve._least_fixed_point

    def spied(*args):
        solves.append(None)
        return exact(*args)
    monkeypatch.setattr(solve, "_least_fixed_point", spied)
    d = solve.evaluate_resolved(g, scales, assumptions, {"res": n(depth=-1)})
    assert d.settled and not d.unsettled
    monkeypatch.setattr(solve, "_least_fixed_point", _refused)
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 60)
    kleene = solve._sweep_changes(g, scales, assumptions, {"res": n(depth=-1)}, None, {})[3]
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


def test_an_unsettled_derivation_s_coefficients_are_refused():
    """slow_stream's fixed point jumps across the cone: the evaluation is unsettled and parameterize renders no rule
    from it."""
    g, scales = slow_stream(-5)
    d = solve.evaluate(g, scales, unsettled=True)
    assert not d.settled
    assert "least solution is not decided by the threshold rule" in d.unsettled[0]
    with pytest.raises(ValueError, match="coefficients not derived: the derivation's fixed points did not settle "
                                         r"\(residual stream changes still move inside the cone"):
        parameterize(d, ADAM)


def test_the_refusal_carries_every_unsettled_reason():
    """parameterize names `Derivation.unsettled` as recorded, a reason without "settle" in its text too (an injected
    proved-divergence text: the refusal once filtered the issues for "settle")."""
    g, scales = slow_stream(-5)
    d = solve.evaluate(g, scales, unsettled=True)
    why = "residual stream changes diverge: from sweep 2 on, each sweep multiplies stream prop by n"
    with pytest.raises(ValueError, match=re.escape(f"did not settle ({'; '.join(d.unsettled + (why,))})")):
        parameterize(replace(d, unsettled=d.unsettled + (why,)), ADAM)


def test_a_prediction_off_an_unsettled_evaluation_is_refused():
    """`evaluate` refuses slow_stream's unsettled evaluation unless asked for the diagnostic, and a reader taking
    predictions off one (`tests.slope_null.predicted`) is refused too, not handed the last iterate's exponents."""
    from tests import slope_null
    g, scales = slow_stream(-5)
    with pytest.raises(solve.Unsettled, match="residual stream changes still move inside the cone"):
        solve.evaluate(g, scales)
    d = solve.evaluate(g, scales, unsettled=True)
    assert not d.settled
    with pytest.raises(solve.Unsettled):
        slope_null.predicted(d, {})


def _swept(writes, monkeypatch) -> tuple[bool, Mono]:
    """`solve._sweep_changes` on one stream swept x -> max(x, writes(x)) from no change: (settled, its value)."""
    def sweep(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, weak, checking):
        x = streams.get("s", {}).get("prop")
        new = mono_max([v for v in (x, writes(x)) if v is not None])
        return SweepContext(unsettled=[], issues=[]), None, None, {"s": {"prop": new}}

    monkeypatch.setattr(solve, "_pass", sweep)
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 30)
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


def test_the_solver_finds_the_least_fixed_point_the_sweeps_do_not_reach_in_their_cap(monkeypatch):
    """`_creeping`'s least fixed point 50 is far past the 30-sweep cap (the iterate there is below it): the exact
    solver gives 50, not the slope piece's 100, and without it the sweeps are unsettled."""
    assert _swept(_creeping, monkeypatch) == (True, n(width=50))
    monkeypatch.setattr(solve, "_least_fixed_point", _refused)
    settled, last = _swept(_creeping, monkeypatch)
    assert not settled and last.le(n(width=50)) and last != n(width=50)


def test_an_unsettled_derivation_samples_no_coupled_rule_and_says_so(monkeypatch):
    """With one stream sweep the deep transformer's rounds do not settle: it is returned unsettled at once, its per-axis
    product named unchecked, no coupled rule sampled off its rows; with enough sweeps it settles and holds its inits."""
    from tensor_engine import derive_for
    from tensor_engine.model_zoo.models import deep_transformer
    settled = derive_for(deep_transformer(), ADAM)
    assert settled.settled and settled.held_inits
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    d = derive_for(deep_transformer(), ADAM)
    assert d.unsettled and not d.coupled and not d.held_inits
    assert d.joint_optimality_unchecked == [
        f"every coupled rule: not sampled, the derivation did not settle; {solve.PRODUCT_KEPT}"]
