"""`solve._sweep_changes`: the streams' fixed point is the one the sweeps reach. A stream approaching its fixed point
geometrically (a route's flip term reads half its step's exponent) is unsettled, and its coefficients are refused:
extrapolating its limit is unsound (`test_sweeps_settle_at_the_least_fixed_point_and_refuse_a_geometric_approach`);
exact least fixed points are docs/cloud_leads/98.md."""
import re
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Assumptions, Graph, Mono, Propagation, solve
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import mono_max
from tensor_engine.model_zoo.models import slow_stream
from tensor_engine.parameterization import parameterize
from tensor_engine.rules import ParamScales
from tests.sweep_context import SweepContext

n = Mono.of


def routed_stream() -> tuple[Graph, dict]:
    """A stream whose block routes over experts with scores read off the stream: the route's flip term reads half the
    stream's change, so each sweep halves the distance to the fixed point (at these scales, which a derivation of the
    graph evaluates on its way)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    members = g.dim("members", base_size=1, experts=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=n(depth=1))
    x = g.norm(h, "ln", gain=False)
    routed = g.route(g.linear(x, members, "W_scores"), g.linear(x, (members, d), "W_values"), members,
                     n(experts=Fraction(1, 2)), "routed", top_base_size=1)
    g.loss(g.linear(g.residual(h, routed, "res"), vocab, "head"))
    step = n(depth=-1, experts="-1/4")
    return g, {"embed": ParamScales(n(), step + n(width="-1/2"), n()),
               "W_scores": ParamScales(n(width=-1), step + n(width="-3/2"), n(width=-1)),
               "W_values": ParamScales(n(width=-1), step + n(width=-2), n(width="-3/2")),
               "head": ParamScales(n(width=-1), None, n(width=-1))}


def test_a_route_flip_stream_is_refused_not_read_at_an_iterate():
    """The flip term's geometric approach never reaches its fixed point: the evaluation is unsettled, a reader of its
    rows is refused (`solve.Unsettled`, naming why), and parameterize renders no rule from its last iterate."""
    g, scales = routed_stream()
    assumptions = solve.resolve_assumptions(g, Assumptions(propagation=Propagation(), grown_starts=()))
    why = r"residual stream changes did not reach a fixed point within \d+ sweeps"
    with pytest.raises(solve.Unsettled, match=r"^an evaluation did not settle; no reading is taken off it: " + why):
        solve.evaluate_resolved(g, scales, assumptions, {"res": n(depth=-1)})
    d = solve.evaluate_resolved(g, scales, assumptions, {"res": n(depth=-1)}, unsettled=True)
    (reason,) = d.unsettled
    assert re.match(why, reason) and reason in d.issues
    with pytest.raises(DerivationError, match=r"coefficients not derived: the derivation's fixed points did not settle \("
                                         + why):
        parameterize(d, ADAM)


def test_an_unsettled_derivation_s_coefficients_are_refused():
    """slow_stream's fixed point jumps across the cone: the evaluation is unsettled and parameterize renders no rule
    from it."""
    g, scales = slow_stream(-5)
    d = solve.evaluate(g, scales, unsettled=True)
    assert not d.settled
    with pytest.raises(DerivationError, match="coefficients not derived: the derivation's fixed points did not settle "
                                         r"\(residual stream changes still move inside the cone"):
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


def test_sweeps_settle_at_the_least_fixed_point_and_refuse_a_geometric_approach(monkeypatch):
    """Writes min(1 + x/2, max(31/16, 2x - 2)): iterates 1, 3/2, 7/4, 15/8 halve their gap to 2, a fixed point of the
    writes, but the min switches pieces below it and the least fixed point 31/16 is what the sweeps reach. Uncapped
    (1 + x/2) the approach is geometric and refused."""
    def writes(capped):
        def step(x):
            x = n() if x is None else x
            out = n(width=1) + x / 2
            return out.min(mono_max([n(width="31/16"), x * 2 - n(width=2)])) if capped else out
        return step

    assert _swept(writes(True), monkeypatch) == (True, n(width="31/16"))
    settled, last = _swept(writes(False), monkeypatch)
    assert not settled and last.le(n(width=2)) and last != n(width=2)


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
