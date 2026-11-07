"""`solve._sweep_changes`: a stream approaching its fixed point geometrically (a route's flip term reads half its step's
exponent) is certified at its exact limit; one that cannot be is unsettled, and its coefficients are refused."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Assumptions, Graph, Mono, Propagation, solve
from tensor_engine.exponents import mono_max
from tensor_engine.model_zoo.models import slow_stream
from tensor_engine.parameterization import parameterize
from tensor_engine.rules import ParamScales

n = Mono.of
RAYS = [{"width": Fraction(1)}, {"depth": Fraction(1)}, {"experts": Fraction(1)},
        {"width": Fraction(1), "depth": Fraction(2), "experts": Fraction(3)},
        {"width": Fraction(3), "depth": Fraction(1), "experts": Fraction(1, 2)}]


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


def _evaluated(g, scales):
    assumptions = solve.resolve_assumptions(g, Assumptions(propagation=Propagation(), grown_starts=()))
    return solve.evaluate_resolved(g, scales, assumptions, {"res": n(depth=-1)})


def test_a_route_flip_stream_is_certified_at_the_limit_of_its_sweeps(monkeypatch):
    """The certified streams are the limit of the plain sweeps: on every ray each iterate is below them and its gap to
    them halves exactly from one sweep to the next (x -> a + x/2, limit 2a), which no other value satisfies."""
    g, scales = routed_stream()
    certified = _evaluated(g, scales)
    assert certified.settled and certified.issues == []
    iterates = []
    real = solve._pass

    def recorded(*args):
        out = real(*args)
        iterates.append(out[3]["stream"])
        return out

    monkeypatch.setattr(solve, "_extrapolated", lambda trail: None)
    monkeypatch.setattr(solve, "_pass", recorded)
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 30)
    plain = _evaluated(g, scales)
    assert not plain.settled
    assert len(iterates) == 30
    for channel, limit in certified.streams["stream"].items():
        for ray in RAYS:
            gaps = [limit.at(ray) - it[channel].at(ray) for it in iterates[10:]]
            assert all(gap >= 0 for gap in gaps), (channel, ray)
            assert all(early == 2 * late for early, late in zip(gaps, gaps[1:])), (channel, ray, gaps)
    assert any(limit.at(ray) != iterates[-1][c].at(ray) for c, limit in certified.streams["stream"].items()
               for ray in RAYS)       # the plain sweeps never reach it


def test_the_extrapolation_is_exact_for_a_half_slope_map_and_absent_for_a_drift():
    """x -> max(c, a + x/2) from a: the limit max(c, 2a) from three iterates. x -> x + a (no limit) gives none, and so
    does a climb mixed into a halving, which gains a piece per sweep (as DeepSeek-V4.1's mHC built parts do)."""
    a, c = n(width=-1, depth="-1/2"), n(depth=-1)

    def trail(step, start, sweeps=4):
        out, x = [], start
        for _ in range(sweeps):
            x = step(x)
            out.append({"stream": {"prop": x, "frozen": None}})
        return out

    halving = trail(lambda x: mono_max([c, a + x / 2]), a)
    assert solve._extrapolated(halving) == {"stream": {"prop": mono_max([c, a * 2]), "frozen": None}}
    assert solve._extrapolated(trail(lambda x: x + a, a)) is None
    cap = n(depth="-1/2")
    climbing = trail(lambda x: mono_max([x + n(width="1/2"), (x + a) / 2]).min(cap), n(depth=-1, width=-1))
    assert solve._extrapolated(climbing) is None


def test_an_unsettled_derivation_s_coefficients_are_refused():
    """slow_stream's fixed point jumps across the cone: the evaluation is unsettled and parameterize renders no rule
    from it."""
    g, scales = slow_stream(-5)
    d = solve.evaluate(g, scales)
    assert not d.settled
    with pytest.raises(ValueError, match="coefficients not derived: the derivation's fixed points did not settle "
                                         r"\(residual stream changes still move inside the cone"):
        parameterize(d, ADAM)
