"""`solve.evaluate`'s stream loop: a slowly converging stream is reported as unconverged, not as divergent; a growth
proved constant (`solve._constant_growth`) is reported and extrapolated to the cap exactly."""
from collections import defaultdict
from dataclasses import fields
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import Assumptions, Graph, Mono, Propagation
from tensor_engine import solve
from tensor_engine.exponents import (ONE, Envelope, NotUniform, leading, mono_max, mono_min, same_on_axes,
                                   swept, witness)
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.rules import Channel, ParamScales
from tests.frontier_replicas_shared import traced

n = Mono.of
WHOLE_CHANGE_BUILT = Assumptions(propagation=Propagation())


def slow_stream() -> tuple[Graph, dict]:
    """A stream at scale n^-1/4 (embedding init) whose embedding moves it by n^-5 per step, and one block
    norm -> W_in (n -> fixed fan-out) -> W_out (fixed fan-in -> n) -> residual. The norm passes the stream's relative
    change (S + 1/4, saturating at 0), W_in's random part acts on it with the operator-norm gain n (fan_in > fan_out: the whole change
    built through W_in^T, `Propagation()`; the derived share of this hand-written parameterization is smaller and converges
    faster), so with
    the inits below each sweep raises the stream's change by n^1/8 until the norm saturates: the fixed point n^-1/8 is
    reached after ~40 sweeps (hand-specified scales, every check satisfied but one: the norm reads the vanishing
    stream in its linear regime)."""
    g = Graph()
    vocab, d, m = g.dim("vocab"), g.dim("d", width=1), g.dim("m")
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono())
    y = g.linear(g.linear(g.norm(h, "ln", gain=False), m, "W_in"), d, "W_out")
    g.loss(g.linear(g.residual(h, y, "res", scale=Mono()), vocab, "head"))

    def scales(sigma, mu):
        return ParamScales(n(width=sigma), n(width=mu), n(width=mu))
    return g, {"embed": scales("-1/4", -5), "W_in": scales(-1, -7), "W_out": scales("-1/8", -7),
               "head": scales(-1, -1)}


def test_the_slow_stream_converges_within_the_cap():
    """It needs ~40 sweeps, which the default cap allows."""
    g, scales = slow_stream()
    d = solve.evaluate(g, scales, WHOLE_CHANGE_BUILT)
    assert d.issues == ["degenerate: norm ln reads its input stream below its own O(1) scale on the ray width=1: the read "
                        "(trained: init scale or change) n^(-1/8) vanishes there"]
    (note,) = d.assumed         # its norm's fixed eps outgrows the n^-1/2 input
    assert note.startswith("ln adds a fixed eps") and "along width" in note
    assert d.delta["stream"] == n(width="-1/8")


def test_a_slow_stream_is_reported_unconverged_not_divergent(monkeypatch):
    """Below the sweeps it needs, evaluate reports no fixed point within the cap, not divergence."""
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 20)
    g, scales = slow_stream()
    d = solve.evaluate(g, scales, WHOLE_CHANGE_BUILT)
    message = [i for i in d.issues if "fixed point" in i]
    assert message and "within 20 sweeps" in message[0]
    assert not any("diverge" in i for i in d.issues)


def diverging_stream() -> tuple[Graph, dict]:
    """A stream with one block W (n -> n) at O(1) entries: its random part multiplies the stream's change by n^(1/2)
    each sweep, and nothing caps it."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono())
    g.loss(g.linear(g.residual(h, g.linear(h, d, "W"), "res", scale=Mono()), vocab, "head"))

    def scales(sigma, mu):
        return ParamScales(n(width=sigma), n(width=mu), n(width=mu))
    return g, {"embed": scales(0, 0), "W": scales(0, -1), "head": scales(-1, -1)}


def _tried(monkeypatch) -> list:
    """(observed growth, `_constant_growth`'s answer) of each try."""
    tries = []
    proof = solve._constant_growth

    def spy(step, before, after):
        old, new = solve._leaves(before), solve._leaves(after)
        observed = {k: v - old[k] for k, v in new.items() if v is not None and old.get(k) is not None}
        tries.append((observed, proof(step, before, after)))
        return tries[-1][1]
    monkeypatch.setattr(solve, "_constant_growth", spy)
    return tries


def _sweeps(monkeypatch) -> list:
    """The streams each `_pass` returns."""
    states = []
    sweep = solve._pass

    def recorded(*args, **kwargs):
        result = sweep(*args, **kwargs)
        states.append(result[3])
        return result
    monkeypatch.setattr(solve, "_pass", recorded)
    return states


def test_a_constant_growth_that_ends_is_not_proved(monkeypatch):
    """The slow stream grows by n^(1/8) a sweep, the same at every try, until its norm saturates: the proof fails at
    each (the swept sweep saturates), so it settles as before."""
    tries = _tried(monkeypatch)
    d = solve.evaluate(*slow_stream(), WHOLE_CHANGE_BUILT)
    assert d.settled and d.delta["stream"] == n(width="-1/8")
    assert len(tries) >= 4 and all(proved is None for _, proved in tries)
    assert all(observed == {("stream", Channel.PROP): n(width="1/8"), ("stream", Channel.PROP_GROWN): ONE}
               for observed, _ in tries)


def test_the_reported_growth_is_the_capped_runs(monkeypatch):
    """The proved growth is the full run's last per-sweep growth at the cap, and the early stop returns that run's
    result: only the issue naming the growth differs."""
    tries = _tried(monkeypatch)
    proved = solve.evaluate(*diverging_stream(), WHOLE_CHANGE_BUILT)
    growth = next(found for _, found in tries if found is not None)
    assert growth == {("stream", Channel.PROP): n(width="1/2"), ("stream", Channel.PROP_GROWN): n(width="1/2")}
    monkeypatch.setattr(solve, "_constant_growth", lambda step, before, after: None)
    states = _sweeps(monkeypatch)
    capped = solve.evaluate(*diverging_stream(), WHOLE_CHANGE_BUILT)
    assert {("stream", c): v - states[-2]["stream"][c] for c, v in states[-1]["stream"].items()} == growth
    (reported,) = [i for i in proved.issues if "diverge" in i]
    assert ("from sweep 2 on, each sweep multiplies stream prop by n^(1/2); stream prop_grown by n^(1/2)" in reported
            and reported.endswith(f"cap: {capped.streams}"))
    (unconverged,) = [i for i in capped.issues if "did not reach a fixed point" in i]
    assert [unconverged if i == reported else i for i in proved.issues] == capped.issues
    assert (proved.forward, proved.delta, proved.streams, proved.settled) == (
        capped.forward, capped.delta, capped.streams, capped.settled)


def test_the_proof_stops_the_sweep_early(monkeypatch):
    """Proved at its second sweep, the diverging stream takes two sweeps, the swept one and the cap's last, not the
    cap's."""
    states = _sweeps(monkeypatch)
    solve.evaluate(*diverging_stream(), WHOLE_CHANGE_BUILT)
    proved = len(states)
    monkeypatch.setattr(solve, "_constant_growth", lambda step, before, after: None)
    solve.evaluate(*diverging_stream(), WHOLE_CHANGE_BUILT)
    assert proved <= 4 < solve.MAX_STREAM_ITERATIONS <= len(states) - proved


CAP = n(width=10)
GROWTH = n(width=1)


def _streams(x):
    return {"s": {"c": x}}


BELOW_ONE = n(width=-9)               # from n^-10, a step growing by n while a read says it is below 1
LIFTED = n(width=-5, depth=-1)        # below x = n^k on every ray from k = -5 on
SPLIT = mono_max([n(width=1), n(depth=1)])
READS = {
    "eq": lambda x: x != ONE,
    "le": lambda x: not ONE.le(x),
    "get": lambda x: x.get("width") < 0,
    "at": lambda x: x.at({"width": Fraction(1)}) < 0,
    "axes": lambda x: "width" in x.axes,
    "value": lambda x: x.value(defaultdict(lambda: 2.0)) < 1,
    "powers": lambda x: dict(x.powers).get("width", 0) < 0,
    "hash": lambda x: len({x, ONE}) == 2,                           # the keys coincide at 1
    "strictly_below": lambda x: not x.strictly_below(x + GROWTH),   # the swept axis is carried alike by both
    "witness": lambda x: witness(ONE, x) is not None,
    "same_on_axes": lambda x: not same_on_axes(x, ONE),
    "type": lambda x: isinstance(mono_max([x, LIFTED]), Envelope),
    "leading": lambda x: _raises(lambda: leading([x, LIFTED], "x")),
    "envelope_plus_mono": lambda x: (x + SPLIT).groups[0][0] == x + n(depth=1),     # the groups reorder at x = 1/n
    "str": lambda x: "n^-" in str(x),
}


def _raises(f) -> bool:
    try:
        f()
    except ValueError:
        return True
    return False


@pytest.mark.parametrize("grows", READS.values(), ids=READS.keys())
def test_the_proof_refuses_a_branch_on_a_read_of_the_grown_scale(grows):
    """A step growing by n while a read of its state says so, which ends (or never holds) on the real states: the swept
    state's read can differ between its slices, so the proof refuses it (one case per guarded read)."""
    def step(state):
        x = state["s"]["c"]
        return _streams(x + GROWTH if grows(x) else x)
    assert solve._constant_growth(step, _streams(GROWTH * -10), _streams(BELOW_ONE)) is None
    states = [BELOW_ONE]
    for _ in range(20):
        states.append(step(_streams(states[-1]))["s"]["c"])
    assert any(y != x + GROWTH for x, y in zip(states, states[1:]))


def test_the_proof_sees_a_cap_and_proves_a_free_growth():
    """min(x + n, n^10) grows by n until its cap: the swept step is capped, not grown. x + n is proved."""
    assert solve._constant_growth(lambda state: _streams(mono_min([state["s"]["c"] + GROWTH, CAP])), _streams(ONE),
                                  _streams(GROWTH)) is None
    assert solve._constant_growth(lambda state: _streams(state["s"]["c"] + GROWTH), _streams(ONE),
                                  _streams(GROWTH)) == {("s", "c"): GROWTH}


def test_within_an_enclosing_proof_only_reads_alike_on_its_slices_pass():
    """Inside a swept step (`exponents.swept`): reads of swept scales answer where alike on every slice (their
    difference free of the swept axis) and are refused elsewhere; a nested proof sweeps its own axis."""
    swept_axis = Mono.of(s=1)
    with swept(["s"]):
        assert same_on_axes(swept_axis + GROWTH, swept_axis + GROWTH)
        assert not same_on_axes(swept_axis + GROWTH, swept_axis)
        with pytest.raises(NotUniform):
            same_on_axes(swept_axis, ONE)
        assert solve._constant_growth(lambda state: _streams(mono_min([state["s"]["c"] + GROWTH, CAP])),
                                      _streams(swept_axis), _streams(swept_axis + GROWTH)) is None
        assert solve._constant_growth(lambda state: _streams(state["s"]["c"] + GROWTH), _streams(swept_axis),
                                      _streams(swept_axis + GROWTH)) == {("s", "c"): GROWTH}


def test_an_axis_valued_zero_differs_from_an_absent_one():
    """The interior counter's reading (`solve._same_on_axes`): from 1 to min(n, L) a stream moved, though both are 1
    along each axis alone (min(n, L) carries the axes)."""
    split = mono_min([n(width=1), n(depth=1)])
    assert not solve._same_on_axes(_streams(ONE), _streams(split))
    assert solve._same_on_axes(_streams(split), _streams(split))


def _rounds(monkeypatch, grow) -> list:
    """`solve._sweep` on the multi-stream graph with each round's deviations ``grow`` of the last (of 1 where none; no
    stream changes); the deviations each round starts from."""
    starts = []

    def round_changes(graph, scales, assumptions, factors, injected, deviations, *rest):
        starts.append(deviations)
        return SimpleNamespace(settled=True, issues=[], deviations=deviations), {}, {}, {}
    monkeypatch.setattr(solve, "_sweep_changes", round_changes)
    monkeypatch.setattr(solve, "_trained_deviations", lambda graph, flows, fwd, change, scales, ctx, sweeps:
                        {k: grow(ONE if v is None else v) for k, v in ctx.deviations.items()})
    return starts


def _swept_rounds(monkeypatch, grow, graph=None):
    """The context `solve._sweep` returns for `_rounds` on ``graph`` (default: a new multi-stream graph), and the
    rounds' starts."""
    starts = _rounds(monkeypatch, grow)
    return solve._sweep(graph or conformance_graph(), {}, Assumptions(), {})[0], starts


def test_a_round_growth_that_ends_is_not_proved(monkeypatch):
    """Deviations growing by n a round up to n^10 grow alike for 9 rounds: the proof fails at each try (the swept round
    is capped), and the rounds settle at the cap."""
    tries = _tried(monkeypatch)
    ctx, _ = _swept_rounds(monkeypatch, lambda v: mono_min([v + GROWTH, CAP]))
    assert ctx.settled and ctx.issues == []
    assert set(ctx.deviations.values()) == {CAP}
    assert len(tries) >= 3 and all(proved is None and set(observed.values()) == {GROWTH} for observed, proved in tries)


def test_the_reported_round_growth_is_the_capped_runs(monkeypatch):
    """The proved growth per round is the full run's last at the cap, and the early stop returns that run's context
    and state: only the issue naming the growth differs."""
    tries = _tried(monkeypatch)
    graph = conformance_graph()
    proved, early = _swept_rounds(monkeypatch, lambda v: v + GROWTH, graph)
    growth = next(found for _, found in tries if found is not None)
    assert set(growth.values()) == {GROWTH}
    monkeypatch.setattr(solve, "_constant_growth", lambda step, before, after: None)
    capped, starts = _swept_rounds(monkeypatch, lambda v: v + GROWTH, graph)
    last = {(k,): v - starts[-2][k] for k, v in starts[-1].items()}
    assert last == growth and proved.deviations == capped.deviations == starts[-1]
    (reported,) = proved.issues
    (unconverged,) = capped.issues
    assert reported.startswith("copy deviations diverge: from round 2 on, each round multiplies ")
    assert "by n" in reported
    assert reported.split("state after the 200-round cap: ")[1] == unconverged.split("last state: ")[1]
    assert len(early) <= 4 < solve.MAX_STREAM_ITERATIONS == len(starts)


def test_a_real_graphs_jumps_change_only_their_issues(monkeypatch):
    """SP-style scales (init 1/sqrt(fan_in), O(1) Adam update entries, free multipliers 1) on the reduced DeepSeek-V4.1
    replica along width diverge: its streams' grown changes grow by n a sweep and its copy deviations by n a round,
    both proved. The early stops leave every field of the derivation the capped run's but the issues naming the
    growths."""
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 8)
    graph = traced("deepseek_v41", "reduced").graph.along({"width": 1}, axis="width")
    sp = {name: ParamScales(None if p.zero_init else -p.fan_in / 2, ONE) for name, p in graph.params.items()}
    factors = {op.output.name: ONE for op in graph.free_scales}
    tries = _tried(monkeypatch)
    proved = solve.evaluate(graph, sp, factors=factors)
    found = [set(growth) for _, growth in tries if growth is not None]
    assert {("enc.stream", Channel.PROP_GROWN), ("dec.stream", Channel.PROP_GROWN)} in found
    assert any(isinstance(key[0], tuple) for growth in found for key in growth)     # a round's (tensor, copy axis)
    monkeypatch.setattr(solve, "_constant_growth", lambda step, before, after: None)
    capped = solve.evaluate(graph, sp, factors=factors)
    assert len(proved.issues) == len(capped.issues)
    differ = [(p.split(": ")[0], c.split(";")[0]) for p, c in zip(proved.issues, capped.issues) if p != c]
    assert differ == [("residual stream changes diverge",
                       "residual stream changes did not reach a fixed point within 8 sweeps"),
                      ("copy deviations diverge", "copy deviations did not reach a fixed point within 8 rounds")]
    for f in fields(solve.Derivation):
        if f.name != "issues":
            assert repr(getattr(proved, f.name)) == repr(getattr(capped, f.name)), f.name
