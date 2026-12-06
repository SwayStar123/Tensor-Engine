"""`solve.evaluate`'s stream loop: a solved or derived fixed point of the streams depends on no sweep count (a slow
stream solved, a diverging one derived to diverge); the map extraction refuses any branch on a read of the state that
can differ between states, so the exact solve never answers against the plain sweeps; copy rounds that do not settle
are decided by the same solve with the whole round as its sweep (`solve._sweep`)."""
from tensor_engine.objectives import CROSS_ENTROPY
import ast
import builtins
import threading
from collections import defaultdict
from dataclasses import fields
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from tensor_engine import ADAM, Assumptions, Graph, Mono, Propagation, derive_for
from tensor_engine import fixpoint, solve
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.onset import orders
from tensor_engine.exponents import (ONE, Affine, Envelope, NotUniform, Var, leading, mono_max, mono_min, swept,
                                   sweeping, witness)
from tensor_engine.exponents import carries_axis, free, freed, is_envelope, is_mono, without_axes
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.rules import ParamScales
from tests.frontier_replicas_shared import traced
from tests.sweep_context import SweepContext, count_every_sweep
from tests.test_stream_fixed_point import _refused, routed_stream

n = Mono.of
ISINSTANCE = builtins.isinstance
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
    g.loss(g.linear(g.residual(h, y, "res", scale=Mono()), vocab, "head"), CROSS_ENTROPY)

    def scales(sigma, mu):
        return ParamScales(n(width=sigma), n(width=mu), n(width=mu))
    return g, {"embed": scales("-1/4", -5), "W_in": scales(-1, -7), "W_out": scales("-1/8", -7),
               "head": scales(-1, -1)}


@pytest.fixture(scope="module")
def slow_stream_evaluation():
    with pytest.MonkeyPatch.context() as patch:
        states = _sweeps(patch)
        d = solve.evaluate(*slow_stream(), WHOLE_CHANGE_BUILT)
    return d, len(states)


def test_the_slow_stream_reaches_its_fixed_point(slow_stream_evaluation):
    """Its fixed point (~40 plain sweeps away, solved exactly after `solve.SOLVE_AFTER`): the norm's vanishing read."""
    d, _ = slow_stream_evaluation
    assert d.issues == ["degenerate: norm ln reads its input stream below its own O(1) scale on the ray width=1: the read "
                        "(trained: init scale or change) n^(-1/8) vanishes there"]
    # its fixed eps outgrows the input
    assert d.eps_crossovers() == {("ln", "width")}
    assert d.delta["stream"] == n(width="-1/8")


def test_the_slow_stream_needs_no_sweep_count(slow_stream_evaluation):
    """Solved exactly after `solve.SOLVE_AFTER` counted sweeps (the first reaches the stream's channels: not counted),
    not swept its ~40."""
    d, sweeps = slow_stream_evaluation
    assert d.settled and d.delta["stream"] == n(width="-1/8") and sweeps == solve.SOLVE_AFTER + 2


def diverging_stream() -> tuple[Graph, dict]:
    """A stream with one block W (n -> n) at O(1) entries: its random part multiplies the stream's change by n^(1/2)
    each sweep, and nothing caps it."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono())
    g.loss(g.linear(g.residual(h, g.linear(h, d, "W"), "res", scale=Mono()), vocab, "head"), CROSS_ENTROPY)

    def scales(sigma, mu):
        return ParamScales(n(width=sigma), n(width=mu), n(width=mu))
    return g, {"embed": scales(0, 0), "W": scales(0, -1), "head": scales(-1, -1)}


def _sweeps(monkeypatch) -> list:
    """The streams each representative-layer `_pass` returns (`solve.earliest_layer` sweeps its own), but
    `solve._least_fixed_point`'s swept one."""
    states = []
    sweep = solve._pass

    def recorded(*args, **kwargs):
        result = sweep(*args, **kwargs)
        if not sweeping() and not result[0].assumptions.earliest:
            states.append(result[3])
        return result
    monkeypatch.setattr(solve, "_pass", recorded)
    return states


def test_a_diverging_stream_is_derived_to_diverge_without_a_sweep_count(monkeypatch):
    """W's random part multiplies the stream's change by n^(1/2) a sweep: after `solve.SOLVE_AFTER` counted sweeps (and
    the first, which reaches the channels) the exact solve derives that no finite fixed point exists
    (`fixpoint.Diverges`), naming the piece."""
    states = _sweeps(monkeypatch)
    d = solve.evaluate(*diverging_stream(), WHOLE_CHANGE_BUILT, unsettled=True)
    assert d.unsettled[0].startswith("residual stream changes diverge (derived): s[stream prop] = s[stream prop] "
                                     "n^(1/2) (after substituting 0 for s[stream prop_grown]) has no finite least ")
    assert len(states) == solve.SOLVE_AFTER + 1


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
    "strictly_below": lambda x: not x.strictly_below(x + GROWTH),   # equal along the swept axis: False on every ray
    # s below 2s on every ray, but not at t = 0 (both 1): the state never grows
    "strictly_below_scaled": lambda x: (x - BELOW_ONE).strictly_below((x - BELOW_ONE) * 2),
    "witness": lambda x: witness(ONE, x) is not None,
    "type": lambda x: is_envelope(mono_max([x, LIFTED])),
    "leading": lambda x: leading([x, n(width=-4)], "x") == x,       # n^-4 leads at x = n^-9, not on the free pass's x
    "envelope_plus_mono": lambda x: is_envelope(x + SPLIT) and (x + SPLIT).groups[0][0] == x + n(depth=1),
                                                                    # the groups reorder at x = 1/n
    "str": lambda x: "n^-" in str(x),
}


def _step_sweep(step):
    """A sweep of one stream channel s.c, x -> ``step(x)``: a seam standing in for the engine's propagation, whose
    free-axis pass attests its map (`solve._pass`)."""
    def sweep(state, checking):
        return SweepContext(issues=[], certified_map=True), _streams(step(state["s"]["c"]))
    return sweep


def _plain_limit(step, start):
    """The plain iteration of ``step`` from ``start``, to its fixed point (within 200 steps)."""
    for _ in range(200):
        after = step(start)
        if after == start:
            return start
        start = after
    raise AssertionError(f"{step} does not settle from {start}")


PATH = {("s", "c")}


@pytest.mark.parametrize("grows", READS.values(), ids=READS.keys())
def test_the_extraction_refuses_a_branch_on_a_read_of_the_state(grows):
    """A step growing by n while a read of its state says so, which ends (or never holds) on the real states: the swept
    state's read can differ between states, so the solver refuses (`NotUniform`, or `fixpoint.Unsolved` where the
    read raises a derivation error), one case per guarded read. It never answers against the plain iteration
    (`_plain_limit`), and `solve.least_swept` returns that limit or the refusal as its reason, not a swept-on state."""
    def step(x):
        return x + GROWTH if grows(x) else x
    limit = _plain_limit(step, BELOW_ONE)
    states = [BELOW_ONE]
    for _ in range(20):
        states.append(step(states[-1]))
    assert any(y != x + GROWTH for x, y in zip(states, states[1:]))
    with pytest.raises((NotUniform, fixpoint.Unsolved)):
        solve._least_fixed_point(_step_sweep(step), _streams(BELOW_ONE), PATH)
    _, state, why = solve.least_swept(_step_sweep(step), _streams(BELOW_ONE))
    if why is None:
        assert state == _streams(limit)
    else:
        assert why.kind == solve.REFUSED
        assert why.why.startswith(("are refused: the sweep's map is not extractable",
                                   "are refused: no exact least fixed "))


def test_the_solve_sees_a_cap_and_derives_a_free_growth():
    """min(x + n, n^10) grows by n until its cap: solved at n^10 exactly, as the plain sweeps' limit. x + n has no
    least fixed point: derived to diverge (`fixpoint.Diverges`), as `least_swept` reports it."""
    capped = _step_sweep(lambda x: mono_min([x + GROWTH, CAP]))
    assert solve._least_fixed_point(capped, _streams(ONE), PATH) == _streams(CAP)
    results, state, why = solve.least_swept(capped, _streams(ONE))
    assert why is None and state == _streams(CAP) == results[-1]
    free = _step_sweep(lambda x: x + GROWTH)
    with pytest.raises(fixpoint.Diverges):
        solve._least_fixed_point(free, _streams(ONE), PATH)
    why, kind = solve.least_swept(free, _streams(ONE))[2]
    assert kind == solve.DIVERGES and why.startswith("diverge (derived): s[s c] = s[s c] n has no finite")


def test_within_an_enclosing_proof_a_refused_solve_refuses_it_and_a_solvable_one_returns():
    """Inside a swept step (`exponents.swept`): reads of swept scales answer where alike on every slice (their
    difference free of the swept axis) and are refused elsewhere; `solve._solved` raises `NotUniform` for a refused or
    derived outcome (a slice could solve) and returns the solution of a solvable map."""
    swept_axis = Mono.of(s=1)
    capped = _step_sweep(lambda x: mono_min([x + GROWTH, CAP]))
    unsolvable = {"free": _step_sweep(lambda x: x + GROWTH),
                  "read": _step_sweep(lambda x: x + GROWTH if x != ONE else x)}
    with swept(["s"]):
        assert swept_axis + GROWTH == swept_axis + GROWTH
        with pytest.raises(NotUniform):
            swept_axis.le(ONE)
        for sweep in unsolvable.values():
            with pytest.raises(NotUniform, match="refused inside a swept step"):
                solve._solved(sweep, _streams(ONE))
        least, results, bounded = solve._solved(capped, _streams(ONE))
        assert least == results[-1] == _streams(CAP) and not bounded
    assert isinstance(solve._solved(unsolvable["free"], _streams(ONE)), fixpoint.Diverges)
    assert isinstance(solve._solved(unsolvable["read"], _streams(ONE)), NotUniform)


S = n(s=1)                      # a swept axis; its slice t is s = t n (`_slice`)
OPERANDS = {
    Mono: [S, S * 2, S + GROWTH, -S, ONE],
    Envelope: [Envelope(((S, GROWTH),)), Envelope(((S,), (GROWTH,))), SPLIT],     # built directly: `normal` refuses
    Affine: [Affine(S), Affine(S, ((Var("sigma", "W"), Fraction(1)),)), Affine(ONE)],
}
CLASS_READS = {
    "__eq__": lambda x, y: x == y,
    "__hash__": lambda x, y: hash(x),
    "__str__": lambda x, y: str(x),
    "__repr__": lambda x, y: repr(x),
    "powers": lambda x, y: x.powers,
    "get": lambda x, y: x.get("width"),
    "at": lambda x, y: x.at({"width": Fraction(1)}),
    "axes": lambda x, y: x.axes,
    "kind": lambda x, y: x.kind,
    "terms": lambda x, y: x.terms,
    "le": lambda x, y: x.le(y),
    "strictly_below": lambda x, y: x.strictly_below(y),
    "value": lambda x, y: x.value(defaultdict(lambda: 2.0)),
    "factor": lambda x, y: x.factor({"width": 2.0}),
    "count": lambda x, y: x.count(defaultdict(lambda: 2), 3),
    "power_terms": lambda x, y: x.power_terms(defaultdict(lambda: 2)),
}
BUILDS = {"of", "from_dict", "var", "max", "min", "__add__", "__radd__", "__sub__", "__rsub__", "__neg__", "__mul__",
          "__rmul__", "__truediv__", "__replace__", "__init__", "__setattr__", "__delattr__",
          "__getstate__"}        # values, refusals or a copy's state: what they return is read through the above


def _public(cls) -> set[str]:
    return {k for k, v in vars(cls).items() if (callable(v) or isinstance(v, property))
            and (not k.startswith("_") or k.endswith("__"))}


def _slice(x, t: int):
    """``x`` on the slice s = t n."""
    if isinstance(x, Affine):
        return Affine(_slice(x.const, t), x.coeffs)
    if isinstance(x, Envelope):
        return Envelope(tuple(tuple(_slice(m, t) for m in g) for g in x.groups))
    return Mono.from_dict({a: p for a, p in x.powers if a != "s"}) + GROWTH * (x.get("s") * t)


def test_every_public_method_is_a_read_or_a_build():
    """The classes' own and generated methods: each is a read checked below or builds a value (`Var` holds names)."""
    assert all(f.type == "str" for f in fields(Var))
    for cls in (Mono, Envelope, Affine, Var):
        assert _public(cls) <= CLASS_READS.keys() | BUILDS, cls


@pytest.mark.parametrize("cls, read", [(c, r) for c in OPERANDS for r in sorted(_public(c) - BUILDS)])
def test_a_read_of_a_swept_operand_is_refused_or_alike_on_every_slice(cls, read):
    """Every public read (method, property or dunder, generated ones too) of every pair of operands, one carrying the
    swept axis: `NotUniform`, or the answer of each slice t = 0, 1, 2 (hashes cached first, as a container would)."""
    run = CLASS_READS[read]
    for x, y in product(OPERANDS[cls], repeat=2):
        run(x, y)
        with swept(["s"]):
            try:
                answer = run(x, y)
            except NotUniform:
                continue
        assert all(answer == run(_slice(x, t), _slice(y, t)) for t in range(3)), (x, y)


def _swept_rounds(monkeypatch, step):
    """`solve._sweep` on the multi-stream graph with no stream changes and each round's deviations ``step`` of the
    last (a dict by flow tensor; the parts (ONE, the deviation)): (the context it returns, the plain rounds' starts).
    A seam standing in for the rounds' stream solve (`solve._sweep_changes`) and deviation solve
    (`solve._trained_deviations`), each context attesting its map."""
    starts = []

    def context(deviations):
        return SweepContext(issues=[], regimes=(), deviations=deviations, certified_map=True)

    def round_changes(graph, scales, assumptions, factors, injected, deviations, *rest):
        starts.append(deviations)
        return context(deviations), {}, {}, {}

    def deviations(graph, flows, fwd, change, scales, ctx, previous=None):
        found = step(ctx.deviations)
        ctx.deviation_parts = {k: (ONE, v) for k, v in found.items()}
        return found
    monkeypatch.setattr(solve, "_sweep_changes", round_changes)
    monkeypatch.setattr(solve, "_trained_deviations", deviations)
    return solve._sweep(conformance_graph(), {}, Assumptions(), {}, weak=(set(), set()))[0], starts


def _each(grow):
    """The rounds' step growing every deviation by ``grow`` of it (ONE where none yet)."""
    return lambda deviations: {k: grow(ONE if v is None else v) for k, v in deviations.items()}


def test_deviations_growing_to_a_cap_settle_at_it_by_the_solve_of_the_round(monkeypatch):
    """Deviations growing by n a round up to n^10 are not reached by the counted rounds (10 are needed): the round's
    own map, extracted above the last iterate and monotone, is solved at n^10 exactly (no issue). The first round
    reaches new leaves, so it resets the count; the solve runs the round twice more (on free axes, then at the
    solution)."""
    ctx, starts = _swept_rounds(monkeypatch, _each(lambda v: mono_min([v + GROWTH, CAP])))
    assert ctx.settled and ctx.issues == []
    assert set(ctx.deviations.values()) == {CAP}
    assert len(starts) == solve.SOLVE_AFTER + 3


def test_deviations_growing_forever_are_derived_to_diverge_in_one_reason(monkeypatch):
    """Deviations growing by n a round have no least fixed point: after the counted rounds the solve of the round
    derives that (`fixpoint.Diverges`), the one unsettled reason."""
    ctx, starts = _swept_rounds(monkeypatch, _each(lambda v: v + GROWTH))
    assert len(ctx.unsettled) == 1 and not ctx.settled
    assert ctx.unsettled[0].startswith("copy deviations' rounds with the streams diverge (derived): ")
    assert "; last state: " in ctx.unsettled[0]
    assert len(starts) == solve.SOLVE_AFTER + 2      # the counted rounds, then the round on free axes


def test_deviations_approaching_geometrically_are_solved_at_their_limit(monkeypatch):
    """Each round x -> 1 + x/2 in width exponents (from 0): the round's solve gives the limit 2, which bounds the 200
    plain rounds' iterate from above within 2^-40 (and is it, with the round at it a fixed point: settled)."""
    ctx, _ = _swept_rounds(monkeypatch, _each(lambda v: n(width=1) + v / 2))
    iterate = ONE
    for _ in range(200):
        iterate = n(width=1) + iterate / 2
    assert ctx.settled and ctx.issues == []
    for solved in ctx.deviations.values():
        assert iterate.le(solved) and solved.get("width") - iterate.get("width") < Fraction(1, 2 ** 40)
        assert solved == n(width=2)


def test_deviations_reaching_one_new_leaf_a_round_settle_by_the_rounds_alone(monkeypatch):
    """Key i gets its value (a constant, ONE) one round after key i - 1 has one: a monotone map reaching one new leaf
    a round, each resetting the count, so the rounds settle by themselves (no solve of the round) in one round
    per key still to reach plus the round that finds the fixed point, though that is more than `solve.SOLVE_AFTER`."""
    def staircase(deviations):
        keys = list(deviations)
        return {key: ONE if i == 0 or deviations[keys[i - 1]] is not None else None for i, key in enumerate(keys)}

    def refused(*args):
        raise AssertionError("the solve of the round ran")
    monkeypatch.setattr(solve, "_solved", refused)
    ctx, starts = _swept_rounds(monkeypatch, staircase)
    assert ctx.settled and ctx.issues == [] and ctx.regimes == ()
    assert all(v is not None for v in ctx.deviations.values())
    unreached = sum(v is None for v in starts[0].values())
    assert unreached > solve.SOLVE_AFTER and len(starts) == unreached + 1


def test_a_channel_first_changing_after_the_counted_sweeps_is_swept_on(monkeypatch):
    """Channel i of a stream first carries a change one sweep after channel i - 1 (a monotone map reaching one new leaf
    a sweep, each resetting the count) for more channels than `solve.SOLVE_AFTER`: the changes' sweeps settle by
    themselves in one sweep per channel plus the one that finds the fixed point, the solve (which here refuses) never
    asked. Counting every sweep sent them to it, refused, after `solve.SOLVE_AFTER`."""
    channels = [f"c{i}" for i in range(solve.SOLVE_AFTER + 2)]
    starts = []

    def staircase(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, *rest):
        starts.append(streams)
        live = {c: ONE if i == 0 or streams.get("s", {}).get(channels[i - 1]) is not None else None
                for i, c in enumerate(channels)}
        return SweepContext(issues=[], certified_map=True), {}, {}, {"s": live}

    def refused(*args):
        raise AssertionError("the exact solve ran")
    monkeypatch.setattr(solve, "_pass", staircase)
    monkeypatch.setattr(solve, "_solved", refused)
    ctx, _, _, streams = solve._sweep_changes(conformance_graph(), {}, Assumptions(), {}, None, {}, weak=(set(), set()))
    assert ctx.unsettled == [] and set(streams["s"].values()) == {ONE}
    assert len(starts) == len(channels) + 1 > solve.SOLVE_AFTER


def _restarting_rounds(monkeypatch):
    """`solve._sweep` on rounds with constant streams and one copy part p whose total is the deviation d, in width
    exponents: a(d) = max(-1, min(d + 1, 2d + 1, 29 - 6d), min(3d - 20, 10)) and a copy sweep
    p -> max(-1, min(p + 1, a(d)), min(p + d - 4, 2p - 4, 10)). A round solves p from exact copies (-1) by the shipped
    `solve.least_swept`; with ``previous`` parts it is one sweep from them (`copies.deviation_pass`'s contract), and
    a stream pass keeps the streams: one sweep of both is then the joint map an earlier `_sweep` solved (and read
    n^10 off). Returns the context and each round's deviation."""
    w, seen = n(width=1), []

    def context(deviations):
        return SweepContext(issues=[], regimes=(), deviations=deviations, certified_map=True)

    def copy_sweep(p, d):
        a = mono_max([-w, mono_min([d + w, d * 2 + w, w * 29 - d * 6]), mono_min([d * 3 - w * 20, w * 10])])
        return mono_max([-w, mono_min([p + w, a]), mono_min([p + d - w * 4, p * 2 - w * 4, w * 10])])

    def deviations(graph, flows, fwd, change, scales, ctx, previous=None):
        d = next((v for v in ctx.deviations.values() if v is not None), ONE)
        if previous is None:
            _, state, why = solve.least_swept(lambda state, checking: (context(None), {"p": copy_sweep(state["p"], d)}),
                                              {"p": -w})
            assert why is None
            p = state["p"]
        else:
            p = copy_sweep(next(iter(previous.values()))[1], d)
        seen.append(p)
        ctx.deviation_parts = dict.fromkeys(ctx.deviations, (ONE, p))
        return dict.fromkeys(ctx.deviations, p)
    monkeypatch.setattr(solve, "_sweep_changes", lambda g, s, a, f, i, deviations, *rest: (context(deviations), {}, {},
                                                                                           {}))
    monkeypatch.setattr(solve, "_pass", lambda g, s, a, f, i, deviations, forward, like, streams, *rest: (
        context(deviations), {}, {}, streams))
    monkeypatch.setattr(solve, "_trained_deviations", deviations)
    return solve._sweep(conformance_graph(), {}, Assumptions(), {}, weak=(set(), set()))[0], seen


def test_rounds_whose_copy_part_restarts_below_the_iterate_are_refused_not_read_at_a_higher_fixed_point(monkeypatch):
    """`_restarting_rounds`: the rounds go 1, 2, 3, 4, 5 and would fall to -1 (at d = 5 the part, restarted from exact
    copies, stays at -1). One sweep of the streams and the part from (5, 5) is monotone and climbs to (10, 10), a
    fixed point of the rounds too, but not their limit. The round's own map is what is solved: its copy solve needs an
    exact solve on free axes, so it is not extractable and the rounds are refused; n^10 is never read."""
    ctx, seen = _restarting_rounds(monkeypatch)
    assert seen[:5] == [n(width=k) for k in range(1, 6)]
    (why,) = ctx.unsettled
    assert ctx.unreached[why] == solve.REFUSED and "not extractable" in why
    assert n(width=10) not in ctx.deviations.values()


def test_a_divergence_at_copy_deviations_read_at_a_bound_is_refused_not_derived(monkeypatch):
    """The stream sweep x -> max(1, x d / n) settles at 1 while the deviation d stays at exact copies (the exact
    rounds). Inside `fixpoint.bounded` the first round's deviations are read at a bound (planted: n^2), where the next
    round's streams diverge: the bound's divergence, refused by the shipped stream solve, not derived."""
    def stream_pass(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, *rest):
        d = next((v for v in deviations.values() if v is not None), ONE)
        x = streams["s"]["c"] if streams else ONE
        ctx = SweepContext(issues=[], regimes=(), deviations=deviations, certified_map=True)
        return ctx, {}, {}, {"s": {"c": mono_max([ONE, x + d - n(width=1)])}}

    def read(graph, flows, fwd, change, scales, ctx, previous=None):
        ctx.deviation_parts = {}
        if fixpoint.bounds() == []:
            fixpoint.bounds().append("copy deviations read at a planted pre-fixed point")
            return dict.fromkeys(ctx.deviations, n(width=2))
        return dict.fromkeys(ctx.deviations, ONE)
    monkeypatch.setattr(solve, "_pass", stream_pass)
    monkeypatch.setattr(solve, "_trained_deviations", read)
    with fixpoint.bounded():
        ctx = solve._sweep(conformance_graph(), {}, Assumptions(), {}, weak=(set(), set()))[0]
    (why,) = ctx.unsettled
    assert ctx.unreached[why] == solve.REFUSED and "read at a bound" in why and "(derived)" not in why
    ctx, _, _, streams = solve._sweep(conformance_graph(), {}, Assumptions(), {}, weak=(set(), set()))
    assert ctx.settled and streams == {"s": {"c": ONE}}


def test_rounds_leaving_the_states_above_the_iterate_are_refused_not_solved_on_them(monkeypatch):
    """Rounds x -> min(x + 1, 10, 7 + 3y), y -> min(1, max(6 - x, x - 8, 0)) from (0, 1), in width exponents (x the
    first deviation, y the others): (5, 1) when the solve is asked, then (6, 1), (7, 0), (7, 0). Read with y held at
    or above its iterate 1 the map is x -> min(x + 1, 10), monotone, with (10, 1) a fixed point of the rounds too; but
    y's round of a state between the iterate and (10, 1) falls below it, so the rounds leave those states: refused."""
    w = n(width=1)

    def step(deviations):
        first = next(iter(deviations))
        x = ONE if deviations[first] is None else deviations[first]
        y = next((v for key, v in deviations.items() if key != first and v is not None), w)
        after = {"x": mono_min([x + w, w * 10, w * 7 + y * 3]),
                 "y": mono_min([w, mono_max([w * 6 - x, x - w * 8, ONE])])}
        return {key: after["x" if key == first else "y"] for key in deviations}
    plain = {"x": None, "y": None}
    for _ in range(12):
        plain = step(plain)
    assert plain == {"x": w * 7, "y": ONE}      # the plain rounds' limit
    ctx, _ = _swept_rounds(monkeypatch, step)
    (why,) = ctx.unsettled
    assert ctx.unreached[why] == solve.REFUSED and solve.FALLS in why
    assert w * 10 not in ctx.deviations.values()


def _two(step_x, step_y, y0):
    """`_swept_rounds`' step for two deviations in width exponents: x (the first, from 1) by ``step_x(x, y)`` and y
    (the others, from ``y0``) by ``step_y(x, y)``."""
    def step(deviations):
        first = next(iter(deviations))
        x = ONE if deviations[first] is None else deviations[first]
        y = next((v for key, v in deviations.items() if key != first and v is not None), y0)
        return {key: step_x(x, y) if key == first else step_y(x, y) for key in deviations}
    return step


def test_a_divergence_of_the_solved_system_is_not_derived_where_the_rounds_fall(monkeypatch):
    """Rounds x -> x y, y -> min(n, max(n^8 / x, 1)) from (1, n): asked at (n^5, n), they go on to (n^8, n), (n^9, 1)
    and stay. With y held at or above its iterate the system x -> x n diverges, but y's round falls below the iterate
    above it, so that is not the rounds' outcome: refused, no divergence derived."""
    w = n(width=1)
    step = _two(lambda x, y: x + y, lambda x, y: mono_min([w, mono_max([w * 8 - x, ONE])]), w)
    plain = {"x": None, "y": None}
    for _ in range(12):
        plain = step(plain)
    assert plain == {"x": w * 9, "y": ONE}
    ctx, _ = _swept_rounds(monkeypatch, step)
    (why,) = ctx.unsettled
    assert ctx.unreached[why] == solve.REFUSED and f"{solve.FALLS}; the system's outcome is not the orbit's" in why


def test_rounds_falling_only_past_their_solution_are_solved(monkeypatch):
    """Rounds x -> min(x n, n^10), y -> min(n, max(n^12 / x, 1)) from (1, n): y falls only where x passes n^11, past
    the solution (n^10, n), so the rounds stay above the iterate up to it: solved there, the plain rounds' limit."""
    w = n(width=1)
    step = _two(lambda x, y: mono_min([x + w, w * 10]), lambda x, y: mono_min([w, mono_max([w * 12 - x, ONE])]), w)
    plain = {"x": None, "y": None}
    for _ in range(12):
        plain = step(plain)
    ctx, _ = _swept_rounds(monkeypatch, step)
    assert ctx.settled and set(ctx.deviations.values()) == set(plain.values()) == {w * 10, w}


def test_a_fall_between_the_orbits_points_is_refused_without_calling_it_reached(monkeypatch):
    """Rounds x -> min(x n, n^10), y -> min(n, max(x^2 / n^13, n^13 / x^2)) from (1, n): every round has x a whole
    power of n and y = n, the limit (n^10, n). Between the iterate and the solution y's round dips at x = n^6.5, which
    no round visits; the solve covers every state there, so it refuses, saying so (not that the dip is reached)."""
    w = n(width=1)
    step = _two(lambda x, y: mono_min([x + w, w * 10]),
                lambda x, y: mono_min([w, mono_max([x * 2 - w * 13, w * 13 - x * 2])]), w)
    plain = {"x": None, "y": None}
    for _ in range(12):
        plain = step(plain)
    assert plain == {"x": w * 10, "y": w}
    ctx, _ = _swept_rounds(monkeypatch, step)
    (why,) = ctx.unsettled
    assert ctx.unreached[why] == solve.REFUSED and solve.FALLS in why and "reach" not in solve.FALLS


@pytest.mark.parametrize("kind", ["rising", "humped", "falling"])
def test_a_reading_falling_in_the_state_is_not_read_at_the_states_bound(monkeypatch, kind):
    """The stream sweep x -> max(1, min(x w / d, w^10)) jumps (w^10 where w > d, 1 elsewhere); inside
    `fixpoint.bounded` it is read at its threshold w^10, above the limit where w <= d. A reading at most its value
    there on every state up to it (`_reading`'s rising and humped ones) is bounded by it; one falling with x
    (w^10 / x, which is w^10 at the limit where w = d) is not: refused, the bound unread."""
    def stream_pass(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, *rest):
        x = streams["s"]["c"] if streams else ONE
        ctx = SweepContext(issues=[], regimes=(), deviations=deviations, certified_map=True)
        after = mono_max([ONE, mono_min([x + n(width=1, depth=-1), n(width=10)])])
        return ctx, {"z": _reading(kind, x, n(width=10))}, {}, {"s": {"c": after}}
    monkeypatch.setattr(solve, "_pass", stream_pass)
    with fixpoint.bounded() as raised:
        ctx, fwd, _, _ = solve._sweep_changes(conformance_graph(), {}, Assumptions(), {}, None, {},
                                              weak=(set(), set()))
    if kind == "falling":
        (why,) = ctx.unsettled
        assert ctx.unreached[why] == solve.REFUSED and solve.READS_FALL in why and raised == []
    else:
        assert ctx.settled and fwd == {"z": _reading(kind, n(width=10), n(width=10))} and len(raised) == 1


def _reading(kind: str, x, top):
    """A reading of the state x in width exponents: "rising" (x); "falling" (``top`` / x); "humped",
    max(min(x, n^3 / x), min(x^2 / n, n^2)), which rises (slopes 1, then 2) and stays at n^2 though one of its
    pieces falls."""
    w = n(width=1)
    return {"rising": x, "falling": top - x,
            "humped": mono_max([mono_min([x, w * 3 - x]), mono_min([x * 2 - w, w * 2])])}[kind]


@pytest.mark.parametrize("kind", ["rising", "humped", "falling"])
def test_a_reading_falling_in_the_state_is_not_read_at_a_ceiling(monkeypatch, kind):
    """The stream sweep x -> max(x, w + x/2) (limit 2w), its exact solve refused (planted), inside `fixpoint.bounded`
    with the ceiling 3w, a pre-fixed point: a reading at most its value there on every state up to it (`_reading`'s
    rising and humped ones) is read there as a bound; one falling with x (w at the limit, 1 at the ceiling) is not:
    unsettled, no bound recorded."""
    w = n(width=1)

    def stream_pass(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, *rest):
        x = streams["s"]["c"] if streams else ONE
        ctx = SweepContext(issues=[], regimes=(), deviations=deviations, certified_map=True)
        return ctx, {"z": _reading(kind, x, w * 3)}, {}, {"s": {"c": mono_max([x, w + x / 2])}}
    monkeypatch.setattr(solve, "_pass", stream_pass)
    monkeypatch.setattr(solve, "_solved", lambda *args: fixpoint.Unsolved("planted"))
    with fixpoint.bounded() as raised:
        ctx, fwd, _, _ = solve._sweep_changes(conformance_graph(), {}, Assumptions(), {}, None, {},
                                              weak=(set(), set()), ceiling={"s": {"c": w * 3}})
    if kind == "falling":
        assert not ctx.settled and raised == []
    else:
        assert ctx.settled and fwd == {"z": _reading(kind, w * 3, w * 3)} and len(raised) == 1


def test_a_bound_read_by_the_solve_of_the_round_is_refused(monkeypatch):
    """Rounds x -> max(1, min(x + w - d, 10 w)) from exact copies: the limit is 10 w where w > d and 1 elsewhere, a
    jump (derived). Inside `fixpoint.bounded` the solve reads the group at its threshold 10 w, above the limit where
    w <= d: no bound of the rounds' limit is established, so it is refused, not returned settled."""
    grow = _each(lambda v: mono_max([ONE, mono_min([v + n(width=1, depth=-1), n(width=10)])]))
    ctx, _ = _swept_rounds(monkeypatch, grow)
    (why,) = ctx.unsettled
    assert ctx.unreached[why] == solve.JUMPS
    with fixpoint.bounded():
        ctx, _ = _swept_rounds(monkeypatch, grow)
    (why,) = ctx.unsettled
    assert ctx.unreached[why] == solve.REFUSED and "a round or their solve read a bound" in why
    assert fixpoint.bounds() is None


def test_rounds_settling_after_a_bound_read_are_refused_not_read_as_a_bound(monkeypatch):
    """Rounds by the table 0 -> 3 -> 3 and 4 -> 1 -> 1 (width exponents; not monotone) settle at n^3. Inside
    `fixpoint.bounded` the first round is read at a bound (planted: n^4 >= n^3), from which they settle at n, below
    the limit: no bound of it, so refused (rounds read at a bound bound their limit only if they keep the order)."""
    table = {0: 3, 3: 3, 4: 1, 1: 1}

    def step(deviations):
        if fixpoint.bounds() == []:
            fixpoint.bounds().append("a round read at a planted pre-fixed point")
            return dict.fromkeys(deviations, n(width=4))
        return {key: n(width=table[(ONE if v is None else v).get("width")]) for key, v in deviations.items()}
    ctx, _ = _swept_rounds(monkeypatch, step)
    assert ctx.settled and set(ctx.deviations.values()) == {n(width=3)}
    with fixpoint.bounded():
        ctx, _ = _swept_rounds(monkeypatch, step)
    (why,) = ctx.unsettled
    assert ctx.unreached[why] == solve.REFUSED and "read at a bound" in why


class _OneCopyRound(solve._Sweeps):
    """`solve._Sweeps` ending `solve._sweep`'s rounds (its states are by (tensor, copy axis)) after one."""

    def more(self) -> bool:
        return not getattr(self, "cut", False) and super().more()

    def count(self, state: dict) -> None:
        super().count(state)
        self.cut = any(isinstance(key, tuple) for key in state)


def test_real_copy_rounds_cut_to_the_solve_give_the_rounds_own_limit_on_no_premise(monkeypatch):
    """multi_stream (eps 0) under Adam: its copy rounds settle alone. Cut after one round, the solve of the round
    (extracted on shipped rules; it starts at or near the rounds' fixed point, no long rise) decides them: the same
    derivation, stating nothing more (no premise is left to carry to the rules or the onset orders)."""
    def derived():
        return derive_for(multi_stream(eps=0), ADAM, init_independent_of=("depth",))
    def rows(d):
        return {name: (r.sigma, r.mu, r.grad) for name, r in d.params.items()}, d.forward, d.delta
    alone = derived()
    monkeypatch.setattr(solve, "_Sweeps", _OneCopyRound)
    solved = []
    monkeypatch.setattr(solve, "_solved", lambda sweep, *rest, real=solve._solved: solved.append(
        sweep.__qualname__) or real(sweep, *rest))
    cut = derived()
    assert "_sweep.<locals>.rounds" in solved
    assert cut.settled and rows(cut) == rows(alone)
    assert cut.stated == alone.stated and cut.param_stated == alone.param_stated
    assert orders(cut, ADAM).stated == orders(alone, ADAM).stated


def test_a_real_graph_s_streams_are_derived_to_diverge(monkeypatch):
    """SP-style scales (init 1/sqrt(fan_in), O(1) Adam update entries, free multipliers 1) on the reduced DeepSeek-V4.1
    replica along width: its decoder stream's grown change multiplies itself by n a sweep, so the exact solve derives
    divergence (with the encoder's at its least value 0, hence at every value), the same whether the solve comes
    after 1 counted sweep or 8."""
    graph = traced("deepseek_v41", "reduced").graph.along({"width": 1}, axis="width")
    sp = {name: ParamScales(None if p.zero_init else -p.fan_in / 2, ONE) for name, p in graph.params.items()}
    factors = {op.output.name: ONE for op in graph.free_scales}
    reasons = []
    for after in (1, 8):
        monkeypatch.setattr(solve, "SOLVE_AFTER", after)
        d = solve.evaluate(graph, sp, factors=factors, unsettled=True)
        reasons.append(d.unsettled[0].split(" (s: ")[0])      # the floor and iterate follow the sweeps run
    assert reasons[0] == reasons[1]
    assert reasons[0].startswith("residual stream changes diverge (derived): s[dec.stream prop_grown] = "
                                 "s[dec.stream prop_grown] n (after substituting ")
    assert "s[enc.stream prop_grown]) has no finite least solution" in reasons[0]


def test_the_stated_readings_are_those_of_the_returned_sweep(monkeypatch):
    """A contraction of the stream's start changes only once the stream has (its second sweep): cut at one sweep (every
    sweep counted, the solve after it refused), the evaluation returns no change for it and states no reading of one
    (`ACTIVATION_ALIGNMENT`); settled, both."""
    from tensor_engine import derive
    from tensor_engine.assumptions import ACTIVATION_ALIGNMENT
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono())
    g.freeze("embed")
    # a loss reads it: a dead op is not derived (`Graph.reaching`)
    g.loss(g.contract(h, h, d, "score"), CROSS_ENTROPY)
    g.loss(g.linear(g.residual(h, g.linear(h, d, "W"), "res", scale=Mono()), vocab, "head"), CROSS_ENTROPY)
    settled = derive(g)
    assert settled.settled and settled.delta["score"] is not None and ACTIVATION_ALIGNMENT in settled.stated
    monkeypatch.setattr(solve, "SOLVE_AFTER", 1)
    monkeypatch.setattr(solve._Sweeps, "count", count_every_sweep)
    monkeypatch.setattr(solve, "_least_fixed_point", _refused)
    cut = derive(g)
    assert not cut.settled and cut.delta["score"] is None and ACTIVATION_ALIGNMENT not in cut.stated


def test_free_refuses_a_type_test_that_tells_mono_from_envelope_on_a_carrying_scale():
    """Inside `free`, `is_mono` / `is_envelope` of a scale carrying the axis raise; of a scale without it they answer,
    as they do after the block, also after an exception, and in an inner block's enclosing one after it exits."""
    carrying, plain = n(**{":f": 1}) + n(width=1), n(width=1)
    with pytest.raises(ZeroDivisionError), free([":f"]):
        for test in (is_mono, is_envelope):
            with pytest.raises(NotUniform, match="type test"):
                test(carrying)
        assert is_mono(plain) and not is_envelope(plain)
        1 / 0
    assert is_mono(carrying) and not is_envelope(carrying)
    with free([":f"]):
        with free([":g"]):
            pass
        with pytest.raises(NotUniform):
            is_mono(carrying)


def test_another_thread_s_type_tests_answer_as_usual_while_a_free_block_is_open():
    """Each thread's free axes are its own: a thread outside `free` gets ordinary answers."""
    inside, done = threading.Event(), threading.Event()
    answers = []

    def other():
        inside.wait()
        answers.append(is_mono(n(**{":f": 1}) + n(width=1)))
        done.set()

    thread = threading.Thread(target=other)
    thread.start()
    with free([":f"]):
        inside.set()
        assert done.wait(10)
    thread.join()
    assert answers == [True]


def test_a_free_pass_leaves_builtins_isinstance_alone(monkeypatch):
    """While a derivation's free pass runs (`solve._least_fixed_point`), ``builtins.isinstance`` is the builtin: the
    pass's own propagation sees it."""
    seen = []
    propagate = solve._propagate

    def spied(*args):
        seen.append((freed(), builtins.isinstance))
        return propagate(*args)
    monkeypatch.setattr(solve, "_propagate", spied)
    g, scales = routed_stream()
    assumptions = solve.resolve_assumptions(g, Assumptions(propagation=Propagation(), grown_starts=()))
    assert solve.evaluate_resolved(g, scales, assumptions, {"res": n(depth=-1)}).settled
    assert any(axes for axes, _ in seen)
    assert all(found is ISINSTANCE for _, found in seen)


def test_carries_axis_refuses_a_mixed_scale_only_while_its_axis_is_swept():
    """Under `swept`, a scale carrying ":t" in only some monomials raises; all or none answer True / False; outside the
    sweep the mixed case answers True."""
    mixed = Envelope(((n(**{":t": 1}),), (n(width=1),)))
    every = Envelope(((n(**{":t": 1}),), (n(**{":t": 1}) + n(width=1),)))
    with swept([":t"]):
        with pytest.raises(NotUniform):
            carries_axis(mixed, ":t")
        assert carries_axis(every, ":t")
        assert not carries_axis(n(width=1), ":t")
    assert carries_axis(mixed, ":t")


def test_without_axes_drops_the_prefixed_axes():
    """Every axis named with the prefix is zeroed, the others kept."""
    scale = n(**{":t": 2, ":u": 1, "width": 3}) + n(depth=1)
    assert without_axes(scale, ":t") == n(**{":u": 1, "width": 3, "depth": 1})


def _form_reads(source: str) -> set[str]:
    """The reads in ``source`` telling `Mono` from `Envelope` by type: an isinstance / issubclass, ``type(x)`` or
    ``__class__`` comparison naming one of the two (or two types), or a ``match`` class pattern naming one. A name
    imported as one, or bound to classes (a tuple, a union) naming them, names what it binds."""
    tree = ast.parse(source)
    aliases = {"Mono": {"Mono"}, "Envelope": {"Envelope"}}

    def named(node) -> set[str]:
        if isinstance(node, (ast.Name, ast.Attribute)):
            return aliases.get(getattr(node, "id", getattr(node, "attr", None)), set())
        if isinstance(node, ast.Call):      # a value built from a class (``Mono()``) names no class
            return set()
        return set().union(*map(named, ast.iter_child_nodes(node)))

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            aliases |= {a.asname: aliases[a.name] for a in node.names if a.asname and a.name in aliases}
    bindings = [(node.targets[0].id, node.value) for node in ast.walk(tree) if isinstance(node, ast.Assign)
                and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)]
    grown = True
    while grown:        # a binding can name another: until no binding adds a class
        grown = False
        for name, value in bindings:
            if not (classes := named(value)) <= aliases.get(name, set()):
                aliases[name] = aliases.get(name, set()) | classes
                grown = True

    def type_read(node) -> bool:
        return (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "type"
                or isinstance(node, ast.Attribute) and node.attr == "__class__")

    def classes(pattern) -> set[str]:
        return named(pattern.cls) if isinstance(pattern, ast.MatchClass) else set()
    both = {id(c) for node in ast.walk(tree) if isinstance(node, ast.MatchOr)
            and len(set().union(*map(classes, node.patterns))) == 2 for c in node.patterns}
    found = set()
    for node in ast.walk(tree):
        test = isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None))
        if test in ("isinstance", "issubclass"):
            reads = len(node.args) < 2 or len(named(node.args[1])) == 1
        elif isinstance(node, ast.Compare) and any(map(type_read, sides := (node.left, *node.comparators))):
            reads = len(named(node)) == 1 or all(map(type_read, sides))
        else:
            reads = isinstance(node, ast.MatchClass) and bool(named(node.cls)) and id(node) not in both
        if reads:
            found.add(ast.unparse(node))
    return found


def test_form_reads_finds_each_way_to_tell_mono_from_envelope():
    """The scan below sees every form; tests naming both classes, or other types, are not reads."""
    reads = ["isinstance(x, Mono)", "isinstance(x, (int, Envelope))", "issubclass(c, Mono)", "type(x) is Mono",
             "type(x) != exponents.Envelope", "x.__class__ is Mono", "type(x) is type(y)", "type(x) in (Mono, int)",
             "builtins.isinstance(x, Mono)", "isinstance(*args)"]
    others = ["isinstance(x, (Mono, Envelope))", "isinstance(x, Scale)", "type(x) in (Mono, Envelope)",
              "type(x) is int", "type(a) is type(b) is int", "isinstance(x, (ONE, int))"]
    for read in reads:
        assert _form_reads(read) == {read}
    assert _form_reads("from .exponents import Mono as M\nisinstance(x, M)") == {"isinstance(x, M)"}
    assert _form_reads("ATOMS = (str, Mono)\nisinstance(x, ATOMS)") == {"isinstance(x, ATOMS)"}
    assert _form_reads("ONE = Envelope\nATOMS = (str, ONE)\nisinstance(x, ATOMS)") == {"isinstance(x, ATOMS)"}
    assert _form_reads("PLAIN = Mono | int\nisinstance(x, PLAIN)") == {"isinstance(x, PLAIN)"}
    assert _form_reads("match x:\n    case Mono():\n        pass") == {"Mono()"}
    assert _form_reads("match x:\n    case Mono() | int():\n        pass") == {"Mono()"}
    assert not _form_reads("\n".join(others + ["ONE = Mono()", "Scale = Union[Mono, Envelope]",
                                                "isinstance(x, Scale)", "match x:", "    case Mono() | Envelope():",
                                                "        pass"]))


def test_the_engine_tells_mono_from_envelope_only_through_the_guarded_test():
    """Outside `exponents` (whose arithmetic answers by representation on every slice), no module of the engine reads
    a scale's type but by `is_mono` / `is_envelope`, which refuse it on a `free` axis: a free pass runs through any of
    them."""
    root = Path(solve.__file__).parent
    found = {(path.relative_to(root).as_posix(), read) for path in sorted(root.rglob("*.py"))
             if path != root / "exponents.py" for read in _form_reads(path.read_text(encoding="utf-8"))}
    assert not found
