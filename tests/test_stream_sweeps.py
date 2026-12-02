"""`solve.evaluate`'s stream loop: a solved or derived fixed point of the streams depends on no sweep count (a slow
stream solved, a diverging one derived to diverge); the map extraction refuses any branch on a read of the state that
can differ between states, so the exact solve never answers against the plain sweeps; copy deviations with the
streams settle by the same solve (`solve._sweep`'s joint one)."""
from tensor_engine.objectives import CROSS_ENTROPY
import ast
import builtins
import contextlib
import threading
from collections import defaultdict
from dataclasses import fields, replace
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Graph, Mono, Propagation, derive_for, provenance, seeded
from tensor_engine import fixpoint, solve
from tensor_engine.assumptions import GradientScale
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.onset import orders
from tensor_engine.exponents import (ONE, Affine, Envelope, NotUniform, Var, leading, mono_max, mono_min, swept,
                                   sweeping, witness)
from tensor_engine.exponents import carries_axis, free, freed, is_envelope, is_mono, without_axes
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.rules import ParamScales
from tests.frontier_replicas_shared import traced
from tests.sweep_context import SweepContext, count_every_sweep
from tests.test_crossovers import head
from tests.test_seeded import _linear_chain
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


def _swept_rounds(monkeypatch, step, streams=lambda deviations: {}):
    """`solve._sweep` on the multi-stream graph with each round's deviations ``step`` of the last (a dict by flow
    tensor; the parts (ONE, the deviation)) and its streams' changes ``streams`` of the deviations it starts from (the
    joint solve's stream sweep keeps them): (the context it returns, the plain rounds' starts). A seam standing in for
    the propagation passes (`solve._sweep_changes`, `solve._pass`) and the deviation pass (`solve._trained_deviations`)
    that its rounds and joint solve call, each context attesting its map."""
    starts = []

    def context(deviations):
        return SweepContext(issues=[], regimes=(), deviations=deviations, certified_map=True)

    def round_changes(graph, scales, assumptions, factors, injected, deviations, *rest):
        starts.append(deviations)
        return context(deviations), {}, {}, streams(deviations)

    def joint_pass(graph, scales, assumptions, factors, injected, deviations, forward, like, streams, *rest):
        return context(deviations), {}, {}, streams

    def deviations(graph, flows, fwd, change, scales, ctx, previous=None):
        found = step(ctx.deviations)
        ctx.deviation_parts = {k: (ONE, v) for k, v in found.items()}
        return found
    monkeypatch.setattr(solve, "_sweep_changes", round_changes)
    monkeypatch.setattr(solve, "_pass", joint_pass)
    monkeypatch.setattr(solve, "_trained_deviations", deviations)
    return solve._sweep(conformance_graph(), {}, Assumptions(), {}, weak=(set(), set()))[0], starts


def _each(grow):
    """The rounds' step growing every deviation by ``grow`` of it (ONE where none yet)."""
    return lambda deviations: {k: grow(ONE if v is None else v) for k, v in deviations.items()}


def test_deviations_growing_to_a_cap_settle_at_it_by_the_joint_solve(monkeypatch):
    """Deviations growing by n a round up to n^10 are not reached by the counted rounds (10 are needed): the joint
    solve settles them at n^10 exactly and the settled context states the premise of the joint solve
    (`solve.JOINT_ROUNDS`, among its regimes, which `solve._resolved` puts in `Derivation.stated`; no issue: a
    reader of the state is not refused). The first round reaches new leaves, so it resets the count."""
    ctx, starts = _swept_rounds(monkeypatch, _each(lambda v: mono_min([v + GROWTH, CAP])))
    assert ctx.settled and ctx.issues == [] and ctx.regimes == (solve.JOINT_ROUNDS,)
    assert set(ctx.deviations.values()) == {CAP}
    assert len(starts) == solve.SOLVE_AFTER + 2


def test_deviations_growing_forever_are_derived_to_diverge_in_one_reason(monkeypatch):
    """Deviations growing by n a round have no least fixed point: after the counted rounds the joint solve derives
    that (`fixpoint.Diverges`), the one unsettled reason."""
    ctx, starts = _swept_rounds(monkeypatch, _each(lambda v: v + GROWTH))
    assert len(ctx.unsettled) == 1 and not ctx.settled
    assert ctx.unsettled[0].startswith("copy deviations with the streams' changes diverge (derived): ")
    assert "; last state: " in ctx.unsettled[0]
    assert len(starts) == solve.SOLVE_AFTER + 1


def test_deviations_approaching_geometrically_are_solved_at_their_limit(monkeypatch):
    """Each round x -> 1 + x/2 in width exponents (from 0): the joint solve gives the limit 2, which bounds the 200
    plain rounds' iterate from above within 2^-40 (and is it, with the round at it a fixed point: settled)."""
    ctx, _ = _swept_rounds(monkeypatch, _each(lambda v: n(width=1) + v / 2))
    iterate = ONE
    for _ in range(200):
        iterate = n(width=1) + iterate / 2
    assert ctx.settled and ctx.issues == [] and ctx.regimes == (solve.JOINT_ROUNDS,)
    for solved in ctx.deviations.values():
        assert iterate.le(solved) and solved.get("width") - iterate.get("width") < Fraction(1, 2 ** 40)
        assert solved == n(width=2)


def test_deviations_reaching_one_new_leaf_a_round_settle_by_the_rounds_alone(monkeypatch):
    """Key i gets its value (a constant, ONE) one round after key i - 1 has one: a monotone map reaching one new leaf
    a round, each resetting the count, so the rounds settle by themselves (no joint solve, no premise) in one round
    per key still to reach plus the round that finds the fixed point, though that is more than `solve.SOLVE_AFTER`."""
    def staircase(deviations):
        keys = list(deviations)
        return {key: ONE if i == 0 or deviations[keys[i - 1]] is not None else None for i, key in enumerate(keys)}

    def refused(*args):
        raise AssertionError("the joint solve ran")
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


def _dipping(deviations):
    """Key 0 grows by n a round up to n^10, every other key alike but key 1, max(n, n^2 / key 0): n^2 from exact
    copies, then n for good, a fall the rounds observe (above their last iterate the map is monotone)."""
    keys = list(deviations)
    first = ONE if deviations[keys[0]] is None else deviations[keys[0]]
    grown = mono_min([first + GROWTH, CAP])
    return {key: mono_max([n(width=1), n(width=2) - first]) if i == 1 else grown for i, key in enumerate(keys)}


def test_copy_rounds_that_fall_are_refused_not_solved(monkeypatch):
    """`solve.JOINT_ROUNDS`' falsifier: a round lowering the one before it shows the rounds are not the rising chain
    the joint solve's reading rests on: refused naming the fall (`solve._unrisen`), no joint solve read."""
    ctx, _ = _swept_rounds(monkeypatch, _dipping)
    (reason,) = ctx.unsettled
    assert reason.startswith("copy round 2 lowers the state of the one before it") and "monotone copy rounds" in reason
    assert ctx.regimes == ()


def _first_value(deviations):
    """A round's streams' change: the first deviation with a value (they rise alike), else ONE."""
    return {"s": {"c": next((v for v in deviations.values() if v is not None), ONE)}}


def test_a_joint_solution_whose_round_moves_its_streams_is_refused(monkeypatch):
    """The rounds' streams follow their deviations, the joint solve's stream sweep keeps them: its solution's
    deviations (n^10) are a round's, its streams (the last iterate's) are not, so it is no fixed point of the rounds:
    refused, nothing stated."""
    ctx, _ = _swept_rounds(monkeypatch, _each(lambda v: mono_min([v + GROWTH, CAP])), _first_value)
    (reason,) = ctx.unsettled
    assert reason.startswith("a copy round at the rounds' joint solution ") and "monotone copy rounds" in reason
    assert ctx.regimes == ()


def test_a_joint_solution_below_the_rounds_is_refused(monkeypatch):
    """A joint solve returning deviations below the rounds' last iterate (planted: exact copies) is refused."""
    real = solve._solved

    def lowered(sweep, state, first=None):
        least, results, bounded = real(sweep, state, first)
        exact = {name: dict.fromkeys(by, ONE) for name, by in least["deviations"].items()}
        return {**least, "deviations": exact}, results, bounded
    monkeypatch.setattr(solve, "_solved", lowered)
    ctx, _ = _swept_rounds(monkeypatch, _each(lambda v: mono_min([v + GROWTH, CAP])))
    (reason,) = ctx.unsettled
    assert reason.startswith("the copy rounds' joint solution ") and "is not above their last iterate" in reason


def test_a_round_read_at_a_bound_makes_the_joint_solution_a_recorded_bound(monkeypatch):
    """Inside `fixpoint.bounded` the first round's streams are read at a bound (as `solve._sweep_changes` reads them
    at its ceiling): the joint solve is seeded by no round's iterate, so its solution is recorded an upper bound
    beside the round's; outside `fixpoint.bounded` no round reads one and nothing is recorded."""
    def streams(deviations):
        if fixpoint.bounds() == []:
            fixpoint.bounds().append("a round's streams read at a planted pre-fixed point")
        return {}
    step = _each(lambda v: mono_min([v + GROWTH, CAP]))
    with fixpoint.bounded() as raised:
        ctx, _ = _swept_rounds(monkeypatch, step, streams)
    assert ctx.settled and ctx.regimes == (solve.JOINT_ROUNDS,)
    assert len(raised) == 2 and raised[0] == "a round's streams read at a planted pre-fixed point"
    assert raised[1].startswith("copy deviations read at their rounds' joint solution ") and "pre-fixed" in raised[1]
    ctx, _ = _swept_rounds(monkeypatch, step, streams)
    assert ctx.settled and ctx.regimes == (solve.JOINT_ROUNDS,) and fixpoint.bounds() is None


def test_a_divergence_above_a_round_read_at_a_bound_is_refused_not_derived(monkeypatch):
    """The rounds d -> max(1, 2d - n) settle at exact copies. Inside `fixpoint.bounded` the first round is read at a
    bound (planted: n^2), above which the joint solve diverges: the bound's divergence, refused, `JOINT_ROUNDS`
    unstated. Outside nothing is a bound and the rounds settle."""
    def step(deviations):
        if fixpoint.bounds() == []:
            fixpoint.bounds().append("a round read at a planted pre-fixed point")
            return dict.fromkeys(deviations, n(width=2))
        return {key: mono_max([ONE, (ONE if v is None else v) * 2 - n(width=1)]) for key, v in deviations.items()}
    with fixpoint.bounded():
        ctx, _ = _swept_rounds(monkeypatch, step)
    (why,) = ctx.unsettled
    assert ctx.unreached[why] == solve.REFUSED and "above a round read at a bound" in why and ctx.regimes == ()
    ctx, _ = _swept_rounds(monkeypatch, step)
    assert ctx.settled and ctx.regimes == ()


@pytest.mark.parametrize("bounded", [False, True])
def test_a_round_below_the_joint_solution_is_a_bound_only_inside_bounded(monkeypatch, bounded):
    """The round at the joint solution returns streams below it (n^1 during the rounds, which the joint solve keeps;
    1 at n^10): a pre-fixed point of the rounds, an upper bound of their limit, read only inside `fixpoint.bounded`
    (recorded there); an exact reader refuses it."""
    def streams(deviations):
        return {"s": {"c": ONE if CAP in deviations.values() else n(width=1)}}
    step = _each(lambda v: mono_min([v + GROWTH, CAP]))
    with fixpoint.bounded() if bounded else contextlib.nullcontext() as raised:
        ctx, _ = _swept_rounds(monkeypatch, step, streams)
    if bounded:
        assert ctx.settled and ctx.regimes == (solve.JOINT_ROUNDS,)
        (note,) = raised
        assert note.startswith("copy deviations read at their rounds' joint solution ")
    else:
        (reason,) = ctx.unsettled
        assert reason.startswith("a copy round at the rounds' joint solution ") and ", not it: " in reason


class _OneRound(solve._Sweeps):
    """`solve._Sweeps` ending its loop after one sweep: `solve._sweep`'s rounds go to the joint solve (and every other
    counted loop to its solve)."""

    def __init__(self, state):
        super().__init__(state)
        self.ran = False

    def more(self) -> bool:
        return not self.ran

    def count(self, state):
        super().count(state)
        self.ran = True


def _joint_readings(monkeypatch, cut: bool):
    """multi_stream (eps 0) under Adam, its rounds cut after one (`_OneRound`) if ``cut``: (its derivation's
    statements, its parameters', its built parts', a training state's (`solve.state`), its onset orders')."""
    if cut:
        monkeypatch.setattr(solve, "_Sweeps", _OneRound)
    d = derive_for(multi_stream(eps=0), ADAM, init_independent_of=("depth",))
    assert d.settled
    training = solve.state(d, d.scales, replace(d.assumptions, gradient_scale=GradientScale.TRAINING))
    return (d.stated, [s for stated in d.param_stated.values() for s in stated],
            [s for part in provenance.built_parts(d) for s in part.stated], training[4], orders(d, ADAM).stated)


def test_the_joint_premise_follows_every_value_read_off_a_joint_solve(monkeypatch):
    """On shipped rules, multi_stream's copy rounds cut after one go to the joint solve, which settles them: the premise
    reaches the derivation, the parameters resting on its built shares, its built parts, a training state and the onset
    orders read off it. Uncut, its rounds settle alone and none states it."""
    assert not any(solve.JOINT_ROUNDS in found for found in _joint_readings(monkeypatch, False))
    assert all(solve.JOINT_ROUNDS in found for found in _joint_readings(monkeypatch, True))


def _premised(monkeypatch):
    """Every `solve._sweep`'s context states `solve.JOINT_ROUNDS`, as one whose rounds the joint solve settled does."""
    real = solve._sweep

    def sweep(*args, **kwargs):
        ctx, *rest = real(*args, **kwargs)
        ctx.regimes = (*ctx.regimes, solve.JOINT_ROUNDS)
        return ctx, *rest
    monkeypatch.setattr(solve, "_sweep", sweep)


def test_the_pair_escape_and_the_crossover_probes_carry_the_joint_premise(monkeypatch):
    """Read off sweeps resting on the premise (`_premised`, after deriving), a pair's escape states it and its bare
    coupling exponent, which cannot, refuses; the crossover probes state it on the derivation. Without it neither."""
    chain, crossed = derive_for(_linear_chain(), SGD), derive_for(head(), ADAM)
    assert solve.JOINT_ROUNDS not in seeded.escape_scaling(chain, SGD, "W_1", "W_2").stated
    assert seeded.coupling(chain, SGD, "W_1", "W_2") == Mono()
    plain = derive_for(head(), ADAM)
    assert plain.crossover_reach("width") and solve.JOINT_ROUNDS not in plain.stated
    _premised(monkeypatch)
    assert solve.JOINT_ROUNDS in seeded.escape_scaling(chain, SGD, "W_1", "W_2").stated
    with pytest.raises(DerivationError, match="rests on monotone copy rounds"):
        seeded.coupling(chain, SGD, "W_1", "W_2")
    assert solve.JOINT_ROUNDS not in crossed.stated
    assert crossed.crossover_reach("width") and solve.JOINT_ROUNDS in crossed.stated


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
