"""`solve.evaluate`'s stream loop: a slowly converging stream is reported as unconverged, not as divergent; a growth
proved constant (`solve._constant_growth`) is reported and extrapolated to the cap exactly."""
import ast
import builtins
import threading
from collections import defaultdict
from dataclasses import fields
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from tensor_engine import Assumptions, Graph, Mono, Propagation
from tensor_engine import solve
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import (ONE, Affine, Envelope, NotUniform, Var, leading, mono_max, mono_min,
                                   same_on_axes, swept, sweeping, witness)
from tensor_engine.exponents import carries_axis, free, freed, is_envelope, is_mono, without_axes
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.rules import Channel, ParamScales
from tests.frontier_replicas_shared import traced
from tests.sweep_context import SweepContext
from tests.test_stream_fixed_point import routed_stream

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
    # its fixed eps outgrows the input
    assert d.eps_crossovers() == {("ln", "width")}
    assert d.delta["stream"] == n(width="-1/8")


def test_a_slow_stream_is_reported_unconverged_not_divergent(monkeypatch):
    """Below the sweeps it needs, evaluate reports no fixed point within the cap, not divergence."""
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 20)
    g, scales = slow_stream()
    d = solve.evaluate(g, scales, WHOLE_CHANGE_BUILT, unsettled=True)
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
    """The streams each `_pass` returns, but `solve._least_fixed_point`'s swept one."""
    states = []
    sweep = solve._pass

    def recorded(*args, **kwargs):
        result = sweep(*args, **kwargs)
        if not sweeping():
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
    proved = solve.evaluate(*diverging_stream(), WHOLE_CHANGE_BUILT, unsettled=True)
    growth = next(found for _, found in tries if found is not None)
    assert growth == {("stream", Channel.PROP): n(width="1/2"), ("stream", Channel.PROP_GROWN): n(width="1/2")}
    monkeypatch.setattr(solve, "_constant_growth", lambda step, before, after: None)
    states = _sweeps(monkeypatch)
    capped = solve.evaluate(*diverging_stream(), WHOLE_CHANGE_BUILT, unsettled=True)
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
    solve.evaluate(*diverging_stream(), WHOLE_CHANGE_BUILT, unsettled=True)
    proved = len(states)
    monkeypatch.setattr(solve, "_constant_growth", lambda step, before, after: None)
    solve.evaluate(*diverging_stream(), WHOLE_CHANGE_BUILT, unsettled=True)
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
    "strictly_below": lambda x: not x.strictly_below(x + GROWTH),   # equal along the swept axis: False on every ray
    # s below 2s on every ray, but not at t = 0 (both 1): the state never grows
    "strictly_below_scaled": lambda x: (x - BELOW_ONE).strictly_below((x - BELOW_ONE) * 2),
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
    except DerivationError:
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
        return SweepContext(unsettled=[], issues=[], deviations=deviations), {}, {}, {}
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
    assert proved.unsettled == [reported] and capped.unsettled == [unconverged]
    assert reported.startswith("copy deviations diverge: from round 2 on, each round multiplies ")
    assert "by n" in reported
    assert reported.split("state after the 200-round cap: ")[1] == unconverged.split("last state: ")[1]
    assert len(early) <= 4 < solve.MAX_STREAM_ITERATIONS == len(starts)


def test_a_real_graphs_jumps_change_only_their_issues(monkeypatch):
    """SP-style scales (init 1/sqrt(fan_in), O(1) Adam update entries, free multipliers 1) on the reduced DeepSeek-V4.1
    replica along width diverge: its streams' grown changes grow by n a sweep and its copy deviations by n a round,
    both proved. The early stops leave every field of the derivation the capped run's but the issues naming the
    growths (and `unsettled`, which holds those issues)."""
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 8)
    graph = traced("deepseek_v41", "reduced").graph.along({"width": 1}, axis="width")
    sp = {name: ParamScales(None if p.zero_init else -p.fan_in / 2, ONE) for name, p in graph.params.items()}
    factors = {op.output.name: ONE for op in graph.free_scales}
    tries = _tried(monkeypatch)
    proved = solve.evaluate(graph, sp, factors=factors, unsettled=True)
    found = [set(growth) for _, growth in tries if growth is not None]
    assert {("enc.stream", Channel.PROP_GROWN), ("dec.stream", Channel.PROP_GROWN)} in found
    assert any(isinstance(key[0], tuple) for growth in found for key in growth)     # a round's (tensor, copy axis)
    monkeypatch.setattr(solve, "_constant_growth", lambda step, before, after: None)
    capped = solve.evaluate(graph, sp, factors=factors, unsettled=True)
    assert len(proved.issues) == len(capped.issues)
    differ = [(p.split(": ")[0], c.split(";")[0]) for p, c in zip(proved.issues, capped.issues) if p != c]
    assert differ == [("residual stream changes diverge",
                       "residual stream changes did not reach a fixed point within 8 sweeps"),
                      ("copy deviations diverge", "copy deviations did not reach a fixed point within 8 rounds")]
    for d in (proved, capped):
        assert [i for i in d.issues if i in d.unsettled] == list(d.unsettled)
    for f in fields(solve.Derivation):
        if f.name not in ("issues", "unsettled"):
            assert repr(getattr(proved, f.name)) == repr(getattr(capped, f.name)), f.name


def test_the_stated_readings_are_those_of_the_returned_sweep(monkeypatch):
    """A contraction of the stream's start changes only once the stream has (its second sweep): cut at one sweep, the
    evaluation returns no change for it and states no reading of one (`ACTIVATION_ALIGNMENT`); settled, both."""
    from tensor_engine import derive
    from tensor_engine.assumptions import ACTIVATION_ALIGNMENT
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono())
    g.freeze("embed")
    g.loss(g.contract(h, h, d, "score"))                # a loss reads it: a dead op is not derived (`Graph.reaching`)
    g.loss(g.linear(g.residual(h, g.linear(h, d, "W"), "res", scale=Mono()), vocab, "head"))
    settled = derive(g)
    assert settled.settled and settled.delta["score"] is not None and ACTIVATION_ALIGNMENT in settled.stated
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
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
