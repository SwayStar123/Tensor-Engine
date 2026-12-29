"""`rule_memo`: the memo of change-rule calls inside a derivation or evaluation changes no observable result, and an
entry is replayed only where everything it read of the context is the same."""
import dataclasses
import functools
from dataclasses import dataclass, replace
from fractions import Fraction as F
from types import SimpleNamespace

import pytest

import tensor_engine
from tensor_engine import ADAM, DUAL, SGD, Graph, derive_for, provenance, rule_memo, solve
from tensor_engine.calculus import Optimizer
from tensor_engine.assumptions import Propagation, Stated
from tensor_engine.claims.core import (_USED, Claim, attributing, claim_reads, claims_used, log_claim_reads, read_under,
                                       regimes_read, shifted)
from tensor_engine.claims.linear import LINEAR_INIT_FORWARD
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Envelope, Mono, ONE, maxes_reported
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.route import moe_block
from tensor_engine.rulelang import semantics
from tensor_engine.rules import CHANGE_CHANNELS, Assumptions
from tests.cached import copied

L = Mono.of(depth=1)
# One optimizer per distinct set of rule branches on the two graphs below (measured over every exported optimizer: the
# others repeat one of these; `test_the_representative_optimizers_cover_every_exported_optimizers_rule_branches`)
OPTIMIZERS = (SGD, ADAM, DUAL)


def observed(run):
    """The derivation or evaluation ``run()`` makes, and every observable of it by representation (so order and printing
    count), with the claim reads and rule branches it recorded."""
    with claims_used() as claims, semantics.record_branches() as branches:
        d = run()
    return d, repr((d.issues, d.forward, d.delta, d.grad, d.stated, d.params, d.scales, d.factors, d.evaluated_factors,
                    d.assumptions.propagation, d.crossovers, d.unsound, claims, sorted(map(repr, branches))))


def counted_replays(monkeypatch) -> list:
    """The entries the memo replays, in order."""
    replays = []
    replay = rule_memo._Entry.replay
    monkeypatch.setattr(rule_memo._Entry, "replay", lambda entry, ctx: replays.append(entry) or replay(entry, ctx))
    return replays


def memo_off(monkeypatch):
    monkeypatch.setattr(rule_memo, "delta_terms",
                        lambda compute, op, xs, change, live, frozen, ctx: compute(op, xs, change, live, frozen, ctx))
    monkeypatch.setattr(rule_memo, "forward_terms", lambda compute, op, xs, p, ctx: compute(op, xs, p, ctx))
    monkeypatch.setattr(rule_memo, "once", lambda key, kept, compute: compute())
    monkeypatch.setattr(solve, "_built", solve.build)


def free_multiplier_case():
    """The graph's rules read the copy deviations and the free branch multiplier; the wrong multipliers raise issues
    (each rule's `require_le`)."""
    graph = conformance_graph(scale=None)
    assert [op.output.name for op in graph.free_scales] == ["res"]
    return graph, lambda derived: [lambda f=f: solve.evaluate(graph, derived.scales, derived.assumptions, {"res": f})
                                   for f in (ONE, L, L * -1)]


def tied_depth_stack_case():
    """One weight at two sites (the embedding is also the readout) around a depth stack: the tied gradient and the
    stack's reads; the evaluations shift one weight's init exponent."""
    graph = Graph()
    vocab, d = graph.dim("vocab"), graph.dim("d", width=1)
    stack = graph.depth_stack(graph.linear(graph.input("tokens", vocab), d, "embed"), "stack", depth=L)
    block = graph.linear(graph.act(graph.linear(graph.norm(graph.depth_read(stack, "read"), "ln"), d, "W_up"),
                                   "gelu", name="act"), d, "W_down")
    stack = graph.depth_push(stack, block, "push")
    graph.loss(graph.linear(graph.norm(graph.depth_read(stack, "read_out"), "ln_f"), vocab, "unembed", shared="embed",
                            scale=None, free_axes=("width",)))
    return graph, functools.partial(_tied_depth_stack_evaluations, graph)


def _tied_depth_stack_evaluations(graph, derived):
    def shifted(name, shift):
        scales = dict(derived.scales)
        scales[name] = replace(scales[name], sigma=scales[name].sigma + shift)
        return lambda: solve.evaluate(graph, scales, derived.assumptions, derived.factors)
    return [shifted("W_down", L), shifted("embed", ONE), shifted("embed", L * -1)]


def branch_sets(optimizer):
    """The rule branches ``optimizer``'s derivation reaches on each of the two graphs."""
    sets = []
    for case in (free_multiplier_case, tied_depth_stack_case):
        with semantics.record_branches() as branches:
            derive_for(case()[0], optimizer)
        sets.append(frozenset(map(repr, branches)))
    return tuple(sets)


def test_the_representative_optimizers_cover_every_exported_optimizers_rule_branches():
    exported = {name: getattr(tensor_engine, name) for name in tensor_engine.__all__
                if isinstance(getattr(tensor_engine, name), Optimizer)}
    reached = {name: branch_sets(optimizer) for name, optimizer in exported.items()}
    by_optimizer = {id(exported[name]): branches for name, branches in reached.items()}
    representatives = [by_optimizer[id(optimizer)] for optimizer in OPTIMIZERS]
    assert len(set(representatives)) == len(OPTIMIZERS)
    assert [name for name, branches in reached.items() if branches not in representatives] == []


def test_a_rule_that_raises_leaves_no_claim_log_set(monkeypatch):
    primitive = tensor_engine.primitives.PRIMITIVES["linear"]

    def failing(self, op, xs, p, ctx):
        raise DerivationError("a rule that fails")

    monkeypatch.setattr(type(primitive), "forward", failing)
    with pytest.raises(DerivationError, match="a rule that fails"):
        derive_for(free_multiplier_case()[0], ADAM)
    assert _USED.get() is None


def test_a_rule_patched_between_two_calls_reaches_the_second(monkeypatch):
    """No memo outlives the `derive` or `evaluate` call that opened it: a rule patched between two calls (a public
    `evaluate` has no `provenance.memoized` state to key them apart) changes the second, which equals its unmemoised
    result under the patch."""
    graph = tied_depth_stack_case()[0]
    derived = derive_for(graph, ADAM)
    runs = [lambda: derive_for(graph, ADAM),
            lambda: solve.evaluate(graph, derived.scales, derived.assumptions, derived.factors)]
    before = [observed(run)[1] for run in runs]
    linear = type(tensor_engine.primitives.PRIMITIVES["linear"])
    forward = linear.forward
    monkeypatch.setattr(linear, "forward", lambda self, op, xs, p, ctx: [t + L for t in forward(self, op, xs, p, ctx)])
    patched = [observed(run)[1] for run in runs]
    memo_off(monkeypatch)
    assert all(map(str.__ne__, patched, before)) and patched == [observed(run)[1] for run in runs]


@pytest.mark.parametrize("optimizer", OPTIMIZERS, ids=lambda o: o.name)
@pytest.mark.parametrize("case", [free_multiplier_case, tied_depth_stack_case])
def test_a_memoised_derivation_and_evaluations_equal_the_unmemoised_ones(monkeypatch, case, optimizer):
    graph, evaluations_of = case()
    derived, derivation = observed(lambda: derive_for(graph, optimizer))
    evaluations = evaluations_of(derived)
    replays = counted_replays(monkeypatch)
    with_memo = [derivation] + [observed(run)[1] for run in evaluations]
    assert "violated" in with_memo[1] and replays      # the memo replayed calls in the evaluations compared
    monkeypatch.undo()
    memo_off(monkeypatch)
    assert with_memo == [observed(lambda: derive_for(graph, optimizer))[1]] + [observed(run)[1] for run in evaluations]


@copied
def _unbounded_tied_adam():
    graph, evaluations_of = tied_depth_stack_case()
    derived, derivation = observed(lambda: derive_for(graph, ADAM))
    inputs = SimpleNamespace(scales=derived.scales, assumptions=derived.assumptions, factors=derived.factors)
    return graph, inputs, [derivation] + [observed(run)[1] for run in evaluations_of(inputs)]


def _bounded_run_equals_unbounded(monkeypatch):
    """The restarts (sizes before, sizes after, whether `once`'s memo) of a run with `MAX_KEYS` at 8, whose results
    equal the unbounded run's."""
    graph, inputs, unbounded = _unbounded_tied_adam()
    evaluations = _tied_depth_stack_evaluations(graph, inputs)
    restarts = []
    restart = rule_memo._restart_at

    def recording(bound, memo, *pools):
        before = len(memo), [len(pool) for pool in pools]
        once = rule_memo._ONCE.get()
        is_once = once is not None and memo is once.entries
        restart(bound, memo, *pools)
        restarts.append((bound, before, (len(memo), [len(pool) for pool in pools]), is_once))
    monkeypatch.setattr(rule_memo, "MAX_KEYS", 8)
    monkeypatch.setattr(rule_memo, "_restart_at", recording)
    bounded = [observed(lambda: derive_for(graph, ADAM))[1]] + [observed(run)[1] for run in evaluations]
    assert bounded == unbounded
    return [(before, after, once) for bound, before, after, once in restarts if bound == 8]


def test_memos_restarted_at_their_key_bound_change_no_result(monkeypatch):
    restarts = _bounded_run_equals_unbounded(monkeypatch)
    assert any(before[0] >= 8 and before[1] and before[1][0] > 0 and after == (0, [0])     # `_call`'s, with its pool
               for before, after, _ in restarts)
    assert any(once and before[0] >= 8 and after[0] == 0 for before, after, once in restarts)
    assert all(after[0] < 8 for _, after, _ in restarts)


def _mutated(value) -> None:
    """Change ``value``'s containers, and the parameter results in them, in place."""
    if isinstance(value, list):
        value.append("changed")
        value.extend(value[:-1])
    elif isinstance(value, dict):
        for item in list(value.values()):
            _mutated(item)
            if isinstance(item, solve.ParamResult):
                item.sigma = None
        value["changed"] = None
        value.pop(next(iter(value)))


def _evaluated_case():
    graph = tied_depth_stack_case()[0]
    derived = derive_for(graph, ADAM)
    return graph, derived, lambda: solve._evaluated(graph, derived.scales, derived.assumptions, derived.factors)


def test_an_evaluated_derivation_is_computed_once_and_each_call_gets_its_own_copy(monkeypatch):
    graph, derived, evaluated = _evaluated_case()
    computed = []
    evaluation = solve._evaluation
    monkeypatch.setattr(solve, "_evaluation", lambda *args: computed.append(args) or evaluation(*args))
    with rule_memo.scope():
        first = evaluated()
        assert first.params and first.streams and first.crossovers and first.stated
        for field in dataclasses.fields(first):
            _mutated(getattr(first, field.name))
        second = observed(evaluated)
        fresh = observed(lambda: solve._evaluation(graph, derived.scales, derived.assumptions, dict(derived.factors)))
    assert len(computed) == 2 and second[0] is not first      # (the memoized call and the fresh one)
    assert second[1] == fresh[1]


def test_no_mutable_container_of_a_derivation_sits_below_what_own_copy_copies():
    """`solve._own_copy` copies `_OWN_DEPTH` container levels and the parameter results (not their fields); everything
    beneath must be immutable (a frozen dataclass, a tuple or frozenset of such, an atom)."""
    derivation = _evaluated_case()[2]()
    shared = (solve.Graph, solve.Param, solve.Tensor, solve.Op)      # the graph's own nodes, not copied by anyone

    def walk(value, depth, where):
        if isinstance(value, (list, dict, set)):
            assert depth < solve._OWN_DEPTH, f"{where}: a {type(value).__name__} below the copied depth"
            for item in value.values() if isinstance(value, dict) else value:
                walk(item, depth + 1, f"{where}[]")
        elif isinstance(value, (tuple, frozenset)):
            for item in value:          # `_own_copy` copies no tuple: what is inside is shared
                walk(item, solve._OWN_DEPTH, f"{where}()")
        elif dataclasses.is_dataclass(value) and not isinstance(value, shared):
            own = isinstance(value, solve.ParamResult)
            assert own and depth < solve._OWN_DEPTH or value.__dataclass_params__.frozen, \
                f"{where}: a mutable {type(value).__name__} below the copied depth"
            for field in dataclasses.fields(value):
                walk(getattr(value, field.name), solve._OWN_DEPTH, f"{where}.{field.name}")
    for field in dataclasses.fields(solve.Derivation):
        walk(getattr(derivation, field.name), 0, field.name)


def test_a_forward_entry_is_replayed_only_for_the_same_reads_and_channel_and_never_after_an_emit():
    """`forward_terms` replays a forward rule's terms and issues where the multiplier and deviation it read, and the
    channel it found, are the same; a rule that emits is run every time, its terms reaching the context."""
    graph = Graph()
    x = graph.input("x", graph.dim("d", width=1))
    op = graph.scale(x, None, "s").producer
    calls = []

    def compute(op, xs, p, ctx):
        calls.append(ctx.channel)
        factor, deviation = ctx.factor(op), ctx.deviation(op.inputs[0], "n")
        ctx.issue(f"read {factor} and {deviation}")
        if deviation is None:
            ctx.emit(CHANGE_CHANNELS[0], factor)
        return [factor + xs[0]]

    def call(factor, deviation, channel=CHANGE_CHANNELS[0]):
        ctx = SimpleNamespace(assumptions=ASSUMPTIONS, deviation_axis="n", tied=False, channel=channel,
                              emitted={c: [] for c in CHANGE_CHANNELS}, issues=[],
                              factor=lambda op: factor, deviation=lambda t, axis: deviation,
                              issue=lambda message: ctx.issues.append(message),
                              emit=lambda c, term: ctx.emitted[c].append(term))
        terms = rule_memo.forward_terms(compute, op, [ONE], None, ctx)
        return terms, ctx.issues, ctx.channel, ctx.emitted

    fresh = call(L, MONO)
    with rule_memo.scope():
        assert call(L, MONO) == call(L, MONO) == fresh and len(calls) == 2
        assert call(L * -1, MONO)[0] == [L * -1] and len(calls) == 3                 # a different multiplier
        assert call(L, MONO, CHANGE_CHANNELS[1])[2] == CHANGE_CHANNELS[1] and len(calls) == 4      # channel
        emitted = call(L, None)
        assert emitted[3][CHANGE_CHANNELS[0]] == [L] and call(L, None) == emitted and len(calls) == 6


def test_once_runs_once_per_key_in_a_scope_and_replays_its_logs():
    """`once` computes a key's value once in a scope (every time outside one), and a hit records the claim reads and
    rule branches the computation did."""
    claim = LINEAR_INIT_FORWARD
    calls = []

    def compute(value):
        calls.append(value)
        log_claim_reads([claim], [(claim, (("x", ONE),))])
        semantics.record_taken({("rules", "forward", value, "true")})
        return [value]

    def run(key, value):
        with claims_used() as claims, semantics.record_branches() as branches:
            result = rule_memo.once(key, None, lambda: compute(value))
        return result, claims, branches

    fresh = [run(("k",), 1), run(("k",), 1)]
    assert len(calls) == 2 and fresh[0] == fresh[1]
    with rule_memo.scope():
        assert [run(("k",), 1), run(("k",), 1)] == fresh and len(calls) == 3
        assert run(("other",), 2)[0] == [2] and len(calls) == 4
    assert run(("k",), 1) == fresh[0] and len(calls) == 5           # the scope's entries are gone
    with rule_memo.scope():
        run(("k",), 1)
        with claim_reads() as reads:        # an entry recorded without its readings is recomputed, not replayed
            run(("k",), 1)
            run(("k",), 1)
        assert len(calls) == 7 and reads == [(claim, (("x", ONE),))] * 2


def test_a_claims_shared_reading_is_its_evaluation_by_representation():
    """`Claim.exponent` shares readings per claim (by identity) and input representation: a hit prints as the
    claim's own evaluation, and equal envelopes printed differently read separately."""
    from tensor_engine.claims import core
    claim = core.Claim("shared_reading_test", "", "", terms=((("x", F(1)), ("y", F(-1, 2))), (("x", F(2)),)),
                       lean_identity="", counts=(), terms_kind="alternatives")
    twin = replace(claim, terms=((("x", 1), ("y", F(-1, 2))), (("x", 2),)))
    assert claim == twin
    for x in (MONO, *EQUAL_ENVELOPES):
        for y in (L, *EQUAL_ENVELOPES):
            fresh = repr(core._evaluate(claim, {"x": x, "y": y}))
            assert repr(claim.exponent(x=x, y=y)) == repr(claim.exponent(x=x, y=y)) == fresh
            assert repr(twin.exponent(x=x, y=y)) == repr(core._evaluate(twin, {"x": x, "y": y}))
    core._reading.cache_clear()
    for x in (*EQUAL_ENVELOPES, *EQUAL_ENVELOPES):
        claim.exponent(x=x, y=L)
    assert core._reading.cache_info()[:2] == (2, 2)          # (hits, misses): one entry per representation


def test_a_cached_claim_reading_inside_regimes_read_still_logs_its_regime():
    """A `Claim.exponent` served from the shared reading logs its regime on every read, not only the first."""
    from tensor_engine.claims import CONTRACT_BACKWARD_KEYS as claim, core
    inputs = dict(grad=ONE, factor=ONE, count=Mono.of(seq=1), mean=ONE, noise=ONE)
    with regimes_read(1) as log:
        claim.exponent(**inputs)
        hits = core._reading.cache_info().hits
        claim.exponent(**inputs)
        assert core._reading.cache_info().hits == hits + 1          # the second read was a hit
    assert log == [(0, claim.regime)] * 2


def built_parts_observed(monkeypatch, d, swept_memo: bool):
    """`provenance.built_parts` of ``d`` with its sweep memo on or off (keys that never repeat), its parts with the
    claim reads and rule branches it recorded, and the sweeps it ran."""
    sweeps = []
    real = solve._sweep
    with monkeypatch.context() as patch:
        patch.setattr(solve, "_sweep", lambda *args, **kwargs: sweeps.append(1) or real(*args, **kwargs))
        if not swept_memo:
            patch.setattr(provenance, "rule_memo", SimpleNamespace(
                param_key=lambda p: object(), recorded=rule_memo.recorded, delta_terms=rule_memo.delta_terms))
        with claims_used() as claims, semantics.record_branches() as branches:
            parts = provenance.built_parts(d)
    return repr((parts, claims, sorted(map(repr, branches)))), len(sweeps)


@pytest.mark.parametrize("optimizer", OPTIMIZERS, ids=lambda o: o.name)
def test_the_built_parts_sweep_memo_is_exercised_and_transparent(monkeypatch, optimizer):
    graph, _ = free_multiplier_case()
    d = derive_for(graph, optimizer)
    memoised, memoised_sweeps = built_parts_observed(monkeypatch, d, True)
    plain, plain_sweeps = built_parts_observed(monkeypatch, d, False)
    assert memoised_sweeps < plain_sweeps       # a repeated scaled parameterization was swept once
    assert memoised == plain


def test_the_built_parts_sweep_memo_is_not_replayed_while_regimes_are_read(monkeypatch):
    """(Its derivation's own backward readings do not run inside a real `regimes_read`: the predicate is forced.)"""
    graph, _ = free_multiplier_case()
    d = derive_for(graph, ADAM)
    monkeypatch.setattr(provenance, "regimes_active", lambda: True)
    _, inside = built_parts_observed(monkeypatch, d, True)
    assert inside == built_parts_observed(monkeypatch, d, False)[1]     # every sweep ran


def fixture():
    """A free multiplier op, and a rule call that reads it and a copy deviation, raises an issue and counts its runs."""
    graph = Graph()
    x = graph.input("x", graph.dim("d", width=1))
    op = graph.scale(x, None, "s").producer
    calls = []

    def compute(op, xs, change, live, frozen, ctx):
        calls.append(1)
        ctx.emitted = {c: [] for c in CHANGE_CHANNELS}
        ctx.channel = CHANGE_CHANNELS[0]
        factor, deviation = ctx.factor(op), ctx.deviation(op.inputs[0], "n")
        ctx.issue(f"read {factor} and {deviation}")
        return {c: [factor] for c in CHANGE_CHANNELS}

    def call(factor, deviation):
        ctx = SimpleNamespace(assumptions=ASSUMPTIONS, deviation_axis="n", tied=False, channel=None, emitted=None,
                              issues=[],
                              factor=lambda op: factor, deviation=lambda t, axis: deviation,
                              issue=lambda message: ctx.issues.append(message))
        change = {op.inputs[0]: {c: ONE for c in CHANGE_CHANNELS}}
        terms = rule_memo.delta_terms(compute, op, [ONE], change, None, None, ctx)
        return terms, ctx.issues

    return calls, call


ASSUMPTIONS = Assumptions()
MONO = Mono.of(width=-1)
EQUAL_ENVELOPES = (Envelope(((MONO,),)), Envelope(((MONO,), (MONO,))))


def test_an_entry_is_replayed_only_where_every_recorded_read_is_the_same():
    calls, call = fixture()
    with rule_memo.scope():
        first = call(L, MONO)
        assert call(L, MONO) == first and len(calls) == 1               # the same reads: replayed, with its issue
        assert call(L * -1, MONO)[1] == [f"read {L * -1} and {MONO}"]     # a different multiplier: run again
        assert call(L, None)[1] == [f"read {L} and None"]                # a different deviation: run again
        assert len(calls) == 3


def test_a_change_regimes_log_is_replayed_from_the_entry_recorded_inside_one():
    """Inside a change `regimes_read` (``inputs`` None) a recorded call keeps the regimes it read and a replay logs
    them; an entry recorded outside one holds none, so it runs again there; a backward `regimes_read` always runs."""
    regime, runs = Stated("memo regime", "read by the fixture"), []
    graph = Graph()
    op = graph.scale(graph.input("x", graph.dim("d", width=1)), None, "s").producer

    def compute(op, xs, change, live, frozen, ctx):
        runs.append(1)
        read_under(regime, over=L)
        ctx.emitted = {c: [] for c in CHANGE_CHANNELS}
        ctx.channel = CHANGE_CHANNELS[0]
        return {c: [ctx.factor(op)] for c in CHANGE_CHANNELS}

    def call():
        ctx = SimpleNamespace(assumptions=ASSUMPTIONS, deviation_axis="n", tied=False, channel=None, emitted=None,
                              factor=lambda op: L)
        rule_memo.delta_terms(compute, op, [ONE], {op.inputs[0]: {c: ONE for c in CHANGE_CHANNELS}}, None, None, ctx)

    with rule_memo.scope():
        call()
        with regimes_read(None) as log:
            call()
            call()
        assert len(runs) == 2 and log == [(None, regime)] * 2       # recorded outside: run again, then replayed
        with regimes_read(1) as log:
            call()
        assert len(runs) == 3 and log == [(0, regime)]              # a backward log: run


def test_an_entry_is_not_replayed_for_an_equal_envelope_printed_differently():
    assert EQUAL_ENVELOPES[0] == EQUAL_ENVELOPES[1] and str(EQUAL_ENVELOPES[0]) != str(EQUAL_ENVELOPES[1])
    calls, call = fixture()
    with rule_memo.scope():
        call(L, EQUAL_ENVELOPES[0])
        call(L, EQUAL_ENVELOPES[1])
        assert len(calls) == 2


def test_entries_share_equal_terms_but_not_equal_envelopes_printed_differently():
    _, call = fixture()
    with rule_memo.scope():
        call(L, MONO)
        call(L, None)
        call(EQUAL_ENVELOPES[0], MONO)
        call(EQUAL_ENVELOPES[1], MONO)
        entries = [entry for entries in rule_memo._MEMO.get().values() for entry in entries]
        assert len(entries) == 4
        assert entries[0].terms is entries[1].terms and entries[0].emitted is entries[1].emitted
        assert entries[2].terms is not entries[3].terms
        assert [str(entry.terms[0][1][0]) for entry in entries[2:]] == [str(e) for e in EQUAL_ENVELOPES]


def context_use_fixture():
    """A rule call that reads the context's saturation and soundness of one scale, and reports a regime; counts its runs
    and the regimes that reach the context."""
    graph = Graph()
    x = graph.input("x", graph.dim("d", width=1))
    op = graph.scale(x, None, "s").producer
    calls, regimes = [], []

    def compute(op, xs, change, live, frozen, ctx):
        calls.append(1)
        ctx.emitted = {c: [] for c in CHANGE_CHANNELS}
        ctx.channel = CHANGE_CHANNELS[0]
        ctx.regime(0, "gate", True, ONE)
        return {c: [ctx.saturate(op, ONE, L), ctx.sound(ONE)] for c in CHANGE_CHANNELS}

    def call(saturate, sound):
        ctx = SimpleNamespace(assumptions=ASSUMPTIONS, deviation_axis="n", tied=False, channel=None, emitted=None,
                              saturate=lambda op, x, cap: saturate, sound=lambda x: sound,
                              regime=lambda *args: regimes.append(args))
        change = {op.inputs[0]: {c: ONE for c in CHANGE_CHANNELS}}
        return rule_memo.delta_terms(compute, op, [ONE], change, None, None, ctx)

    return calls, regimes, call


@pytest.mark.parametrize("changed", ["saturate", "sound"])
def test_an_entry_is_not_replayed_where_the_context_saturates_or_sounds_differently(changed):
    calls, _, call = context_use_fixture()
    reads = {"saturate": MONO, "sound": MONO}
    with rule_memo.scope():
        first = call(**reads)
        assert call(**reads) == first and len(calls) == 1
        other = call(**{**reads, changed: ONE})
        assert len(calls) == 2 and other != first


def test_a_recorded_regime_reaches_the_context_on_replay():
    calls, regimes, call = context_use_fixture()
    with rule_memo.scope():
        call(MONO, MONO)
        call(MONO, MONO)
    assert len(calls) == 1 and regimes == [(0, "gate", True, ONE)] * 2


def test_a_call_inside_regimes_read_logs_its_regimes_each_time():
    """A rule reading `read_under` inside `regimes_read` logs it on every call: the memo does not replay it there."""
    regime = Stated("regime", "a regime the reading rests on")
    graph = Graph()
    op = graph.scale(graph.input("x", graph.dim("d", width=1)), None, "s").producer

    def compute(op, xs, change, live, frozen, ctx):
        read_under(regime)
        ctx.emitted = {c: [] for c in CHANGE_CHANNELS}
        ctx.channel = CHANGE_CHANNELS[0]
        return {c: [ONE] for c in CHANGE_CHANNELS}

    def call():
        ctx = SimpleNamespace(assumptions=ASSUMPTIONS, deviation_axis="n", tied=False, channel=None, emitted=None)
        change = {op.inputs[0]: {c: ONE for c in CHANGE_CHANNELS}}
        return rule_memo.delta_terms(compute, op, [ONE], change, None, None, ctx)

    with rule_memo.scope(), regimes_read(1) as log:
        assert call() == call()
    assert log == [(0, regime)] * 2


def test_forward_and_once_calls_inside_regimes_read_run_each_time():
    """The memo of a forward rule or a `once` value does not replay where a `regimes_read` is open (it would skip the
    regimes the call reads)."""
    regime = Stated("regime", "a regime the reading rests on")
    graph = Graph()
    op = graph.scale(graph.input("x", graph.dim("d", width=1)), None, "s").producer
    calls = []

    def compute(op, xs, p, ctx):
        calls.append(1)
        read_under(regime)
        return [ONE]

    def forward():
        ctx = SimpleNamespace(assumptions=ASSUMPTIONS, deviation_axis="n", tied=False, channel=None)
        return rule_memo.forward_terms(compute, op, [ONE], None, ctx)

    def once():
        return rule_memo.once(("regime",), None, lambda: compute(op, [ONE], None, None))

    for call in (forward, once):
        calls.clear()
        with rule_memo.scope(), regimes_read(1) as log:
            assert call() == call()
        assert len(calls) == 2 and log == [(0, regime)] * 2
        calls.clear()
        with rule_memo.scope():
            assert call() == call() and len(calls) == 1


def test_calls_inside_a_shifted_block_are_neither_replayed_nor_recorded():
    """A `shifted` block moves the claims' readings (`crossover.probe`): a forward rule, a delta rule or a `once` value
    inside it runs each time, and what it read there is not replayed after the block."""
    claim = Claim("shifted_reading_test", "", "", terms=((("x", F(1)),),), lean_identity="", counts=(),
                  terms_kind="alternatives")
    graph = Graph()
    op = graph.scale(graph.input("x", graph.dim("d", width=1)), None, "s").producer
    calls = []

    def read():
        calls.append(1)
        return claim.exponent(x=MONO)

    def delta(op, xs, change, live, frozen, ctx):
        ctx.emitted = {c: [] for c in CHANGE_CHANNELS}
        terms = read()
        return {c: terms for c in CHANGE_CHANNELS}

    def ctx():
        return SimpleNamespace(assumptions=ASSUMPTIONS, deviation_axis="n", tied=False, channel=CHANGE_CHANNELS[0],
                               emitted=None)
    change = {op.inputs[0]: {c: ONE for c in CHANGE_CHANNELS}}
    runs = (lambda: rule_memo.forward_terms(lambda *args: read(), op, [ONE], None, ctx()),
            lambda: rule_memo.delta_terms(delta, op, [ONE], change, None, None, ctx())[CHANGE_CHANNELS[0]],
            lambda: rule_memo.once(("shifted",), None, read))
    for run in runs:
        calls.clear()
        with rule_memo.scope():
            assert run() == [MONO]
            with shifted(lambda claim, inputs, terms: [term + L for term in terms]):
                assert run() == run() == [MONO + L]
            assert run() == [MONO] and len(calls) == 3


@pytest.mark.parametrize("hook", ["attributing", "maxes_reported"])
def test_calls_inside_an_attribution_are_neither_replayed_nor_recorded(hook):
    """`attainment.Symbolic` re-runs rules under `attributing` (tagged readings) and `maxes_reported` (reported maxes):
    a forward rule, a delta rule or a `once` value inside either runs (a replay would skip the tags and the maxes) and
    leaves no entry behind."""
    claim = Claim("attributed_reading_test", "", "", terms=((("x", F(1)),),), lean_identity="", counts=(),
                  terms_kind="alternatives")
    graph = Graph()
    op = graph.scale(graph.input("x", graph.dim("d", width=1)), None, "s").producer
    calls = []

    def read():
        calls.append(1)
        return [claim.exponent(x=MONO)[0].max(MONO)]

    def delta(op, xs, change, live, frozen, ctx):
        ctx.emitted = {c: [] for c in CHANGE_CHANNELS}
        terms = read()
        return {c: terms for c in CHANGE_CHANNELS}

    def ctx():
        return SimpleNamespace(assumptions=ASSUMPTIONS, deviation_axis="n", tied=False, channel=CHANGE_CHANNELS[0],
                               emitted=None)
    change = {op.inputs[0]: {c: ONE for c in CHANGE_CHANNELS}}
    def block():
        if hook == "attributing":
            return attributing(SimpleNamespace(exponent=lambda claim, inputs, read: [o + L for _, o in read]))
        return maxes_reported(lambda a, b, out: out + L)
    runs = (lambda: rule_memo.forward_terms(lambda *args: read(), op, [ONE], None, ctx()),
            lambda: rule_memo.delta_terms(delta, op, [ONE], change, None, None, ctx())[CHANGE_CHANNELS[0]],
            lambda: rule_memo.once(("attributed",), None, read))
    for run in runs:
        calls.clear()
        with rule_memo.scope():
            assert run() == [MONO]
            with block():
                assert run() == run() == [MONO + L]
            assert run() == [MONO] and len(calls) == 3


def test_the_unattained_gradients_memo_hits_equal_fresh_and_a_changed_key_misses(monkeypatch):
    """`solve.unattained_paths` (read by `unattained_gradients`) is keyed on the graph, the assumptions by
    representation (`rule_memo.token`: an equal copy hits, equal envelopes printed differently miss), the zero-init set
    and the enclosing `provenance.memoized` zero set (the copy sums' verdicts read it)."""
    graph, _ = tied_depth_stack_case()
    other_graph, _ = tied_depth_stack_case()
    assumptions = derive_for(graph, ADAM).assumptions
    twin = replace(assumptions)
    printed = [replace(assumptions, propagation=Propagation(default=envelope)) for envelope in EQUAL_ENVELOPES]
    computed = []
    real = solve._unattained_paths_of
    monkeypatch.setattr(solve, "_unattained_paths_of", lambda *args: computed.append(1) or real(*args))

    def unattained(graph=graph, a=assumptions, zero=frozenset({"embed"})):
        return solve.unattained_gradients(graph, a, set(zero))

    fresh = unattained()
    assert len({repr(unattained(zero=zero)) for zero in ({"embed"}, {"W_up"}, set())}) == 3 and len(computed) == 4
    computed.clear()
    with rule_memo.scope():
        assert unattained() == fresh and unattained() == fresh and len(computed) == 1          # a hit equals fresh
        unattained()[0].add("mutated")
        assert unattained() == fresh                                                    # callers get copies
        assert unattained(a=twin) == fresh and len(computed) == 1                      # an equal copy hits
        unattained(zero={"W_up"})
        unattained(zero=set())
        unattained(a=printed[0])
        unattained(a=printed[1])
        unattained(graph=other_graph)
        assert len(computed) == 6                                      # each changed key component missed
        assert unattained(zero={"W_up"}) == tuple(map(set, real(graph, assumptions, {"W_up"})[:2]))
        assert len(computed) == 6
        with provenance.memoized({"W_up": "zero"}):
            unattained()
        assert len(computed) == 7                                      # another enclosing zero set missed


def _product(other_input: bool) -> Graph:
    """W_a x * W_b (x or y): the factors read one input's entries (correlated operands, `provenance.correlated_operands`)
    or two inputs' (independent data)."""
    graph = Graph()
    d = graph.dim("d", width=1)
    features = graph.dim("in")
    x, y = (graph.input(name, features, encoding="dense") for name in "xy")
    b = graph.linear(y if other_input else x, d, "W_b")
    graph.loss(graph.linear(graph.mul(graph.linear(x, d, "W_a"), b, "ab"), graph.dim("out"), "W_out"))
    return graph


@functools.cache
def _one_graph() -> Graph:
    return _product(False)


def _depth_writes(tied: bool):
    from tests.test_depth_tied import _added_every_block
    return _added_every_block("tied" if tied else "per block", L * -1)


# derivations whose rules read structural facts this train added: writes identical in every block or not
# (`roles.identical_writes` -> `Assumptions.depth_tied`), a selection a softmax router's gradient keeps or not
# (`route.carried_selections`), operands sharing a lineage or not, and a zero set (`provenance.memoized`)
DERIVATIONS = {
    **{f"writes tied={tied}": lambda tied=tied: derive_for(_depth_writes(tied), ADAM) for tied in (True, False)},
    **{f"softmax router normalize={normalize}":
       lambda normalize=normalize: derive_for(moe_block(router="softmax", normalize=normalize), ADAM)
       for normalize in (False, True)},
    **{f"product other_input={other}": lambda other=other: derive_for(_product(other), ADAM)
       for other in (False, True)},
    "zero W_b": lambda: derive_for(_one_graph(), ADAM, init={"W_b": "zero"}),
}


@pytest.mark.parametrize("derivation", DERIVATIONS)
def test_replays_inside_a_derivation_reading_a_structural_fact_change_nothing(monkeypatch, derivation):
    replays = counted_replays(monkeypatch)
    memoised = observed(DERIVATIONS[derivation])[1]
    assert replays
    monkeypatch.undo()
    memo_off(monkeypatch)
    assert memoised == observed(DERIVATIONS[derivation])[1]


def test_a_shared_memo_replays_no_entry_of_another_derivation_of_the_same_graph(monkeypatch):
    """Two derivations of one graph (its ops the same objects) under one enclosing memo, differing in a zero set: the
    second replays only its own entries (each derivation's `provenance.memoized` state keys its `rule_memo.token`s),
    and each equals its unmemoised result."""
    runs = [lambda: derive_for(_one_graph(), ADAM), DERIVATIONS["zero W_b"]]
    replays = counted_replays(monkeypatch)
    with rule_memo.scope():
        first = observed(runs[0])[1]
        recorded_first = {id(entry) for entries in rule_memo._MEMO.get().values() for entry in entries}
        replayed_first = len(replays)
        second = observed(runs[1])[1]
    assert replayed_first and len(replays) > replayed_first
    assert sum(id(entry) in recorded_first for entry in replays[replayed_first:]) == 0
    monkeypatch.undo()
    memo_off(monkeypatch)
    assert [first, second] == [observed(run)[1] for run in runs]


def test_along_copies_are_shared_per_graph_and_rates_within_a_scope():
    """`solve.along_graph`: one `Graph.along` copy per graph and rates in a scope (equal to a fresh copy), another for
    other rates or another graph, a fresh one outside a scope."""
    graph, _ = tied_depth_stack_case()
    rates = {"width": F(1), "depth": F(2)}
    with rule_memo.scope():
        copy = solve.along_graph(graph, rates)
        assert solve.along_graph(graph, dict(rates)) is copy
        assert solve.along_graph(graph, {"width": F(1)}) is not copy
        assert solve.along_graph(tied_depth_stack_case()[0], rates) is not copy
    assert solve.along_graph(graph, rates) is not copy

    def described(g):
        return ([(name, str(dim.size)) for name, dim in g.dims.items()]
                + [(op.output.name, op.kind, str(op.attrs)) for op in g.ops] + [str(g.counts.seq), str(g.positions)])
    assert described(copy) == described(graph.along(rates))


def test_the_held_retry_reuses_the_first_attempts_evaluations_and_changes_nothing(monkeypatch):
    """moe_block under SGD refuses its floated router init and derives again with it held (`solve._derive`): the retry
    shares the first attempt's memo (the cheap steps' implied shares are derived once each, equal assumptions share
    entries by representation), and the result equals the unmemoised derivation's."""
    implied = []
    real = solve.derive_propagation
    monkeypatch.setattr(solve, "derive_propagation", lambda d: implied.append(id(d)) or real(d))
    memoised = observed(lambda: derive_for(moe_block(), SGD))
    assert "every crossed fan's init: held" in memoised[1] and len(implied) == len(set(implied))
    calls = len(implied)
    implied.clear()
    memo_off(monkeypatch)
    plain = observed(lambda: derive_for(moe_block(), SGD))
    assert len(implied) > calls and plain[1] == memoised[1]


def test_an_entry_is_not_replayed_under_another_zero_set():
    """The zero set rules read without an argument (`provenance.memoized`) keys the assumptions' `rule_memo.token`: one
    outer scope spanning two `memoized` states replays an entry only under its own; equal assumptions share a token,
    differently printed ones do not."""
    calls, call = fixture()
    with rule_memo.scope():
        with provenance.memoized({}):
            call(L, MONO)
            call(L, MONO)
            twin = rule_memo.token(replace(ASSUMPTIONS))
            assert twin is rule_memo.token(ASSUMPTIONS)
            printed = [rule_memo.token(Assumptions(propagation=Propagation(default=e))) for e in EQUAL_ENVELOPES]
            assert printed[0] is not printed[1]
        assert len(calls) == 1
        with provenance.memoized({"x": "zero"}):
            call(L, MONO)
            assert rule_memo.token(ASSUMPTIONS) is not twin
        assert len(calls) == 2


class _Opaque:
    """Compared by value, but neither an atom, a tuple nor a value dataclass."""

    def __eq__(self, other):
        return isinstance(other, _Opaque)

    __hash__ = object.__hash__


@dataclass(frozen=True)
class _Holding:
    """A value dataclass with a field of any type (a future `Assumptions` field)."""
    field: object


def test_a_token_refuses_a_value_without_an_exact_key():
    """`rule_memo._exact` keys only atoms, tuples, value dataclasses and identity-compared objects: a field compared by
    an arbitrary `__eq__` raises rather than merging assumptions it cannot tell apart by representation."""
    with rule_memo.scope():
        assert rule_memo.token(_Holding((1, "a", MONO))) is rule_memo.token(_Holding((1, "a", MONO)))
        with pytest.raises(TypeError, match=r"no exact key for assumptions\.field, a _Opaque"):
            rule_memo.token(_Holding(_Opaque()))
        with pytest.raises(TypeError, match=r"no exact key for assumptions\.field\[1\]\.field\[0\], a _Opaque"):
            rule_memo.token(_Holding((1, _Holding((_Opaque(),)))))


@pytest.mark.parametrize("changed", ["zero_inits", "requirement_read"])
def test_a_typed_replay_equals_a_fresh_run_on_a_key_differing_in_one_component(changed):
    """`rule_memo.typed_delta` keys on the zero-init parameters and `requirement_read`: a call differing in one alone
    runs afresh (it would replay the first call's result were that component left out of the key)."""
    from tensor_engine.bound_types import Typed
    from tensor_engine.claims.core import requiring
    graph = Graph()
    op = graph.scale(graph.input("x", graph.dim("d", width=1)), None, "s").producer
    ctx = SimpleNamespace(assumptions=ASSUMPTIONS, deviation_axis=None, tied=False, channel=None)
    change = {op.inputs[0]: {c: ONE for c in CHANGE_CHANNELS}}

    def typed(value):
        terms = {c: [value] for c in CHANGE_CHANNELS}
        return Typed(terms, terms, {}, False)

    def call(value, zero_inits=()):
        return rule_memo.typed_delta(lambda view: typed(value), op, [ONE], change, None, None, ctx, zero_inits)

    with rule_memo.scope():
        assert call(ONE) == typed(ONE)
        assert call(L) == typed(ONE)        # the same key: replayed, as recorded
        if changed == "zero_inits":
            assert call(L, ("s",)) == typed(L)
        else:
            with requiring():
                assert call(L) == typed(L)


def test_a_changed_binding_is_visible_inside_a_rule_scope():
    """Neither an edited operation nor an edited upstream placement can leave its old term in the next reading."""
    from tensor_engine.defn import term
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import term_for
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    op = g.act(x, "relu", "a").producer
    act = of(op)
    with rule_memo.scope():
        first = term_for(act, op)
        assert first.out.fn == "relu"
        assert term_for(act, op) is first
        op.attrs["fn"] = "tanh"
        assert term_for(act, op).out.fn == "tanh"
        x.layout = ("batch", d, 7)
        placed = term_for(act, op)
        assert placed.out.labels == (term.B, term.feature(d), term.P)
        assert term_for(act, op) is placed
    assert term_for(act, op) is not placed


def test_a_scope_shares_entry_floors_and_sees_an_edit_between_readings():
    """Inside one structural scope a repeated floor reading is one computation, and an edited operation changes the
    next reading (a reader's scope, `validate.build_readings`, cannot answer from before an edit)."""
    from tensor_engine.defn import memo
    from tensor_engine.primitives.base import entry_floor
    g = Graph()
    d = g.dim("d", base_size=4)
    out = g.act(g.input("x", d, encoding="dense"), "relu", "a")
    with memo.scope():
        first = entry_floor(out)
        assert memo.table("entry floors")[out.producer] == first
        out.producer.attrs["fn"] = "tanh"
        assert entry_floor(out) is None and first is not None


def test_resolving_assumptions_shares_terms_but_not_between_graphs(monkeypatch):
    """The attention branches share the embedding's term; only tied projections give a coherent score sum."""
    from tensor_engine.defn import rows
    from tensor_engine.primitives import base
    from tests.tp_models import attention_graph
    bound, facts = [], []
    certify, upstream = rows.certified, base._upstream_fact

    def walk(t, active, empty, read):
        def counted(op, known):
            facts.append((active, op))
            return read(op, known)
        return upstream(t, active, empty, counted)

    def watched(op, term):
        bound.append(op)
        return certify(op, term)

    monkeypatch.setattr(rows, "certified", watched)
    monkeypatch.setattr(base, "_upstream_fact", walk)
    for tied in (False, True):
        graph = attention_graph(shared_qk=tied, scale_heads=False)
        for t in (graph.tensors["scores"], graph.tensors["probs"]):
            graph.return_inputs.append(graph.concat([t, t], t.dims, f"joined_{t.name}", along="positions",
                                                    physical_axis=2))
        with solve._scoped({}):
            fresh = solve._fill_derived(graph, Assumptions())  # without structural sharing
        expected = ("head_dim",) if tied else ()
        for _ in range(2):  # a fresh standalone reading, even on the same graph
            bound.clear()
            facts.clear()
            resolved = solve.resolve_assumptions(graph, Assumptions())
            assert resolved == fresh
            assert dict(resolved.init_coherent).get(graph.tensors["scores"], ()) == expected
            shared = graph.tensors["embed"].producer
            assert bound.count(shared) == 1
            assert facts.count((base._VISIBLE, shared)) == facts.count((base._PAIR_LAYOUT, shared)) == 1
            assert len(set(facts)) == len(facts)


def test_late_stream_product_keeps_the_executed_average_coherent():
    """The late read uses e = s + s*z, not s: (s*z)*(e*z) can be -1, cancelling the route's epsilon."""
    from tensor_engine.graph import AVERAGED

    g = Graph()
    n = g.dim("n", base_size=4)
    d = g.dim("d", base_size=4, width=1)
    f = g.dim("f", base_size=2)
    x = g.input("x", n, encoding="dense")
    z = g.input("z", n, encoding="dense")
    v = g.input("v", (n, d), encoding="dense")
    s = g.stream(x, "s", depth=L)
    q = g.mul(s, z, "q")
    g.residual(s, q, "e", scale=ONE)
    r = g.mul(s, z, "r")
    scores = g.mul(q, r, "scores")
    o = g.route(scores, g.zero(v), n, ONE, "route", eps=1., top_base_size=1)
    b = g.expand(o, (d, f), "b", new=(1,))
    second = g.route(o, b, d, d, "second", normalize=False)
    g.loss(second)

    assumptions = Assumptions(depth_tied=())
    resolved = solve.resolve_assumptions(g, assumptions)
    with solve._scoped({}):
        fresh = solve._fill_derived(g, assumptions)
    assert resolved.init_coherent == fresh.init_coherent == ((second, (AVERAGED,)),)


def test_a_floor_sweep_reuses_each_odd_product_prefix(monkeypatch):
    """x*(x*x)^n can be negative. Checking its sign must not re-expand all earlier products at every step."""
    from tensor_engine.defn import memo, scalar
    from tensor_engine.primitives.base import entry_floor

    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    square = g.mul(x, x, "square")
    p = x
    for i in range(8):
        p = g.mul(p, square, f"p{i}")
    merge = scalar._merge
    visits = []

    def counted(ports, known):
        visits.append(tuple(t for t, _ in ports))
        return merge(ports, known)

    monkeypatch.setattr(scalar, "_merge", counted)
    with memo.scope():
        assert entry_floor(p) is None
        assert p.producer.inputs in visits and len(visits) == len(set(visits))
        p.producer.inputs = x, p.producer.inputs[0]
        assert entry_floor(p) == "nonnegative"


def test_a_floor_sweep_reuses_a_shared_multileaf_product(monkeypatch):
    """Every arm has an odd factor, but they share one checked product rather than one expansion per arm."""
    from tensor_engine.defn import memo, scalar
    from tensor_engine.primitives.base import entry_floor

    g = Graph()
    d = g.dim("d", width=1)
    xs = [g.input(f"x{i}", d, encoding="dense") for i in range(8)]
    p = xs[0]
    for i, x in enumerate(xs[1:]):
        p = g.mul(p, x, f"p{i}")
    arms = [g.mul(p, x, f"a{i}") for i, x in enumerate(xs)]
    total = arms[0]
    for i, arm in enumerate(arms[1:]):
        total = g.add(total, arm, f"sum{i}")
    merge = scalar._merge
    visits = []

    def counted(ports, known):
        visits.append(tuple(t for t, _ in ports))
        return merge(ports, known)

    monkeypatch.setattr(scalar, "_merge", counted)
    with memo.scope():
        assert entry_floor(total) is None
        assert p.producer.inputs in visits and len(visits) == len(set(visits))
        assert entry_floor(g.mul(p, p, "square")) == "nonnegative"
