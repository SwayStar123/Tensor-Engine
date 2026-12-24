from fractions import Fraction
from dataclasses import replace

import pytest
import torch

from tensor_engine import (ADAM, LION, SGD, Assumptions, Graph, Mono, derive_for, onset, parameterize, primitives, roles,
                           rules, solve)
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.graph import DENSE
from tensor_engine.assumptions import (
    DEPTH_COHERENCE, GROWN_MAP_ATTAINMENT, GROWN_MAP_NEAR_IDENTITY, Beta, Coherence, Propagation)
from tensor_engine.claims.rule_bundles import FORCED_RESPONSE_NEAR_IDENTITY
from tensor_engine.model_zoo.models import prenorm_mlp_stack, readout_into_stack, two_stage_stack
from tensor_engine.primitives import depth_read, residual
from tensor_engine.primitives.base import derived_factor
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.rulelang import Change, Require, semantics
from tests import references as ref
from tests.patching import patch_claim, patch_depth_coherence

WIDTH_RAYS = ((), ("inner",), ("outer",), ("inner", "outer"))


@pytest.mark.parametrize("alpha", [Fraction(1, 2), Fraction(1)])
def test_zero_init_writer_obeys_one_step_depth_rules(alpha):
    graph = prenorm_mlp_stack(Mono.of(depth=-alpha))
    derivations = {
        optimizer: derive_for(
            graph,
            optimizer,
            Assumptions(),
            init_independent_of=("depth",),
            init={"W_b": "zero"},
        )
        for optimizer in (SGD, ADAM)
    }

    assert all(derivation.issues == [] for derivation in derivations.values())
    sgd = parameterize(derivations[SGD], SGD)["W_b"]
    adam = parameterize(derivations[ADAM], ADAM)["W_b"]
    assert sgd.lr.get("depth") == 2 * alpha - 1
    assert adam.lr.get("depth") == alpha - 1
    assert adam.lr.get("width") == -1


@pytest.mark.parametrize("alpha, case", [(Fraction(1, 2), "alpha_half"), (Fraction(1), "alpha_one")])
def test_hidden_lrs_match_the_attention_mlp_interaction_paper(alpha, case):
    """SGD's and signSGD's (the engine's LION) hidden rates at an imposed branch scale."""
    claims = ref.ATTN_MLP_INTERACTION_LR
    graph = prenorm_mlp_stack(Mono.of(depth=-alpha))
    rules = {o: parameterize(derive_for(graph, o, init_independent_of=("depth",)), o) for o in (SGD, LION)}
    for name in ("W_a", "W_b"):
        assert rules[SGD][name].lr == claims[(case, "sgd_lr")], name
        assert rules[LION][name].lr == claims[(case, "sign_lr")] + claims[("hidden", "sign_lr_width")], name


def _interaction_block(c):
    """One pre-norm block of two MLPs whose second reads H = h + c * (the first's write), c apart from the residual
    scale (2612.26055's decoupled coefficient; ``c=None``: derived)."""
    g = Graph()
    d_in, d, ff, d_out = g.dim("in"), g.dim("d", width=1), g.dim("f", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in, encoding=DENSE), d, "embed"), "stream", depth=Mono.of(depth=1))
    y = g.linear(g.act(g.linear(g.norm(h, "ln_1"), ff, "W_a"), "relu"), d, "W_b")
    mixed = g.add(h, g.scale(y, c, "c", free_axes=("depth",)), "H")
    z = g.linear(g.act(g.linear(g.norm(mixed, "ln_2"), ff, "W_c"), "relu"), d, "W_d")
    g.loss(g.linear(g.norm(g.residual(g.residual(h, y, "res_1"), z, "res_2"), "ln_f"), d_out, "W_out"), CROSS_ENTROPY)
    return g


def test_interaction_coefficient_against_the_attention_mlp_paper():
    """A free c derives the paper's Theta(1) (the largest stable scale, non_lazy aside); an imposed c = L^-1 (the tied
    choice under CompleteP) is reported at H when init may not depend on depth, on H's own part (L^-1; the bound on
    its total change is Theta(1))."""
    free = derive_for(_interaction_block(None), ADAM)
    assert free.unresolved == [] and free.lazy() == {}
    assert free.factors["c"] == ref.ATTN_MLP_INTERACTION[("c", "multiplier")]
    tied = derive_for(_interaction_block(Mono.of(depth=-1)), ADAM, init_independent_of=("depth",))
    assert set(tied.lazy()) == set(tied.unmet()["non_lazy"]) == {"H"}


class ShrunkInitMeetsNonLazy(Exception):
    """The pinned gap, apart from any assert inside the engine."""


@pytest.mark.xfail(strict=True, raises=ShrunkInitMeetsNonLazy,
                   reason="non_lazy compares a tensor's own change with its init scale, not its trained one, so a "
                          "depth-shrunk init meets it (docs/findings_log.md, 2026-12-24)")
def test_non_lazy_is_not_met_by_shrinking_the_init():
    """With c = L^-1 imposed, letting init depend on depth should not drop H's unmet non_lazy: the reference is the
    derivation with depth-independent init (embedding init, residual factors, H's verdict), whose verdict rests on H's
    own part."""
    graph = _interaction_block(Mono.of(depth=-1))
    free_init, fixed_init = derive_for(graph, ADAM), derive_for(graph, ADAM, init_independent_of=("depth",))
    free, fixed = ((parameterize(d, ADAM)["embed"].init_std, d.factors, d.unmet().get("non_lazy"))
                   for d in (free_init, fixed_init))
    if free != fixed:
        raise ShrunkInitMeetsNonLazy(f"{free} against {fixed}")


def _stream_updates(monkeypatch, graph=None, **kwargs):
    """The derivation and the evaluated change channels of its stream updates (the last evaluation's)."""
    seen = []
    stated = solve._stated

    def spy(graph, assumptions, change, required):
        seen.append([change[op.output] for op in graph.ops if primitives.of(op).stream_role == "update"])
        return stated(graph, assumptions, change, required)

    monkeypatch.setattr(solve, "_stated", spy)
    graph = graph or prenorm_mlp_stack(Mono.of(depth="-1/2"))
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",), **kwargs)
    return derivation, seen[-1]


def test_zero_init_writer_carries_no_init_map_change_to_the_stream(monkeypatch):
    # W_a's init map rotates the stream change inside the block, but the zero-init W_b only acts on it through its grown
    # map (PROP_GROWN): no PROP term reaches the stream update.
    zero, updates = _stream_updates(monkeypatch, init={"W_b": "zero"})
    assert all(by[rules.Channel.PROP] is None and by[rules.Channel.PROP_GROWN] is not None for by in updates)
    assert DEPTH_COHERENCE not in zero.stated
    assert GROWN_MAP_ATTAINMENT in zero.stated


def test_random_init_writer_carries_init_map_change_to_the_stream(monkeypatch):
    random, updates = _stream_updates(monkeypatch)
    assert all(by[rules.Channel.PROP] is not None for by in updates)
    assert DEPTH_COHERENCE in random.stated
    assert GROWN_MAP_ATTAINMENT in random.stated


# (graph, its stream writers). The hyper residual's mixing is a fixed matrix at init (Sinkhorn of a constant bias plus
# a small gate), not an independent mean-zero draw, so a stream change crossing it keeps its channel: zero-init writers
# leave no PROP term. AttnRes with derived branch multipliers: inits independent of depth leave the depth factor to them.
_STREAM_WRITERS = {
    "depth_push": (lambda: depth_read.attnres_graph(branch_scale=None), ("W_o0", "W_o1", "W_down0", "W_down1")),
    "hyper_residual": (conformance_graph, ("W_down", "W_res", "W_post")),
}


@pytest.mark.parametrize("kind", _STREAM_WRITERS)
def test_growing_stream_primitives_state_depth_coherence_only_with_an_init_map_term(monkeypatch, kind):
    graph, writers = _STREAM_WRITERS[kind]
    zero, zero_updates = _stream_updates(monkeypatch, graph(), init={name: "zero" for name in writers})
    random, random_updates = _stream_updates(monkeypatch, graph())
    assert all(by[rules.Channel.PROP] is None for by in zero_updates)
    assert DEPTH_COHERENCE not in zero.stated
    assert all(by[rules.Channel.PROP] is not None for by in random_updates)
    assert DEPTH_COHERENCE in random.stated


def test_grown_near_identity_is_stated_only_on_a_growing_stream():
    zero = derive_for(prenorm_mlp_stack(Mono.of(depth="-1/2")), ADAM, init_independent_of=("depth",),
                      init={"W_b": "zero"})
    graph = Graph()
    width = graph.dim("hidden", width=1)
    stream = graph.stream(graph.input("x", width), "stream", depth=Mono())
    graph.loss(graph.residual(stream, graph.linear(stream, width, "block"), "res", scale=Mono()), CROSS_ENTROPY)
    fixed = derive_for(graph, ADAM)
    assert GROWN_MAP_NEAR_IDENTITY in zero.stated
    assert GROWN_MAP_NEAR_IDENTITY not in fixed.stated


def test_grown_near_identity_premise_and_certificate_hypothesis_are_the_full_operator_norm():
    reading = GROWN_MAP_NEAR_IDENTITY.statement
    hypothesis = next(line for line in FORCED_RESPONSE_NEAR_IDENTITY.lean_identity.splitlines() if "A L l - 1" in line)
    assert "||A_l^(L) - I|| <= K / L" in reading
    assert GROWN_MAP_NEAR_IDENTITY.special_cases == ("grown_depth_certificate", "grown_step_certificate",
                                                     "grown_block_jacobian")
    assert hypothesis.strip() == "∀ (hp_grown_map_near_identity : ∀ L, 1 ≤ L → ∀ l < L, ‖A L l - 1‖ ≤ K * (L : ℝ) ^ p),"
    assert "‖A L l - 1‖ ≤ K * (L : ℝ) ^ p" in FORCED_RESPONSE_NEAR_IDENTITY.lean_scaling
    assert "u l" not in hypothesis


def test_grown_near_identity_is_attached_exactly_with_a_grown_term_on_a_growing_stream(monkeypatch):
    graph = prenorm_mlp_stack(Mono.of(depth="-1/2"))
    graph.freeze("W_e", "W_a", "W_b")
    derivation, updates = _stream_updates(monkeypatch, graph)
    assert all(by[rules.Channel.PROP_GROWN] is None for by in updates)
    assert GROWN_MAP_NEAR_IDENTITY not in derivation.stated

    derivation, updates = _stream_updates(monkeypatch, init={"W_b": "zero"})
    assert any(by[rules.Channel.PROP_GROWN] is not None for by in updates)
    assert derivation.stated.count(GROWN_MAP_NEAR_IDENTITY) == 1


@pytest.mark.parametrize("graph", [lambda: prenorm_mlp_stack(Mono.of(depth=-1)), conformance_graph])
def test_a_near_identity_check_skipped_by_an_unaligned_grown_sum_is_stated_unchecked(monkeypatch, graph):
    """Both rules apply the L^-1 row only where the grown channel's depth sum is read aligned: under an independent
    reading (a counterfactual policy) the row does not fire, so the update states its grown response unchecked."""
    patch_depth_coherence(monkeypatch, prop_grown=Coherence.INDEPENDENT)
    fired = []
    require = semantics._EVALUATORS[Require]

    def record(node, env):        # the representative layer's: the earliest one sums one block (`solve.earliest_layer`)
        if isinstance(node.bound, Change) and node.bound.index == 0 and not env.a.earliest:
            fired.append(node)
        return require(node, env)

    monkeypatch.setitem(semantics._EVALUATORS, Require, record)
    g = graph()
    init = {"W_b": "zero"} if "W_b" in g.params else None
    derivation = derive_for(g, ADAM, init_independent_of=("depth",), init=init)
    updates = [op.output.name for op in g.ops if primitives.of(op).stream_role == "update"]
    unchecked = [", ".join(s.at) for s in derivation.stated if s.name == "grown response unchecked"]
    assert GROWN_MAP_NEAR_IDENTITY in derivation.stated
    assert fired == [] and unchecked == [", ".join(updates)]


@pytest.mark.parametrize("graph, checks", [(lambda: prenorm_mlp_stack(Mono.of(depth=-1)), True),
                                           (conformance_graph, True),
                                           (lambda: depth_read.attnres_graph(branch_scale=None), True)])
def test_a_grown_response_is_checked_near_identity_or_stated_unchecked(monkeypatch, graph, checks):
    """A residual, or a multi-stream one, bounds its blocks' grown actions summed over depth by its incoming stream
    change (the L^-1 row; a multi-stream transport is nonexpansive): the derived changes meet it, and the same rule at
    each block's change raised by L^1/2 (an excessive action, below the L a row without the depth sum would allow)
    fails it. A depth stack's push is a residual onto the stack's state and has the same row
    (`residual.grown_response`)."""
    checked, excessive, stored = [], [], []
    require = semantics._EVALUATORS[Require]

    def record(node, env):        # the representative layer's: the earliest one sums one block (`solve.earliest_layer`)
        if isinstance(node.bound, Change) and node.bound.index == 0 and not env.a.earliest:
            (stream,) = semantics.evaluate(node.bound, env)
            pairs = [(t, stream) for t in semantics.evaluate(node.e, env)
                     if isinstance(t, Mono) and isinstance(stream, Mono)]
            (excessive if stored and stored[-1] is None else checked).extend(pairs)
            if pairs and (not stored or stored[-1] is not None):      # an evaluation's, at exact scales
                stored.append(replace(env, dxs=list(env.dxs), bound={}, held={}))
        return require(node, env)

    monkeypatch.setitem(semantics._EVALUATORS, Require, record)
    g = graph()
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    unchecked = [s for s in derivation.stated if s.name == "grown response unchecked"]
    pushes = [op.output.name for op in g.ops if primitives.of(op).stream_role == "update"]
    assert GROWN_MAP_NEAR_IDENTITY in derivation.stated
    assert bool(checked) == checks and all(t.le(stream) for t, stream in checked)
    assert [", ".join(s.at) for s in unchecked] == ([] if checks else [", ".join(pushes)])
    derived = [o.reason.split(":")[0] for o in derivation.decided if o.name == "grown response unchecked"]
    assert derived == ([", ".join(pushes)] if checks else [])
    envs, excess = list(stored), Mono.of(depth="1/2")
    stored.append(None)
    for env in envs:        # each check the derivation applied fails at the excessive action
        raised = [dx if i == 0 or not isinstance(dx, Mono) else dx + excess for i, dx in enumerate(env.dxs)]
        excessive.clear()
        semantics.evaluate(env.rule_set.delta, replace(env, dxs=raised))
        assert any(not t.le(stream) for t, stream in excessive), env.op.output.name


def test_grown_map_attainment_is_stated_only_for_nondegeneracy():
    stable = derive_for(prenorm_mlp_stack(Mono.of(depth="-1/2")), ADAM, Assumptions(desiderata=()),
                        init_independent_of=("depth",), init={"W_b": "zero"})
    assert GROWN_MAP_ATTAINMENT not in stable.stated
    assert DEPTH_COHERENCE not in stable.stated


class _DeltaContext:
    assumptions = Assumptions()

    def __init__(self, channel, factor=Mono()):
        self.channel = channel
        self._factor = factor
        self.emitted = []
        self.requirements = []

    def factor(self, op):
        return self._factor

    def emit(self, channel, term):
        self.emitted.append((channel, term))

    def require_le(self, expr, bound, why):
        self.requirements.append((expr, bound, why))


def _residual_grown_response(alpha):
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    stream = graph.stream(x, "stream", depth=Mono.of(depth=1))
    op = graph.residual(stream, x, "res", scale=Mono.of(depth=-alpha)).producer
    ctx = _DeltaContext(rules.Channel.PROP_GROWN, Mono.of(depth=-alpha))
    stream = Mono.of(width=1)
    terms = rules.delta(op, [Mono(), Mono()], [stream, stream], None, ctx)
    (expr, bound, _), = ctx.requirements           # the near-identity row: per_block + depth <= stream
    assert (expr, bound) == (stream + Mono.of(depth=1 - alpha), stream)
    return [t - stream for t in terms]


def test_residual_grown_response_reads_near_identity_exponent(monkeypatch):
    # [stream change, near-identity response, coherent depth sum L * per_block]
    assert _residual_grown_response(Fraction(1)) == [Mono(), Mono(), Mono()]
    assert _residual_grown_response(Fraction(1, 2)) == [Mono(), Mono(), Mono.of(depth=Fraction(1, 2))]

    changed = replace(
        rules.FORCED_RESPONSE_NEAR_IDENTITY,
        terms=((('per_block', Fraction(1)),),),
    )
    patch_claim(monkeypatch, rules, "FORCED_RESPONSE_NEAR_IDENTITY", changed)
    assert _residual_grown_response(Fraction(1, 2)) == [Mono(), Mono.of(depth=Fraction(-1, 2)),
                                                         Mono.of(depth=Fraction(1, 2))]


def test_grown_response_rejects_per_block_action_above_inverse_depth():
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    stream = graph.stream(x, "stream", depth=Mono.of(depth=1))
    op = graph.residual(stream, x, "res", scale=Mono()).producer
    ctx = solve._EvalContext(graph, Assumptions(), {})
    ctx.channel = rules.Channel.PROP_GROWN

    rules.delta(op, [Mono(), Mono()], [Mono(), Mono()], None, ctx)

    assert ctx.issues == [
        "violated: per-block grown-map action through res must be at most L^-1 relative to its incoming stream "
        "change (scale L)"
    ]


@pytest.mark.parametrize("alpha", [Fraction(1, 2), Fraction(1)])
def test_prenorm_zero_init_grown_map_satisfies_inverse_depth_row(monkeypatch, alpha):
    checked = []
    require = semantics._EVALUATORS[Require]

    def record(node, env):          # the near-identity row: per_block + depth <= stream
        if node is residual.GROWN_RESPONSE.body.effect:
            (stream,) = semantics.evaluate(node.bound, env)
            checked.extend((t, stream) for t in semantics.evaluate(node.e, env)
                           if isinstance(t, Mono) and isinstance(stream, Mono))
        return require(node, env)

    monkeypatch.setitem(semantics._EVALUATORS, Require, record)
    derivation = derive_for(
        prenorm_mlp_stack(Mono.of(depth=-alpha)),
        ADAM,
        Assumptions(),
        init_independent_of=("depth",),
        init={"W_b": "zero"},
    )

    assert derivation.issues == []
    assert GROWN_MAP_NEAR_IDENTITY in derivation.stated
    assert checked
    assert all(t.le(stream) for t, stream in checked)


@pytest.mark.parametrize(
    ("channel", "live", "terms", "emitted"),
    [
        (rules.Channel.SHARED, True, [Mono.of(batch=1), Mono.of(depth=1)],
         [(rules.Channel.LOCAL, Mono.of(width=1))]),
        (rules.Channel.LOCAL, False, [Mono.of(width=1), Mono.of(depth=1)], []),
        (rules.Channel.PROP, False, [Mono.of(width=1)],
         [(rules.Channel.PROP_GROWN, Mono.of(depth=1))]),
        (rules.Channel.PROP_GROWN, False, [Mono.of(depth=1)],
         [(rules.Channel.PROP, Mono.of(width=1))]),
    ],
)
def test_linear_delta_routes_each_change_channel(channel, live, terms, emitted):
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    op = graph.linear(x, feature, "W").producer
    scales = rules.ParamScales(
        Mono.of(width=1),
        Mono.of(batch=1) if live else None,
        Mono.of(depth=1),
    )
    ctx = _DeltaContext(channel)

    assert rules.delta(op, [Mono()], [Mono()], scales, ctx) == terms
    assert ctx.emitted == emitted


def _parameter_op(kind):
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    if kind == "gain":
        return graph.gain(x, "map", ()).producer, [Mono()], [Mono()]
    if kind == "lerp":
        op = graph.lerp(x, graph.input("b", feature, encoding="dense"), "mix", "map").producer
        return op, [Mono(), Mono()], [None, Mono()]
    return graph.shortconv(x, graph.dim("kernel", kernel=1), "map").producer, [Mono()], [Mono()]


def _routed(kind, channel):
    op, xs, dxs = _parameter_op(kind)
    ctx = _DeltaContext(channel)
    scales = rules.ParamScales(Mono.of(width=1), None, Mono.of(depth=1))
    return rules.delta(op, xs, dxs, scales, ctx), ctx.emitted


def _has(terms, axis):
    return any(term.get(axis) == 1 for term in terms)


@pytest.mark.parametrize("kind", ("shortconv", "lerp"))
def test_random_init_map_reads_a_coherent_change_independently(kind):
    terms, emitted = _routed(kind, rules.Channel.PROP_GROWN)

    assert _has(terms, "depth") and not _has(terms, "width")
    assert {channel for channel, _ in emitted} == {rules.Channel.PROP}
    assert _has([term for _, term in emitted], "width")


@pytest.mark.parametrize("kind", ("shortconv", "lerp"))
def test_random_init_map_sends_its_grown_part_to_the_coherent_channel(kind):
    terms, emitted = _routed(kind, rules.Channel.PROP)

    assert _has(terms, "width") and not _has(terms, "depth")
    assert {channel for channel, _ in emitted} == {rules.Channel.PROP_GROWN}
    assert _has([term for _, term in emitted], "depth")


def test_constant_init_map_keeps_a_coherent_change_coherent():
    terms, emitted = _routed("gain", rules.Channel.PROP_GROWN)

    assert _has(terms, "width") and _has(terms, "depth")
    assert emitted == []


def test_constant_init_map_keeps_an_independent_change_independent():
    terms, emitted = _routed("gain", rules.Channel.PROP)

    assert _has(terms, "width") and not _has(terms, "depth")
    assert {channel for channel, _ in emitted} == {rules.Channel.PROP_GROWN}
    assert _has([term for _, term in emitted], "depth")


def test_depth_read_routes_a_grown_query_acting_on_a_change():
    """A grown query's logit change dl moves each of the n weights by dl / n, which re-weights the stack's state at its
    init and its change (`depth_read.QUERY_UPDATE`): both read terms leave on the grown channel, none stays."""
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    stack = graph.depth_stack(x, "stack", depth=Mono.of(depth=1))
    op = graph.depth_read(stack, "map", zero_init=False).producer
    scales = rules.ParamScales(None, None, Mono.of(depth=1))
    ctx = _DeltaContext(rules.Channel.PROP)

    terms = rules.delta(op, [Mono()], [Mono()], scales, ctx)

    assert all(term.get("depth") != 1 for term in terms)
    dl, n = scales.grown, stack.producer.attrs["depth"]       # the grown query's logit change, the stack's sources
    assert ctx.emitted == [(rules.Channel.PROP_GROWN, dl - n + state) for state in (Mono(), Mono())]


@pytest.mark.parametrize(
    ("channel", "kept", "moved"),
    [
        (rules.Channel.PROP, Mono.of(width=1), (rules.Channel.PROP_GROWN, Mono.of(depth=1))),
        (rules.Channel.PROP_GROWN, Mono.of(depth=1), (rules.Channel.PROP, Mono.of(width=1))),
    ],
)
def test_depth_read_routes_init_and_grown_queries_acting_on_a_change(channel, kept, moved):
    """One source (n = 1): the init and grown queries' logit changes each re-weight the state's init and its change
    (both unit here); the one computed in the channel stays beside the source's change, the other is emitted."""
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    stack = graph.depth_stack(x, "stack", depth=Mono())
    op = graph.depth_read(stack, "map", zero_init=False).producer
    scales = rules.ParamScales(Mono.of(width=1), None, Mono.of(depth=1))
    ctx = _DeltaContext(channel)

    assert rules.delta(op, [Mono()], [Mono()], scales, ctx) == [Mono(), kept, kept]
    assert ctx.emitted == [moved, moved]


def test_solver_keeps_init_and_grown_stream_recurrences_separate():
    graph = prenorm_mlp_stack(Mono.of(depth="-1/2"))
    rows = solve.build(graph, solve.resolve_assumptions(graph, Assumptions()), {}, set(), {}).rows
    init_rows = [row for row, why in rows if str(why).startswith("init-map change of stream")]
    grown_rows = [row for row, why in rows if str(why).startswith((
        "grown-map change of stream", "per-block grown-map action through"))]

    for row in init_rows:
        coefficients = {variable.kind: coefficient for variable, coefficient in row.coeffs}
        assert coefficients.get("Sprop", -1) == -1
        assert "S" not in coefficients
        assert not any(variable.kind == "Dprop_grown" for variable, _ in row.coeffs)
    for row in grown_rows:
        coefficients = {variable.kind: coefficient for variable, coefficient in row.coeffs}
        assert coefficients.get("S", -1) == -1
        assert "Sprop" not in coefficients
    assert any(variable.kind == "Dprop" for row in init_rows for variable, _ in row.coeffs)
    assert any(variable.kind == "Dprop_grown" for row in grown_rows for variable, _ in row.coeffs)


def _propagation_coherence(depth, seed, zero_init):

    from tensor_engine.torch_model import GraphModel, Shape, param_groups

    torch.manual_seed(seed)
    graph = prenorm_mlp_stack(Mono.of(depth="-1/2"))
    init = {"W_b": "zero"} if zero_init else None
    derivation = derive_for(graph, SGD, init_independent_of=("depth",), init=init)
    shape = Shape(
        {"in": 64, "d_model": 64, "d_ff": 64, "out": 1},
        {"width": 1.0, "depth": float(depth)},
        {"stream": 1},
    )
    model = GraphModel(graph, derivation, parameterize(derivation, SGD), shape).double()
    initial_weights = [model.params[f"W_b__{layer}"].detach().clone() for layer in range(depth)]
    groups = param_groups(model, 1.0, optimizer=SGD, base_betas=(0.9, 0.99))
    optimizer = torch.optim.SGD(
        [{"params": group["params"], "lr": group["lr"]} for group in groups]
    )
    x = torch.randn(1, 1, 64, dtype=torch.float64)
    (logits,), before = model(None, inputs={"x": x}, record=True)
    optimizer.zero_grad()
    ((logits - 1).square().mean() / 2).backward()
    optimizer.step()

    with torch.no_grad():
        _, after = model(None, inputs={"x": x}, record=True)
        factor = next(op for op in graph.ops if op.output.name == "res")
        weights = [model.params[f"W_b__{layer}"] for layer in range(depth)] if zero_init else initial_weights
        terms = torch.stack([
            model.ctx.factor(factor) * ((new if zero_init else new - old) @ weight.T)
            for old, new, weight in zip(before["act"], after["act"], weights, strict=True)
        ])
        coherence = terms.sum(dim=0).square().sum() / (depth * terms.square().sum())
        if not zero_init:
            return coherence.item(), None

        direction = (after["res"][-1] - after["W_e"][0]).flatten()
        coefficients = terms.flatten(1) @ direction / direction.square().sum()
        projection = coefficients[:, None] * direction
        relative = (terms.flatten(1) - projection).norm() / terms.norm()
        ratio_bound = (coefficients.abs().min() / coefficients.abs().max()).square()
        return coherence.item(), (coefficients, relative.item(), ratio_bound.item())


def test_zero_init_grown_propagation_is_coherent_but_random_init_map_is_not():
    import math

    def slope(values):
        xs = [math.log(depth) for depth in depths]
        ys = [math.log(depth * values[depth]) for depth in depths]
        x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
        return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True)) / sum(
            (x - x_mean) ** 2 for x in xs
        )

    depths = (8, 16, 32, 64)
    zero, random = {}, {}
    for seed in (11, 29, 47):
        for depth in depths:
            coherence, evidence = _propagation_coherence(depth, seed, True)
            coefficients, relative, ratio_bound = evidence
            assert relative < 1e-10
            assert bool((coefficients > 0).all()) or bool((coefficients < 0).all())
            scalar_identity = coefficients.mean().square() / coefficients.square().mean()
            assert abs(coherence - scalar_identity.item()) < 1e-12
            assert coherence + 1e-12 >= ratio_bound
            zero[seed, depth] = coherence
            random[seed, depth], _ = _propagation_coherence(depth, seed, False)

    for seed in (11, 29, 47):
        assert 0.9 <= slope({depth: zero[seed, depth] for depth in depths}) <= 1.1
        assert slope({depth: random[seed, depth] for depth in depths}) < 0.5


@pytest.mark.parametrize("dx", [Mono(), Mono.of(width="1/2"), Mono.of(width="-1/2")])
@pytest.mark.parametrize(
    ("propagation", "init_gain"),
    [(Propagation(default=None), Mono.of(width="1/2")), (Propagation(default=Mono()), Mono.of(width=1))],
)
def test_depth_read_init_query_reads_a_changed_unit_key_through_the_propagation_split(propagation, init_gain, dx):
    graph = Graph()
    feature = graph.dim("feature", width=1)
    x = graph.input("x", feature, encoding="dense")
    stack = graph.depth_stack(x, "stack", depth=Mono())
    op = graph.depth_read(stack, "map", zero_init=False).producer
    scales = rules.ParamScales(Mono(), None, None)
    ctx = _DeltaContext(rules.Channel.PROP)
    ctx.assumptions = Assumptions(propagation=propagation)

    terms = rules.delta(op, [Mono()], [dx], scales, ctx)

    # a key is RMS-normalised: any change moves the logits by at most the unit scale, which re-weights the state's init
    # (unit) and its change dx
    assert terms == [dx, init_gain, init_gain + dx]
    assert ctx.emitted == []


def test_depth_read_key_change_is_relative_to_a_small_source():
    graph = Graph()
    feature = graph.dim("feature", width=1)
    x = graph.input("x", feature, encoding="dense")
    stack = graph.depth_stack(x, "stack", depth=Mono())
    op = graph.depth_read(stack, "map", zero_init=False, partial=x).producer
    scales = rules.ParamScales(Mono(), None, None)
    ctx = _DeltaContext(rules.Channel.PROP)
    ctx.assumptions = Assumptions(propagation=Propagation(default=Mono()))
    small = Mono.of(width="-1/2")

    # sources of scale n^-1/2 changing by n^-1/2: their keys change by O(1), not by n^-1/2; the logit change re-weights
    # the state's init and change and the partial sum's init and change
    terms = rules.delta(op, [small, small], [small, small], scales, ctx)
    assert [expr for expr, _, _ in ctx.requirements] == [Mono.of(width=1)]       # the init query's logit change
    assert terms[2:] == [Mono.of(width=1) + small] * 4
    ctx = _DeltaContext(rules.Channel.PROP)
    ctx.assumptions = Assumptions(propagation=Propagation(default=Mono()))
    assert rules.delta(op, [small, small], [None, None], scales, ctx) == [] and ctx.requirements == []


@pytest.mark.parametrize(("channel", "kept", "moved"), [(rules.Channel.PROP, "init", "grown"),
                                                         (rules.Channel.PROP_GROWN, "grown", "init")])
def test_depth_read_routes_its_output_change_and_checks_every_logit_change(channel, kept, moved):
    # the query's init and grown parts act on the sources' changes: the read's output terms they cause (dl / n times the
    # state's init and its change) route to PROP / PROP_GROWN, never the raw logit changes, and every logit change is
    # required O(1) in the channel it is computed in; the state's own change reads at 1/n
    graph = Graph()
    feature = graph.dim("feature", width=1)
    x = graph.input("x", feature, encoding="dense")
    stack = graph.depth_stack(x, "stack", depth=Mono.of(depth=1))
    op = graph.depth_read(stack, "map", zero_init=False).producer
    scales = rules.ParamScales(Mono.of(width=-1), None, Mono.of(width="-3/2"))
    dx = Mono.of(depth=-1)
    ctx = _DeltaContext(channel)
    ctx.assumptions = Assumptions(propagation=Propagation(default=Mono()))
    size = op.output.size
    gains = rules.update_gains(size, Mono(), rules.param_structure(op, ctx.assumptions))
    logits = {"update": [], "init": [scales.sigma + rules.propagation_gain(size, Mono(), Mono())],
              "grown": [scales.grown + gain for gain in gains]}
    reads = {k: [dl - Mono.of(depth=1) + state for dl in v for state in (Mono(), dx)] for k, v in logits.items()}
    assert logits["init"] and logits["grown"] and not logits["update"]

    terms = rules.delta(op, [Mono()], [dx], scales, ctx)

    assert terms == [dx - Mono.of(depth=1), *reads[kept]]
    assert ctx.emitted == [(rules.Channel.PROP if moved == "init" else rules.Channel.PROP_GROWN, t) for t in reads[moved]]
    assert sorted((expr for expr, _, _ in ctx.requirements), key=str) == sorted(logits["init"] + logits["grown"], key=str)


def test_residual_grown_branch_without_a_stream_change_reads_the_coherent_sum():
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    stream = graph.stream(x, "stream", depth=Mono.of(depth=1))
    op = graph.residual(stream, x, "res", scale=Mono.of(depth=-1)).producer
    ctx = _DeltaContext(rules.Channel.PROP_GROWN, Mono.of(depth=-1))
    assert rules.delta(op, [Mono(), Mono()], [None, Mono()], None, ctx) == [Mono()]
    assert ctx.requirements == []


@pytest.mark.parametrize("graph", [lambda: prenorm_mlp_stack(Mono.of(depth=-1)), conformance_graph])
def test_a_failed_near_identity_check_keeps_the_grown_response_unchecked(monkeypatch, graph):
    """The L^-1 row checked at an excessive action (each block's change raised by L^1/2 where the evaluation tests it)
    fails: the violation is reported, the grown response stays stated unchecked and is not recorded derived."""
    excess = Mono.of(depth=Fraction(1, 2))
    original = solve._EvalContext.require_le

    def raised(self, expr, bound, why, at=None):
        grown = self.checking and self.reading is not None and self.reading[1] == "delta" and isinstance(expr, Mono)
        checks = solve._near_identity_checks(self.graph.tensors[self.reading[0]].producer) if grown else set()
        return original(self, expr + excess if why in checks else expr, bound, why, at)

    monkeypatch.setattr(solve._EvalContext, "require_le", raised)
    g = graph()
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    assert any(issue.startswith("violated: ") for issue in derivation.issues)
    assert "grown response unchecked" not in {o.name for o in derivation.decided}
    assert "grown response unchecked" in {s.name for s in derivation.stated}


def _zero_init_write_excess(graph, how, gain_how):
    """The largest excess, over the zero-init stream updates of ``graph`` derived under depth coherence ``how`` and the
    rays of `WIDTH_RAYS`, of their writes' depth sum read at ``gain_how`` (`rules.sum_gains`) over the stream."""
    g = graph()
    d = derive_for(g, SGD, Assumptions(depth_coherence=how))
    zeros = onset.zero_at_init(g)[1]
    excess = []
    for op in g.ops:
        if primitives.of(op).stream_role != "update":
            continue
        depth = op.attrs["depth"]
        for i in (i for i in roles.summed_writes(op) if zeros[op.inputs[i].name]):
            for rates in ({a: Fraction(1) for a in axes} for axes in ((*depth.axes, *w) for w in WIDTH_RAYS)):
                gain = max(t.at(rates) for t in rules.sum_gains(depth, gain_how))
                write, stream = (d.exponent_at("forward", t.name, rates) for t in (op.inputs[i], op.inputs[0]))
                excess.append(derived_factor(op, d).at(rates) + gain + write - stream)
    assert excess
    return max(excess)


@pytest.mark.parametrize("how", [Coherence.ALIGNED, Beta("1/2")])
@pytest.mark.parametrize("graph", [readout_into_stack, two_stage_stack])
def test_zero_init_writes_add_over_depth_as_their_updates_do(graph, how):
    """A zero-init block's write is what its updates build: L of them add at the stated depth coherence (L when
    aligned), not as a CLT sum of independent draws (claims.RESIDUAL_DEPTH_BOUND's hypothesis), so on every ray that
    sum stays within the stream they are added to."""
    assert _zero_init_write_excess(graph, how, how) <= 0


@pytest.mark.parametrize("how", [Coherence.ALIGNED, Beta("1/2")])
@pytest.mark.parametrize("graph", [readout_into_stack, two_stage_stack])
def test_zero_init_writes_read_as_a_clt_sum_exceed_their_stream(graph, how, monkeypatch):
    """Planted: without the built writes' coherent reading (`solve._built_writes`), they are read as a CLT sum, and
    their depth sum at the stated coherence exceeds the stream on some ray."""
    monkeypatch.setattr(solve, "_built_writes", lambda *args: {})
    assert _zero_init_write_excess(graph, how, how) > 0
