from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Graph, Mono, derive_for, parameterize, rules, solve
from tensor_engine.assumptions import DEPTH_COHERENCE, Propagation
from tensor_engine.model_zoo.models import prenorm_mlp_stack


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


def test_depth_coherence_is_stated_only_for_grown_channel_attainment():
    scale = Mono.of(depth="-1/2")
    zero = derive_for(
        prenorm_mlp_stack(scale),
        ADAM,
        init_independent_of=("depth",),
        init={"W_b": "zero"},
    )
    stable = derive_for(
        prenorm_mlp_stack(scale),
        ADAM,
        Assumptions(desiderata=()),
        init_independent_of=("depth",),
        init={"W_b": "zero"},
    )

    assert DEPTH_COHERENCE in zero.stated
    assert DEPTH_COHERENCE not in stable.stated


class _DeltaContext:
    assumptions = Assumptions()

    def __init__(self, channel):
        self.channel = channel
        self.emitted = []

    def factor(self, op):
        return Mono()

    def emit(self, channel, term):
        self.emitted.append((channel, term))

    def require_le(self, expr, bound, why):
        pass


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
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    stack = graph.depth_stack(x, "stack", depth=Mono.of(depth=1))
    op = graph.depth_read(stack, "map", zero_init=False).producer
    scales = rules.ParamScales(None, None, Mono.of(depth=1))
    ctx = _DeltaContext(rules.Channel.PROP)

    terms = rules.delta(op, [Mono()], [Mono()], scales, ctx)

    assert all(term.get("depth") != 1 for term in terms)
    assert ctx.emitted == [(rules.Channel.PROP_GROWN, Mono.of(depth=1))]


@pytest.mark.parametrize(
    ("channel", "terms", "emitted"),
    [
        (rules.Channel.PROP, [Mono(), Mono.of(width=1)], [(rules.Channel.PROP_GROWN, Mono.of(depth=1))]),
        (rules.Channel.PROP_GROWN, [Mono(), Mono.of(depth=1)], [(rules.Channel.PROP, Mono.of(width=1))]),
    ],
)
def test_depth_read_routes_init_and_grown_queries_acting_on_a_change(channel, terms, emitted):
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    stack = graph.depth_stack(x, "stack", depth=Mono())
    op = graph.depth_read(stack, "map", zero_init=False).producer
    scales = rules.ParamScales(Mono.of(width=1), None, Mono.of(depth=1))
    ctx = _DeltaContext(channel)

    assert rules.delta(op, [Mono()], [Mono()], scales, ctx) == terms
    assert ctx.emitted == emitted


def test_solver_keeps_init_and_grown_stream_recurrences_separate():
    graph = prenorm_mlp_stack(Mono.of(depth="-1/2"))
    rows, *_ = solve._build(graph, Assumptions(), {}, set(), {})
    init_rows = [row for row, why in rows if str(why).startswith("init-map change of stream")]
    grown_rows = [row for row, why in rows if str(why).startswith("grown-map change of stream")]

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
    import torch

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
    groups = param_groups(model, 1.0, optimizer=SGD)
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


@pytest.mark.slow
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


@pytest.mark.parametrize(
    ("propagation", "init_gain"),
    [(Propagation(default=None), Mono.of(width="1/2")), (Propagation(default=Mono()), Mono.of(width=1))],
)
def test_depth_read_init_query_reads_a_width_growing_change_through_the_propagation_split(propagation, init_gain):
    graph = Graph()
    feature = graph.dim("feature", width=1)
    x = graph.input("x", feature, encoding="dense")
    stack = graph.depth_stack(x, "stack", depth=Mono())
    op = graph.depth_read(stack, "map", zero_init=False).producer
    scales = rules.ParamScales(Mono(), None, None)
    ctx = _DeltaContext(rules.Channel.PROP)
    ctx.assumptions = Assumptions(propagation=propagation)

    terms = rules.delta(op, [Mono()], [Mono()], scales, ctx)

    assert terms == [Mono(), init_gain]
    assert ctx.emitted == []
