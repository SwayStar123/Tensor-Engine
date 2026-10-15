from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Graph, Mono, derive_for, parameterize, rules, solve
from tensor_engine.assumptions import DEPTH_COHERENCE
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


def test_depth_coherence_is_stated_only_when_an_init_map_channel_exists():
    scale = Mono.of(depth="-1/2")
    zero = derive_for(
        prenorm_mlp_stack(scale),
        ADAM,
        init_independent_of=("depth",),
        init={"W_b": "zero"},
    )
    random = derive_for(prenorm_mlp_stack(scale), ADAM, init_independent_of=("depth",))

    assert DEPTH_COHERENCE not in zero.stated
    assert DEPTH_COHERENCE in random.stated


class _LinearDeltaContext:
    assumptions = Assumptions()

    def __init__(self, channel):
        self.channel = channel
        self.emitted = []

    def factor(self, op):
        return Mono()

    def emit(self, channel, term):
        self.emitted.append((channel, term))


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
    ctx = _LinearDeltaContext(channel)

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


@pytest.mark.slow
@pytest.mark.parametrize("alpha", [Fraction(1, 2), Fraction(1)])
def test_shipped_zero_init_step_has_coherent_grown_propagation(alpha):
    import torch

    from tensor_engine.torch_model import GraphModel, Shape, param_groups

    for depth in (8, 32):
        torch.manual_seed(11)
        graph = prenorm_mlp_stack(Mono.of(depth=-alpha))
        derivation = derive_for(
            graph, SGD, init_independent_of=("depth",), init={"W_b": "zero"}
        )
        model = GraphModel(
            graph,
            derivation,
            parameterize(derivation, SGD),
            Shape(
                {"in": 128, "d_model": 128, "d_ff": 128, "out": 1},
                {"width": 1.0, "depth": float(depth)},
                {"stream": 1},
            ),
        ).double()
        groups = param_groups(model, 1.0, optimizer=SGD)
        optimizer = torch.optim.SGD(
            [{"params": group["params"], "lr": group["lr"]} for group in groups]
        )
        x = torch.randn(1, 1, 128, dtype=torch.float64)
        (logits,), before = model(None, inputs={"x": x}, record=True)
        optimizer.zero_grad()
        ((logits - 1).square().mean() / 2).backward()
        optimizer.step()
        with torch.no_grad():
            _, after = model(None, inputs={"x": x}, record=True)
            h0 = after["W_e"][0]
            displacements = torch.stack([state - h0 for state in after["res"]])
            direction = displacements[-1].flatten()
            projection = (displacements.flatten(1) @ direction)[:, None] * direction
            projection /= direction.square().sum()
            relative = (displacements.flatten(1) - projection).norm() / displacements.norm()
            assert relative < 1e-10

            factor = next(op for op in graph.ops if op.output.name == "res")
            c = model.ctx.factor(factor)
            propagated = []
            for layer, (old_act, new_act) in enumerate(zip(before["act"], after["act"], strict=True)):
                weight = model.params[f"W_b__{layer}"]
                propagated.append(c * ((new_act - old_act) @ weight.T))
            numerator = torch.stack(propagated).sum(dim=0).square().sum()
            denominator = sum(term.square().sum() for term in propagated)
            normalized_coherence = numerator / (depth * denominator)
            assert 0.5 <= normalized_coherence <= 1 + 1e-12
