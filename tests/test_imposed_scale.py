from fractions import Fraction
import math

import pytest
import torch

from tensor_engine import Assumptions, DerivationError, Mono, derive_for, parameterize
from tensor_engine.calculus import ADAM
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
from tensor_engine.torch_model import GraphModel, Shape


HALF = Mono.of(depth="-1/2")


@pytest.mark.parametrize(
    "build, writers",
    [
        (lambda scale: deep_transformer(branch_scale=scale), ("W_o", "W_down")),
        (lambda scale: prenorm_mlp_stack(scale, gain=True), ("W_b",)),
    ],
)
def test_imposed_half_scale_does_not_move_into_branch_init(build, writers):
    derivation = derive_for(build(HALF), ADAM, Assumptions())
    for name in writers:
        assert derivation.params[name].sigma.get("depth") == 0
        assert derivation.params[name].mu.get("depth") == Fraction(-1, 2)


@pytest.mark.parametrize(
    "build, writer, base, dense",
    [
        (
            deep_transformer,
            "W_o",
            {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32},
            False,
        ),
        (prenorm_mlp_stack, "W_b", {"in": 8, "d_model": 16, "d_ff": 32, "out": 4}, True),
    ],
)
@pytest.mark.parametrize("alpha", [Fraction(1, 2), Fraction(3, 4)])
def test_executed_branch_mean_square_follows_imposed_scale(build, writer, base, dense, alpha):
    """At fixed seed, only the imposed multiplier changes the first block's contribution."""
    graph = build(Mono.of(depth=-alpha))
    derivation = derive_for(graph, ADAM, Assumptions())
    measurements = []
    for depth in (1, 4):
        torch.manual_seed(7)
        shape = Shape(base, {"width": 1.0, "depth": float(depth)}, {"stream": 2})
        model = GraphModel(graph, derivation, parameterize(derivation, ADAM), shape)
        if dense:
            inputs = {"x": torch.ones(3, 2, base["in"])}
            _, recorded = model(None, inputs=inputs, record=True)
        else:
            _, recorded = model(torch.zeros(3, 2, dtype=torch.long), record=True)
        branch = recorded[writer][0]
        residual = next(op for op in graph.ops if op.kind == "residual" and op.inputs[1].name == writer)
        measurements.append((branch * model.ctx.factor(residual)).square().mean().item())
    measured_exponent = math.log(measurements[1] / measurements[0], 4)
    assert measured_exponent == pytest.approx(-2 * float(alpha), abs=0.2)


def test_incompatible_init_names_the_scaled_op_and_parameter():
    graph = deep_transformer(branch_scale=HALF)
    with pytest.raises(DerivationError, match="residual op 'res_attn'.*parameter 'W_o'"):
        derive_for(graph, ADAM, init={"W_o": Mono.of(depth="-1/2")})
