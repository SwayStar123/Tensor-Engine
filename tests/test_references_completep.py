from fractions import Fraction

import pytest

from tensor_engine import ADAM, Mono, derive, parameterize
from tensor_engine.model_zoo import models
from tests import references as ref


@pytest.mark.parametrize(
    ("alpha", "branch_scale", "reference_name"),
    [
        (Fraction(1, 2), Mono.of(depth="-1/2"), "COMPLETEP_ALPHA_HALF"),
        (Fraction(1), None, "COMPLETEP_ALPHA_ONE"),
    ],
)
def test_completep_adam_columns(alpha, branch_scale, reference_name):
    graph = models.completep_transformer(branch_scale)
    derivation = derive(graph, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    claims = getattr(ref, reference_name)

    residual_scales = {
        op.output.name: op.attrs["factor"] or derivation.factors[op.output.name]
        for op in graph.ops if op.kind == "residual"
    }
    assert residual_scales["res_attn"] == ref.COMPLETEP_BRANCH_SCALE[alpha]
    assert residual_scales["res_mlp"] == ref.COMPLETEP_BRANCH_SCALE[alpha]
    parameters = {op.param.name for op in graph.ops if op.param is not None}
    assert {"b_q", "b_k", "b_v", "b_o", "b_up", "b_down"} <= parameters
    for (name, quantity), claimed in claims.items():
        got = getattr(rules[name], quantity)
        key = (reference_name, name, quantity)
        if key in ref.KNOWN_DISAGREEMENTS:
            assert got != claimed, f"{key} now agrees; remove its disagreement"
        else:
            assert got == claimed, f"{key}: engine {got}, paper {claimed}"

    assert {op.attrs["fn"] for op in graph.ops if op.kind == "act"} == {"relu"}
    squared = next(op for op in graph.ops if op.output.name == "act_squared")
    assert squared.kind == "mul"
    assert squared.inputs[0] == squared.inputs[1]
    assert squared.inputs[0].name == "act"
    # CompleteP has no QK-norm cells and makes no norm/bias epsilon or non-hidden decay claim.
    for name in ("q_norm", "k_norm"):
        assert all(op.param is None or op.param.name != name for op in graph.ops)
    assert ("ln_attn", "eps") not in claims
    assert ("embed", "weight_decay") not in claims


@pytest.mark.parametrize(
    ("branch_scale", "reference_name"),
    [
        (Mono.of(depth="-1/2"), "COMPLETEP_ALPHA_HALF"),
        (None, "COMPLETEP_ALPHA_ONE"),
    ],
)
def test_completep_unembedding_gauges_are_functionally_equivalent(branch_scale, reference_name):
    claims = getattr(ref, reference_name)
    graph = models.completep_transformer(branch_scale)
    rules = parameterize(derive(graph, init_independent_of=("depth",)), ADAM)
    engine = rules["unembed"]
    paper_multiplier = claims[("unembed", "multiplier")]

    assert claims[("unembed", "init_std")] + paper_multiplier == engine.init_std + engine.multiplier
    assert claims[("unembed", "lr")] + paper_multiplier == engine.lr + engine.multiplier
    assert claims[("unembed", "eps")] - paper_multiplier == engine.eps - engine.multiplier == Mono()
