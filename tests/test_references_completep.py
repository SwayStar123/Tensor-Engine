from fractions import Fraction

import pytest

from tensor_engine import ADAM, Mono, derive, parameterize
from tensor_engine.exponents import Envelope
from tensor_engine.model_zoo import models
from tests import references as ref


COMPLETEP_TABLE_KEYS = {
    ("embed", "init_std"), ("embed", "lr"), ("embed", "eps"),
    ("ln_attn", "init_std"), ("ln_attn", "lr"),
    ("ln_mlp", "init_std"), ("ln_mlp", "lr"),
    ("W_q", "init_std"), ("W_q", "lr"), ("W_q", "eps"), ("W_q", "weight_decay"),
    ("W_k", "init_std"), ("W_k", "lr"), ("W_k", "eps"), ("W_k", "weight_decay"),
    ("W_v", "init_std"), ("W_v", "lr"), ("W_v", "eps"), ("W_v", "weight_decay"),
    ("W_o", "init_std"), ("W_o", "lr"), ("W_o", "eps"), ("W_o", "weight_decay"),
    ("W_up", "init_std"), ("W_up", "lr"), ("W_up", "eps"), ("W_up", "weight_decay"),
    ("W_down", "init_std"), ("W_down", "lr"), ("W_down", "eps"), ("W_down", "weight_decay"),
    ("b_q", "lr"), ("b_k", "lr"), ("b_v", "lr"),
    ("b_o", "lr"), ("b_up", "lr"), ("b_down", "lr"),
    ("ln_f", "init_std"), ("ln_f", "lr"),
    ("unembed", "init_std"), ("unembed", "multiplier"),
    ("unembed", "lr"), ("unembed", "eps"),
}


def expected_disagreement(reference_name, name, quantity):
    if name == "unembed":
        return {
            "init_std": Mono.of(width=-1),
            "multiplier": Mono(),
            "lr": Mono.of(width=-1),
            "eps": Mono(),
        }[quantity]
    if name in {"W_q", "W_k"}:
        if quantity == "eps":
            return Mono.of(depth=-1 if reference_name == "COMPLETEP_ALPHA_ONE" else "-1/2", width=-2)
        assert reference_name == "COMPLETEP_ALPHA_HALF"
        if quantity == "lr":
            return Envelope("min", (Mono.of(depth="-1/2"), Mono.of(width=-1)))
        assert quantity == "weight_decay"
        return Envelope("max", (Mono.of(depth="1/2"), Mono.of(width=1)))
    assert reference_name == "COMPLETEP_ALPHA_HALF"
    if name in {"b_q", "b_k"}:
        assert quantity == "lr"
        return Envelope("min", (Mono.of(depth="-1/2", width=1), Mono()))
    assert quantity == "weight_decay"
    return Mono.of(depth="1/2", width=1)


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
    assert set(claims) == COMPLETEP_TABLE_KEYS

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
            assert got == expected_disagreement(reference_name, name, quantity), key
            assert got != claimed, f"{key} now agrees; remove its disagreement"
        else:
            assert got == claimed, f"{key}: engine {got}, paper {claimed}"

    assert {op.attrs["fn"] for op in graph.ops if op.kind == "act"} == {"relu"}
    squared = next(op for op in graph.ops if op.output.name == "act_squared")
    assert squared.kind == "mul"
    assert squared.inputs[0] == squared.inputs[1]
    assert squared.inputs[0].name == "act"
    scores = next(op for op in graph.ops if op.output.name == "scores")
    assert graph.dims["heads"].size == Mono.of(width=1)
    assert graph.dims["head_dim"].size == Mono()
    assert scores.attrs["over"] == (graph.dims["head_dim"],)
    assert scores.attrs["factor"] == Mono.of(width=-1)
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
