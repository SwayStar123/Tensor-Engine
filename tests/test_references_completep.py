"""CompleteP's published alpha columns versus the engine's matching Adam graphs."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Mono, derive, parameterize
from tests.derivation_grid import GRAPHS
from tests import references as ref


@pytest.mark.parametrize(
    ("alpha", "graph_name", "reference_name"),
    [
        (Fraction(1, 2), "deep_alpha_half", "COMPLETEP_ALPHA_HALF"),
        (Fraction(1), "deep", "COMPLETEP_ALPHA_ONE"),
    ],
)
def test_completep_adam_columns(alpha, graph_name, reference_name):
    """Every stated cell either agrees or remains an explicitly classified disagreement."""
    graph = GRAPHS[graph_name]()
    derivation = derive(graph, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    claims = getattr(ref, reference_name)

    residual_scales = {
        op.output.name: op.attrs["factor"] or derivation.factors[op.output.name]
        for op in graph.ops if op.kind == "residual"
    }
    assert residual_scales["res_attn"] == ref.COMPLETEP_BRANCH_SCALE[alpha]
    assert residual_scales["res_mlp"] == ref.COMPLETEP_BRANCH_SCALE[alpha]
    for (name, quantity), claimed in claims.items():
        got = getattr(rules[name], quantity)
        key = (reference_name, name, quantity)
        if key in ref.KNOWN_DISAGREEMENTS:
            assert got != claimed, f"{key} now agrees; remove its disagreement"
        else:
            assert got == claimed, f"{key}: engine {got}, paper {claimed}"

    # CompleteP has no QK-norm cells and makes no norm/bias epsilon or non-hidden decay claim.
    for name in ("q_norm", "k_norm"):
        assert all(param != name for param, _ in claims)
    assert ("ln_attn", "eps") not in claims
    assert ("embed", "weight_decay") not in claims


@pytest.mark.parametrize("reference_name", ["COMPLETEP_ALPHA_HALF", "COMPLETEP_ALPHA_ONE"])
def test_completep_unembedding_gauges_are_functionally_equivalent(reference_name):
    """The paper's output multiplier and the engine's multiplier-free coordinate encode the same scaling."""
    claims = getattr(ref, reference_name)
    rules = parameterize(derive(GRAPHS["deep"](), init_independent_of=("depth",)), ADAM)
    engine = rules["unembed"]
    paper_multiplier = claims[("unembed", "multiplier")]

    assert claims[("unembed", "init_std")] + paper_multiplier == engine.init_std + engine.multiplier
    assert claims[("unembed", "lr")] + paper_multiplier == engine.lr + engine.multiplier
    assert claims[("unembed", "eps")] - paper_multiplier == engine.eps - engine.multiplier == Mono()
