"""The engine's rules for rectangular graphs (an up and a down projection, ordinary and with growing heads) against the
`LimitModel` and `GraphModel` they build; not Lean proofs."""
from __future__ import annotations

import math

import pytest

from tensor_engine import Graph, SGD, derive_for, parameterize
from tensor_engine.claims import AXIOMS_DIR, GENERATED_DIR, AREAS, axioms_lean, generated_lean
from tensor_engine.claims import vardim
from tensor_engine.parameterization import MultiplierFree
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.program import GrownMatrix, LimitModel
from tests.cached import copied


pytestmark = pytest.mark.usefixtures("one_thread")

GAUGE = MultiplierFree()


def test_registered_claims_and_generated_statements_are_current():
    assert AREAS["Vardim"] is vardim
    assert (GENERATED_DIR / "Vardim.lean").read_text() == generated_lean("Vardim")
    assert (AXIOMS_DIR / "Vardim.lean").read_text() == axioms_lean("Vardim")
    assert {c.name for c in vardim.CLAIMS} == {
        "rectangular_master_univ", "rectangular_relu_backprop", "rectangular_transpose_limit",
        "rectangular_univ_witness", "stacked_relu_backprop",
        "cdc_class_master", "cdc_channel_factorization", "cdc_expansion_witness",
        "cdc_class_universality", "cdc_iid_law", "cdc_gaussian_kernel", "cdc_channel_witness",
        "cdc_master_commensurate", "cdc_zdot_identification",
        "cdc_plus_zdot_identification", "cdc_plus_zdot_derivative",
        "cdc_plus_master_commensurate",
        "cdc_moment_feedback_witness", "cdc_silu_universality_witness", "cdc_master_real_ratios",
        "cdc_plus_master_real_ratios", "cdc_plus_real_ratio_witness",
        "vardim_forward_rate", "vardim_complete_of_summable", "vardim_as_of_summable", "vardim_as_balanced_profiles",
        "vardim_gaussian_forward_rate", "vardim_gaussian_as_of_summable", "vardim_balanced_rate",
        "vardim_balanced_complete", "vardim_balanced_as_of_summable", "vardim_feedback_balanced_rate",
        "vardim_feedback_as_of_summable", "vardim_feedback_as_balanced_profiles", "vardim_feedback_as_of_ratio",
        "vardim_feedback_balanced_witness", "vardim_slow_min_not_as",
        "vardim_unbalanced_transpose_not_prob",
        "localize_moment_feedback", "local_feedback_master_real_ratios", "rms_norm_layer_norm_real_ratios",
        "uniform_tight_empirical_abs_power",
        "cdc_bplike_plus_master_real_ratios", "cdc_bplike_plus_witness",
        "vardim_feedback_initial_balanced_rate", "vardim_feedback_initial_as_of_summable",
        "vardim_feedback_initial_as_balanced_profiles", "vardim_feedback_initial_as_of_ratio",
        "vardim_feedback_initial_bplike_law", "vardim_feedback_initial_witness",
        "vardim_shared_innovations_as", "vardim_gaussian_shared_innovations_as", "vardim_shared_vs_product",
        "vardim_shared_feedback_as", "vardim_shared_feedback_witness",
        "vardim_shared_innovations_rate", "vardim_borel_forward_rate", "vardim_borel_as_of_summable",
        "vardim_borel_gaussian_forward_rate", "vardim_borel_step_witness", "vardim_borel_gaussian_witness",
        "vardim_shared_step_witness",
        "vardim_borel_local_rate", "vardim_borel_balanced_rate", "vardim_borel_balanced_as_of_summable",
        "vardim_borel_ratio_tendsto", "vardim_borel_reallimit_continuous", "vardim_borel_witness",
        "vardim_borel_gaussian_as_of_summable", "vardim_controlled_as_poly_profiles", "vardim_feedback_forward_rate",
        "vardim_companion_identify", "vardim_stein_direct_necessity", "vardim_stein_monomial_necessity",
        "vardim_counterexample_6a", "vardim_counterexample_6b", "vardim_counterexample_76",
        "vardim_transpose_spike_degree", "vardim_transpose_refocus",
    }


@copied
def _graph(expansion=None, *, heads=None, head_dim=None):
    graph = Graph()
    width = graph.dim("width", width=1)
    scalar = graph.dim("scalar")
    classes = graph.dim("classes")
    ones = graph.expand(graph.input("x", scalar, encoding="dense"), (width,), "ones", new=())
    base = {"width": 8, "scalar": 1, "classes": 2}
    if expansion is not None:
        hidden = graph.dim("hidden", width=1)
        base["hidden"] = expansion * base["width"]
        pre = graph.linear(ones, hidden, "up")
    else:
        group, member_out = graph.dim("heads", width=1), graph.dim("head_dim")
        base.update(heads=heads, head_dim=head_dim)
        pre = graph.grouped(ones, group, member_out, "up")
    post = graph.act(pre, "relu", name="relu")
    out = graph.linear(post, width, "down")
    graph.loss(graph.linear(out, classes, "readout"))
    derivation = derive_for(graph, SGD)
    return graph, base, derivation, parameterize(derivation, SGD, GAUGE)


CASES = [pytest.param({"expansion": d}, id=f"mlp-{d}") for d in (1, 2, 4, 7)] + [
    pytest.param({"heads": h, "head_dim": d}, id=f"heads-{h}-dim-{d}")
    # heads=8 is exactly CDC.Backprop.Stacked (H=input width); the others are supplementary numeric coverage.
    for h, d in ((2, 3), (4, 4), (4, 8), (8, 4))
]


@pytest.mark.parametrize("case", CASES)
def test_rectangular_graph_fanin_and_dimension_ratios(case):
    graph, base, derivation, rules = _graph(**case)
    virtual = 3
    limit = LimitModel(graph, derivation, rules, SGD, base, virtual=virtual, sample=16)
    finite = GraphModel(graph, derivation, rules, Shape(base, {"width": virtual}, {}))
    hidden_base = base.get("hidden", base.get("heads", 1) * base.get("head_dim", 1))
    ratio = hidden_base / base["width"]
    for name, expected_ratio in (("up", ratio), ("down", 1 / ratio)):
        matrix = limit.params[f"{name}__0"]
        assert isinstance(matrix, GrownMatrix)
        result = derivation.params[name]
        multiplier = GAUGE.multiplier(result)
        assert rules[name].multiplier == multiplier
        assert rules[name].init_std == result.sigma - multiplier
        assert matrix.scale.coef == pytest.approx(1)
        assert matrix.scale.exp == 0
        assert matrix.gauss.rho == pytest.approx(expected_ratio)
        assert matrix.c_out / matrix.c_in == pytest.approx(expected_ratio)
        op = graph.tensors[name].producer
        fanin = math.prod(finite.shape.size(graph, d.name) for d in op.param.in_dims)
        assert finite.weight_std(op) == pytest.approx(1 / math.sqrt(fanin))
    if "heads" in base:
        up = limit.params["up__0"]
        assert up.members == base["heads"] * virtual
        assert up.c_out == up.members * base["head_dim"]
        assert finite.params["up__0"].shape == (up.members, base["head_dim"], up.c_in)
