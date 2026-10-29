from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, derive_for, nondegeneracy as nd
from tensor_engine.solve import DerivationError
from tools import positivity_init_survey as survey


def test_survey_corpus_matches_derivation_and_frontier_suites():
    from experiments.models.frontier import REPLICAS
    from tests.derivation_grid import GRAPHS, OPTIMIZERS
    from experiments.frontier_rules import cases as frontier_cases

    derivation = {(model, optimizer) for model in GRAPHS for optimizer in OPTIMIZERS}
    frontier = {(f"frontier:{model}", optimizer) for model, optimizer in frontier_cases()}
    enumerated = {(model, optimizer) for model, optimizer, _, _, _ in survey.cases(True)}

    assert enumerated == derivation | frontier
    assert survey.case_names() == set(GRAPHS) | {f"frontier:{model}" for model in REPLICAS}


def test_survey_uses_the_init_rows_forward_direction():
    row = nd.RowInfo(0, "term of F[norm]", "init", "F", "norm", "norm", "norm", True,
                     claims=(nd.ClaimRef("rms_norm_output", 0, "term"),))
    forward = ("norm", "forward", "rms_norm_output", 0)
    delta = ("norm", "delta", "rms_norm_output", 0)
    table = {forward: ("lower", "forward lower"), delta: ("upper_only", "delta upper")}

    assert survey.blocker(row, table) is None
    table[forward] = ("upper_only", "forward upper")
    assert survey.blocker(row, table) == (
        "norm", (("rms_norm_output", 0),), ("rms_norm_output#0: forward upper",))


def test_survey_rejects_an_uncited_init_row(monkeypatch):
    table = nd.attains_table()
    del table[("linear", "forward", "linear_init_forward", 0, "factor+sigma+x0")]
    monkeypatch.setattr(survey.nd, "attains_table", lambda: table)

    with pytest.raises(
        DerivationError,
        match=r"mlp2_relu/sgd: W_in sigma\[W_in\] @ width row 0: init witness row has status uncited",
    ):
        survey.survey(include_frontier=False, selected={"mlp2_relu"})


def test_normalized_residual_init_rows_are_attained_for_the_structural_reason():
    """The 50 + 65 init witness rows citing the nGPT residual's unit RMS (normalized_residual_forward#0) are attained by
    `normalized_residual_forward_lower`, whose side conditions each residual op derives from the graph."""
    from tests.derivation_grid import GRAPHS, OPTIMIZERS

    table = nd.attains_table()
    rows = {"deep_normalized_alpha_half": [], "deep_normalized_logit": []}
    for model in rows:
        for descriptor in OPTIMIZERS.values():
            _, _, _, reports = nd.nondegeneracy(
                lambda: derive_for(GRAPHS[model](), descriptor, init_independent_of=("depth",)))
            for witness in (w for report in reports for ws in report.witness.values() for w in ws):
                if witness.row.cls != "init":
                    continue
                assert survey.blocker(witness.row, table) is None      # no init row of these models is blocked
                if ("normalized_residual_forward", 0) in {(ref.claim, ref.term) for ref in witness.row.cited}:
                    rows[model].append(witness)
    assert {model: len(found) for model, found in rows.items()} == {
        "deep_normalized_alpha_half": 50, "deep_normalized_logit": 65}
    for witness in rows["deep_normalized_alpha_half"] + rows["deep_normalized_logit"]:
        assert witness.row.op_kind == "residual"
        assert witness.row.holds == {"orthogonal inputs", "constant step", "renormalised inputs"}
        assert (witness.status, witness.basis) == ("attained", ["normalized_residual_forward_lower"])


def test_normalized_residual_init_rows_stay_blocked_without_a_per_layer_source():
    """Weights shared across depth leave no per-layer sign flip: the stream / branch orthogonality is not derived."""
    from tensor_engine.model_zoo import models as M

    graph = M.deep_transformer(stream="normalized", logit_scale=True, tied_depth=True)
    _, _, _, reports = nd.nondegeneracy(lambda: derive_for(graph, ADAM, init_independent_of=("depth",)))
    rows = [w for report in reports for ws in report.witness.values() for w in ws
            if w.row.cls == "init" and ("normalized_residual_forward", 0) in {(r.claim, r.term) for r in w.row.cited}]
    assert rows
    for witness in rows:
        assert witness.row.holds == {"constant step", "renormalised inputs"}
        assert witness.status == "upper_only"
        assert witness.basis == ["normalized_residual_forward#0: normalized_residual_forward_lower needs orthogonal "
                                 "inputs, not derived from the graph for this op"]


def test_survey_rejects_unknown_selected_model():
    with pytest.raises(ValueError, match="unknown models: typo"):
        survey.survey(selected={"typo"})


def test_survey_fails_if_a_derivation_is_excluded(monkeypatch):
    def fail(_derive):
        raise DerivationError("deliberate derivation failure")

    monkeypatch.setattr(survey.nd, "nondegeneracy", fail)
    with pytest.raises(DerivationError, match="mlp2_relu/sgd: deliberate derivation failure"):
        survey.survey(include_frontier=False, selected={"mlp2_relu"})


def test_survey_fails_if_a_derivation_reports_issues(monkeypatch):
    def issue(_derive):
        return SimpleNamespace(issues=["deliberate issue"]), None, None, []

    monkeypatch.setattr(survey.nd, "nondegeneracy", issue)
    with pytest.raises(DerivationError, match="mlp2_relu/sgd: deliberate issue"):
        survey.survey(include_frontier=False, selected={"mlp2_relu"})


def test_survey_does_not_hide_unexpected_errors(monkeypatch):
    def fail(_derive):
        raise RuntimeError("deliberate programming error")

    monkeypatch.setattr(survey.nd, "nondegeneracy", fail)
    with pytest.raises(RuntimeError, match="deliberate programming error"):
        survey.survey(include_frontier=False, selected={"mlp2_relu"})
