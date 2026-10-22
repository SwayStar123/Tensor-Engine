from types import SimpleNamespace

import pytest

from tensor_engine import nondegeneracy as nd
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
