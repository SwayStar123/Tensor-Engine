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


def test_survey_rejects_an_uncited_init_row(monkeypatch):
    table = nd.attains_table()
    del table[("linear", "forward", "linear_init_forward", 0, "factor+sigma+x0")]
    monkeypatch.setattr(survey.nd, "attains_table", lambda: table)

    with pytest.raises(
        DerivationError,
        match=r"mlp2_relu/sgd: W_in sigma\[W_in\] @ width row 0: init witness row has status uncited",
    ):
        survey.survey(include_frontier=False, selected={"mlp2_relu"})


def test_targeted_normalized_residual_results_count_concrete_rows():
    blocked = survey.survey(
        include_frontier=False,
        selected={"deep_normalized_alpha_half", "deep_normalized_logit"},
    )
    normalized = {
        identity
        for (_, claims, _), identities in blocked.items()
        if ("normalized_residual_forward", 0) in claims
        for identity in identities
    }

    optimizers = ("adam", "hyperp", "muon", "ngpt", "sgd")
    rows = [("W_down", "mu[W_down] @ width"), ("W_down", "sigma[W_down] @ width"),
            ("W_up", "mu[W_up] @ depth"), ("W_up", "mu[W_up] @ width"), ("W_up", "sigma[W_up] @ width"),
            ("step_mlp", "mu[step_mlp] @ depth"), ("step_mlp", "mu[step_mlp] @ width"),
            ("unembed", "mu[unembed] @ depth"), ("unembed", "mu[unembed] @ width")]
    # the depth-coherence split cleared mu[W_down] @ depth (blocked before it); the rest of its 10 rows stay blocked
    assert {identity[:3] for identity in normalized if identity[0].startswith("deep_normalized_alpha_half/")} == {
        (f"deep_normalized_alpha_half/{optimizer}", parameter, row) for optimizer in optimizers
        for parameter, row in rows}
    assert sum(identity[0].startswith("deep_normalized_logit/") for identity in normalized) == 65
    assert all(len(identity) == 4 for identity in normalized)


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
