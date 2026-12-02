from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, derive_for, nondegeneracy as nd
from tensor_engine.assumptions import INIT_STREAM_BRANCH_ORTHOGONALITY
from tensor_engine.claims import attainment
from tensor_engine.model_zoo import models as M
from tensor_engine.solve import DerivationError
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tools import positivity_init_survey as survey


def test_survey_corpus_matches_derivation_and_frontier_suites():
    from experiments.frontier_rules import cases as frontier_cases

    derivation = {(model, optimizer) for model in GRAPHS for optimizer in OPTIMIZERS}
    frontier = {(f"frontier:{model}", optimizer) for model, optimizer in frontier_cases()}
    enumerated = {(model, optimizer) for model, optimizer, _, _, _ in survey.cases(True)}

    assert enumerated == derivation | frontier
    # the frontier suite's replicas (`frontier_rules.cases`: the head-wise V4.1 traces only, its derivation unfinished)
    assert survey.case_names() == set(GRAPHS) | {f"frontier:{model}" for model, _ in frontier_cases()}


def test_survey_uses_the_init_rows_forward_direction():
    forward = attainment.Key("norm", "forward", "rms_norm_output", 0, "1")
    delta = attainment.Key("norm", "delta", "rms_norm_output", 0, "1")
    row = nd.RowInfo(0, "term of F[norm]", "init", "F", "norm", "norm", "norm", True,
                     cites=((attainment.Reading(((forward,),), frozenset({"r"})),),))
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


def test_normalized_residual_init_rows_report_width_limit_orthogonality():
    """The graph establishes the residual's structural side conditions and the lower bound reads the width limit."""
    table = nd.attains_table()
    rows = {"deep_normalized_alpha_half": [], "deep_normalized_logit": []}
    for model in rows:
        for optimizer, descriptor in OPTIMIZERS.items():
            _, _, _, reports = nd.nondegeneracy(
                lambda: derive_for(GRAPHS[model](), descriptor, init_independent_of=("depth",)))
            for report in reports:
                for target, witnesses in report.witness.items():
                    for witness in witnesses:
                        if witness.row.cls != "init":
                            continue
                        assert witness.status in ("attained", "conditional")
                        if ("normalized_residual_forward", 0) in {(key.source, key.index) for key in witness.row.cited}:
                            rows[model].append((optimizer, report.name, target, witness))
    pinned = [("W_down", "mu[W_down] @ width"), ("W_down", "sigma[W_down] @ width"),
              ("W_up", "mu[W_up] @ depth"), ("W_up", "mu[W_up] @ width"), ("W_up", "sigma[W_up] @ width"),
              ("step_mlp", "mu[step_mlp] @ depth"), ("step_mlp", "mu[step_mlp] @ width"),
              ("unembed", "mu[unembed] @ depth"), ("unembed", "mu[unembed] @ width")]
    assert sorted(found[:3] for found in rows["deep_normalized_alpha_half"]) == sorted(
        (optimizer, parameter, target) for optimizer in OPTIMIZERS for parameter, target in pinned)
    assert len(rows["deep_normalized_logit"]) == 65
    for *_, witness in rows["deep_normalized_alpha_half"] + rows["deep_normalized_logit"]:
        assert witness.row.op_kind == "residual"
        assert witness.row.op in {"res_attn", "res_mlp"}
        assert witness.row.holds == {"orthogonal inputs", "constant step", "renormalised inputs"}
        basis = f"normalized_residual_forward_lower given {INIT_STREAM_BRANCH_ORTHOGONALITY.name}"
        assert (witness.status, witness.basis) == ("conditional", [basis])
        assert survey.blocker(witness.row, table)[2] == (basis,)


def _zero_embed():
    graph = M.deep_transformer(stream="normalized", logit_scale=True)
    graph.params["embed"].zero_init = True
    return graph


@pytest.mark.parametrize("graph", [
    lambda: M.deep_transformer(stream="normalized", logit_scale=True, tied_depth=True), _zero_embed],
    ids=["tied_depth", "zero_embed"])
def test_normalized_residual_init_rows_stay_blocked_without_derived_side_conditions(graph):
    """Weights shared across depth leave no per-layer sign flip, and a zero-init embedding leaves the stream (and so
    every branch) identically zero at init: in either case the stream / branch orthogonality and the renormalised
    inputs are not derived, nor therefore the stream's lower bound over depth (`normalized_residual_forward_lower`'s
    a <= ms(x_0), a <= ms(b_l) fail for x_0 = norm(0) = 0)."""
    derivation, _, _, reports = nd.nondegeneracy(lambda: derive_for(graph(), ADAM, init_independent_of=("depth",)))
    assert "init stream/branch orthogonality" not in {s.name for s in derivation.stated}
    rows = [w for report in reports for ws in report.witness.values() for w in ws if w.row.cls == "init"
            and ("normalized_residual_forward", 0) in {(key.source, key.index) for key in w.row.cited}]
    assert rows
    for witness in rows:
        assert witness.row.holds == {"constant step"}
        assert witness.status == "upper_only"
        assert witness.basis == ["normalized_residual_forward#0: normalized_residual_forward_lower needs orthogonal "
                                 "inputs, renormalised inputs, not derived from the graph for this op"]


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
        return SimpleNamespace(issues=["deliberate issue"], unresolved=["deliberate issue"]), None, None, []

    monkeypatch.setattr(survey.nd, "nondegeneracy", issue)
    with pytest.raises(DerivationError, match="mlp2_relu/sgd: deliberate issue"):
        survey.survey(include_frontier=False, selected={"mlp2_relu"})


def test_survey_does_not_hide_unexpected_errors(monkeypatch):
    def fail(_derive):
        raise RuntimeError("deliberate programming error")

    monkeypatch.setattr(survey.nd, "nondegeneracy", fail)
    with pytest.raises(RuntimeError, match="deliberate programming error"):
        survey.survey(include_frontier=False, selected={"mlp2_relu"})


def test_pretrained_grown_init_rows_cite_their_update_action(monkeypatch):
    """A pretrained weight's grown part acts on its input as an update of that size (`rules.forward`); the LP holds
    the grown scale at its pinned value, so W_o's and W_down's rows read as their input's own scale. They cite the
    update action's gain (upper_only: the accumulated updates are a training statement), not an uncited passthrough,
    and pick exactly one role of it."""
    expected = {"sgd": "aligned_update_action", "adam": "sign_update_coherence", "muon": "flat_update_action",
                "hyperp": "flat_update_action", "ngpt": "sign_update_coherence"}
    nondegeneracy = nd.nondegeneracy
    adam_reports = []

    def capture(run):
        result = nondegeneracy(run)
        if result[0].eps_sized is ADAM:
            adam_reports.append(result[3])
        return result

    monkeypatch.setattr(survey.nd, "nondegeneracy", capture)
    blocked = survey.survey(include_frontier=False, selected={"pretrained_deep"})
    assert {key[:2] for key in blocked} == {("linear", ((claim, 0),)) for claim in expected.values()}
    assert all(all("what training added for a pretrained one" in reason for reason in key[2]) for key in blocked)
    assert {label.split("/")[1] for found in blocked.values() for label, *_ in found} == set(expected)
    table = nd.attains_table()
    (reports,) = adam_reports
    rows = [w.row for report in reports for ws in report.witness.values() for w in ws
            if w.row.cls == "init" and w.row.owner in ("W_o", "W_down") and w.status == "upper_only"]
    assert rows
    for row in rows:
        assert row.cited == (("linear", "forward", "sign_update_coherence", 0, "factor+gain+grown+x0"),)
        assert row.cited[0] in table
