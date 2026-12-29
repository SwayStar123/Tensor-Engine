"""Checks that read the private working docs; this file is not exported."""
import re
import subprocess

import pytest

from tensor_engine.assumptions import GAUSSIAN_SCORE_MOMENT_REGIME, HEAD_AVERAGED_SCORES, SPREAD_ATTENTION_BEYOND_SAMPLE
from tests.test_adam_uniform_constants import _quotes
from tests.test_claims import removed_vocabulary_in
from tests.test_library_api import MAP_COUNT, ROOT
from tests.test_rulelang import single_source_count
from tools.adam_uniform_constants import row
from tools.code_check import BUDGET


def test_no_working_doc_copies_the_formalization_maps_claim_counts():
    """The dated log keeps past counts as history; every other working doc must not copy the map's."""
    for doc in ("docs/findings.md", "docs/formalization.md", "docs/todo.md", "docs/done.md"):
        assert not MAP_COUNT.search(" ".join((ROOT / doc).read_text(encoding="utf-8").split())), doc


def findings_by_date() -> dict[str, str]:
    """{date: the text of that date's entries} of the findings log."""
    out: dict[str, str] = {}
    date = ""
    for line in (ROOT / "docs" / "findings_log.md").read_text(encoding="utf-8").splitlines():
        date = line[3:13] if line.startswith("## ") else date
        out[date] = out.get(date, "") + line + "\n"
    return out


def uncited_budgets(sources: dict[str, str], findings: dict[str, str]) -> list[str]:
    """`path: NAME (measured DATE)` for each `NAME = ...  # budget: ...` (`code_check.BUDGET`) whose cited entry does not
    name it."""
    found = []
    for path, text in sources.items():
        for line in text.splitlines():
            name, _, comment = line.partition("#")
            assignment = re.match(r"\s*([A-Za-z_]\w*)\s*(?::[^=]*)?=", name)
            cited = BUDGET.match("#" + comment)
            if assignment and cited and not re.search(rf"\b{assignment.group(1)}\b", findings.get(cited.group(1), "")):
                found.append(f"{path}: {assignment.group(1)} (measured {cited.group(1)})")
    return found


def test_uncited_budgets_fires_on_an_entry_not_naming_the_budget_and_passes_one_that_does():
    findings = {"2026-11-06": "## 2026-11-06 - the SIGNAL_BUDGET error\n"}
    assert uncited_budgets({"t.py": "SLACK = 0.1  # budget: error (measured 2026-11-06)\n"}, findings) == [
        "t.py: SLACK (measured 2026-11-06)"]
    assert uncited_budgets({"t.py": "SIGNAL_BUDGET = 0.1  # budget: error (measured 2026-11-06)\n"}, findings) == []


def test_every_budget_names_itself_in_its_cited_finding():
    """`code_check` accepts a `# budget:` constant citing the date it was measured; that date's findings entry must name
    the constant."""
    tracked = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split()
    sources = {path: (ROOT / path).read_text(encoding="utf-8") for path in tracked}
    assert uncited_budgets(sources, {}), "no budget found: the scan reads nothing"
    assert not uncited_budgets(sources, findings_by_date())


def test_the_formalization_checklist_states_the_single_source_count():
    checklist = ROOT / "docs" / "formalization.md"
    assert re.search(single_source_count(), checklist.read_text(encoding="utf-8")), "stale single-source count"


def test_the_formalization_checklist_quotes_the_adam_uniform_magnitudes():
    """As `test_adam_uniform_constants.test_quoted_magnitudes` checks the claim's text."""
    _, _, _, _, eta0, _, width = row(1, "0.9", 1)
    assert _quotes("docs/formalization.md", eta0) and _quotes("docs/formalization.md", round(width))


FINDINGS_LOG = ROOT / "docs" / "findings_log.md"
# P42 open §1 (external derivation P42): the hypotheses and quantifiers of the sharp first-step threshold
SPREAD_THRESHOLD_SCOPE = ("beta > 0", "T = 1", "uniformly over realizable normalised Grams", "|l'(0)| <= 1",
                          "a common Lipschitz constant L on l'", "the boundary excluded", "not for each model",
                          "beta <= 0 is not covered", "e_2 = 146")
# P49 (external derivation P49 (30), (58), (76)): the comparison theorem's bound and scope, the counterexample's family
SPREAD_ALL_T_SCOPE = ("theta = eta keys^(2/3)", "zeta_2 = 15", "common L", "gamma >= 3 / (4 T)", "beta = 2/3",
                      "equicorrelated tokens", "rho = 1/2", "eta = 1/100",
                      "K_eff / keys -> 0", "rank <= width", "|l'(0)| <= 1 and a common Lipschitz constant L on l'",
                      "squared targets equal to 1", "0 < delta <= 1", "deterministic limit", "in probability")
# the hypotheses SPREAD_ATTENTION_BEYOND_SAMPLE's readings and its trained persistence rest on (P42 open, P49)
SPREAD_HYPOTHESES = ("every weight in [a/keys, b/keys]", "a score range bounded independently of the scaling axes",
                     "noncancelling", "realizable normalised Grams (PSD, unit diagonal, rank <= width)",
                     "|l'(0)| <= 1 and a common Lipschitz constant L on l'", "converged scores need not spread",
                     "eps > 0 fixed independently of the scaling axes", "sharpness learned through q.k is not covered",
                     "ordinary attention", "frozen tokens", "simultaneous plain SGD", "fixed rate exponent", "fixed T",
                     "are sufficient", "not necessary: identical tokens")
# P42 open §3: the per-entry derivative reading's premise, and the aggregate one K_eff gives (test_spread_attention.py
# executes the counterexample)
DERIVATIVE_PREMISE = ("K_eff = Theta(keys)", "supports only the aggregate reading", "every weight in [a/keys, b/keys]",
                      "p_1 = keys^-1/2, the rest uniform")
# P43 (external derivation P43, items 4, 8, 1, 4): the smallest weight's regimes and scope
SMALLEST_WEIGHT_REGIMES = ("at init, H^(-beta_p + o_P(1))", "(p + 1)^-1 exp(-O_P(ln^k_t H))",
                           "Theta_P(ln^3 H) at t = 1", "Theta_P(ln^5 H) at t = 2", "fixed positions S, d and T",
                           "frozen tokens", "canonical-rate SGD")


def _findings_entry(title_start):
    entries = [entry for entry in FINDINGS_LOG.read_text(encoding="utf-8").split("\n## ") if entry.startswith(title_start)]
    assert len(entries) == 1, title_start
    return " ".join(entries[0].split())


@pytest.mark.parametrize("stated, entry, scope", [
    (None, "2026-11-10 — Spread attention's derivative", SPREAD_THRESHOLD_SCOPE),
    (None, "2026-11-10 — Trained attention at the critical keys rate", SPREAD_ALL_T_SCOPE),
    (None, "2026-11-10 — Spread attention's derivative", DERIVATIVE_PREMISE),
    (HEAD_AVERAGED_SCORES, "2026-11-10 — Uniform head scores are refuted", SMALLEST_WEIGHT_REGIMES)])
def test_pro_results_keep_their_source_scope(stated, entry, scope):
    """The findings entry (and the assumption, where it quotes the result) name each hypothesis and regime of the
    source result. It guards against dropped hypotheses, not wrong values, which the source-anchored lists and the
    review cover."""
    found = _findings_entry(entry)
    assert [s for s in scope if s not in found] == []
    if stated is not None:
        assert [s for s in scope if s not in " ".join(stated.statement.split())] == []


def test_spread_attention_states_its_operative_hypotheses():
    """The premise names the hypotheses a use rests on and cites, by title, the findings that hold the results."""
    text = " ".join(SPREAD_ATTENTION_BEYOND_SAMPLE.statement.split())
    assert [s for s in SPREAD_HYPOTHESES if s not in text] == []
    for title in ("Spread attention's derivative", "Trained attention at the critical keys rate"):
        assert f'"{title}' in text
        _findings_entry(f"2026-11-10 — {title}")


def test_attention_prose_keeps_the_gaussian_head_bound_and_collision_and_calibration_scope():
    """Guard the corrected mathematical scope against reverting to the earlier unconditional prose."""
    from tensor_engine.claims import ATTENTION_SCORE_SCALE_MOMENT
    entry = _findings_entry("2026-11-12 — Gaussian attention moments need a head bound")
    for text in (entry, GAUSSIAN_SCORE_MOMENT_REGIME.statement, ATTENTION_SCORE_SCALE_MOMENT.statement):
        assert "lambda <= s_0" in text and "head_dim > 32 s_0 eventually" in text
    assert "bounded-score Lean theorem does not prove the Gaussian case" in entry
    assert "m ≍ π, P ≍ max(π, 1/d)" in entry
    assert "q_v / T base-point bound remains an explicit assumption" in entry
    assert "No coefficient agreement or separation is claimed" in entry
    claim = ATTENTION_SCORE_SCALE_MOMENT.statement
    assert "exactly E[o_j^2] = sigma_v^2 (m + lambda A)" in claim
    assert "not m + lambda P" in claim and "for every draw" in claim


def test_the_findings_keep_the_budgets_sufficient_not_necessary():
    """The findings record claims.GROWN_STEP_CERTIFICATE's budgets as sufficient, not necessary."""
    summary = next(part for part in (ROOT / "docs" / "findings.md").read_text(encoding="utf-8").split("\n\n")
                   if "grown map near identity" in part)
    log = (ROOT / "docs" / "findings_log.md").read_text(encoding="utf-8")
    entry = log.split("The grown-map near-identity is not given by tested update gains")[1].split("\n## ")[0]
    assert "1/(L√h) is sufficient, not necessary" in summary
    assert "Not necessary" in entry and "sufficient certificates" in entry


def test_the_working_docs_hold_no_removed_vocabulary():
    """The dated findings log keeps the old names as history."""
    assert not removed_vocabulary_in(ROOT / "docs", skip=ROOT / "docs/findings_log.md")


@pytest.mark.parametrize("text, found", [
    ("(P60c)", True), ("p7c 2.3", True), ("P449d Cor 8.2", True), ("P449d's", True), ("p12c's", True), ("p8's B", True),
    ("p8 Lemma 2", True), ("p7 `execution_clip_l1`", True), ("constants as in p8, with", True), ("P448", True),
    ("/-- p8: if f_0 = y", True), ("As in p8 the", True), ("/ p7 execution_clip_l1", True), ("(p8 spends 1/2", True),
    ("d = {p1: 2}", False), ("x[p1: p2]", False), ("(p1 and p2)", False), ("def f(p1: int)", False),
    ("p1 = p2 + 1", False), ("min p1 p2", False), ("f(p3)", False), ("P0.7", False), ("p99 latency", False),
    ("x ** p2", False), ("pPsi", False)])
def test_answer_ids_are_found_in_prose_not_in_code(text, found):
    """The export's answer-id detector (`tools/release_tree.private.py`): ids in prose fire, code and statistics do
    not."""
    from tools.release_tree import private
    assert any(p.search(text) for p in private().TERMS["answer id"]) == found


@pytest.mark.parametrize("text, found", [("(task 41)", True), ("gap G5a", True), ("the gaps G5a, G9", True),
                                         ("a task of 4 tokens", False), ("G5 group", False),
                                         ("gap g1 + g2", False), ("(blind wave 7, N1)", True),
                                         ("break-it pass", True), ("PR #423", True), ("engine finding 9", True),
                                         ("Wave-7 cases", True), ("a square wave", False),
                                         ("the pre-norm PR", False)])
def test_process_labels_are_internal_process(text, found):
    """The export's internal-process detector reads task numbers, gap, wave and review labels, PR and engine-finding
    numbers, not ordinary uses of the words."""
    from tools.release_tree import private
    assert any(p.search(text) for p in private().TERMS["internal process"]) == found


@pytest.mark.parametrize("text, found", [("(findings 2026-11-10)", True), ("findings_log 2026-11-28", True),
                                         ("todo (2026-11-28)", True), ("findings, 2026-10-04", True),
                                         ("findings\n# 2026-11-06", True), ("the findings of 2026", False)])
def test_dated_working_doc_pointers_are_found(text, found):
    """The export reads a dated pointer into a dropped working doc as a blocker."""
    from tools.release_tree import private
    assert any(p.search(text) for p in private().TERMS["dated working-doc pointer"]) == found


@pytest.mark.parametrize("text, found", [("(todo O22)", True), ("owner: todo P0.10.1", True),
                                         ("todo O17(d)", True), ("(todo 10.7)", True), ("todo: P0.14", True),
                                         ("a todo list", False), ("TODO X1", False)])
def test_todo_item_pointers_are_found(text, found):
    """The export reads a pointer to an item of the dropped todo list as a blocker."""
    from tools.release_tree import private
    assert any(p.search(text) for p in private().TERMS["todo item pointer"]) == found
