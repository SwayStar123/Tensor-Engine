"""The claims' Lean credit the engine reads at runtime (`tensor_engine/claims/credit.py`) is current, and a totality
verdict holds only for the statements Lean judged."""
from dataclasses import replace

from tensor_engine.claims import CLAIMS, credit
from tensor_engine.verification import CREDITED
from tools import formalization_map as fmap


def test_the_credit_file_is_current():
    assert fmap.CREDIT.read_text(encoding="utf-8") == fmap.credit_text(credit.TOTAL), (
        "stale: python -m tools.formalization_map --credit")


def test_a_claim_with_a_fixed_count_theorem_is_credited_per_derivation_only_if_nothing_else_conditions_it(monkeypatch):
    """`FIXED_COUNT` lists the claims with a fixed-count theorem conditional only on their counted regime and the terms'
    moments; another condition takes a claim out."""
    fixed = {name for name, claim in CLAIMS.items() if claim.lean_fixed_count is not None}
    assert set(credit.FIXED_COUNT) == fixed == {"contract_backward_keys", "contract_backward_queries",
                                                 "linear_backward_aligned"}
    name = credit.FIXED_COUNT[0]
    monkeypatch.setitem(CLAIMS, name, replace(CLAIMS[name], conditional_on=("a hypothesis no count gates",)))
    _, _, listed = fmap.credit_text(credit.TOTAL).partition("FIXED_COUNT = (")
    assert f"    {name!r}," not in listed.partition(")")[0]


def test_a_changed_statement_loses_its_totality_verdict_and_its_credit(monkeypatch):
    name = next(n for n in credit.TOTAL if credit.BRIDGES.get(n) in CREDITED and CLAIMS[n].bounds is None)
    changed = replace(CLAIMS[name], lean_identity=CLAIMS[name].lean_identity + " ∧ True")
    monkeypatch.setitem(CLAIMS, name, changed)
    text = fmap.credit_text(credit.TOTAL)
    assert f"    {name!r}: 'undeclared'," in text and f"    {name!r}: {credit.TOTAL[name]!r}," not in text
