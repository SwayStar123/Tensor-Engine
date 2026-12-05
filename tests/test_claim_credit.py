"""The claims' Lean credit the engine reads at runtime (`tensor_engine/claims/credit.py`) is current, and a totality
verdict holds only for the statements Lean judged."""
from dataclasses import replace

from tensor_engine.claims import CLAIMS, credit
from tensor_engine.verification import CREDITED
from tools import formalization_map as fmap


def test_the_credit_file_is_current():
    assert fmap.CREDIT.read_text(encoding="utf-8") == fmap.credit_text(credit.TOTAL), (
        "stale: python -m tools.formalization_map --credit")


def test_only_a_claim_demoted_by_stated_conditions_alone_is_credited_per_ray(monkeypatch):
    """`CONDITIONS` lists a conditional claim's `Stated` conditions; a free-text condition (no derivation states it)
    takes the claim out, so no derivation credits it."""
    name = next(iter(credit.CONDITIONS))
    assert credit.BRIDGES[name] == "conditional" and set(credit.CONDITIONS[name]) <= set(fmap.stated_sites()[0])
    monkeypatch.setitem(CLAIMS, name, replace(CLAIMS[name], conditional_on=("a hypothesis no derivation states",)))
    bridges, _, conditions = fmap.credit_text(credit.TOTAL).partition("CONDITIONS = {")
    assert f"    {name!r}: 'conditional'," in bridges and f"    {name!r}: " not in conditions


def test_a_changed_statement_loses_its_totality_verdict_and_its_credit(monkeypatch):
    name = next(n for n in credit.TOTAL if credit.BRIDGES.get(n) in CREDITED and CLAIMS[n].bounds is None)
    changed = replace(CLAIMS[name], lean_identity=CLAIMS[name].lean_identity + " ∧ True")
    monkeypatch.setitem(CLAIMS, name, changed)
    text = fmap.credit_text(credit.TOTAL)
    assert f"    {name!r}: 'undeclared'," in text and f"    {name!r}: {credit.TOTAL[name]!r}," not in text
