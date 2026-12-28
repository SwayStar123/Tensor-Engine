"""The claims' Lean credit the engine reads at runtime (`tensor_engine/claims/credit.py`) is current, a totality
verdict holds only for the statements Lean judged, and the check of the core's credit table (`#check_credits`)
refuses planted faults."""
from dataclasses import replace

import pytest

from tensor_engine.claims import CLAIMS, credit
from tensor_engine.verification import CREDITED
from tests.lean_runner import failure, lake, lean_file, requires_lean
from tools import formalization_map as fmap


@pytest.mark.generated("claim credit")
def test_the_credit_file_is_current():
    assert fmap.CREDIT.read_text(encoding="utf-8") == fmap.credit_text(credit.TOTAL), (
        "stale: python -m tools.formalization_map --credit")


def test_a_changed_statement_loses_its_totality_verdict_and_its_credit(monkeypatch):
    name = next(n for n in credit.TOTAL if credit.BRIDGES.get(n) in CREDITED and CLAIMS[n].bounds is None)
    changed = replace(CLAIMS[name], lean_identity=CLAIMS[name].lean_identity + " ∧ True")
    monkeypatch.setitem(CLAIMS, name, changed)
    text = fmap.credit_text(credit.TOTAL)
    assert f"    {name!r}: 'undeclared'," in text and f"    {name!r}: {credit.TOTAL[name]!r}," not in text


PLANTED = """import TensorEngine.Proofs.Core.CreditCheck
open Lean Elab Command TensorEngine.Core.CreditCheck
def plantedStatement : Prop := True
theorem plantedClean : plantedStatement := trivial
theorem plantedSorry : plantedStatement := sorry
theorem plantedOther : True := trivial
def plantedDef : plantedStatement := trivial
axiom plantedAxiom : plantedStatement
theorem plantedAxiomUse : plantedStatement := plantedAxiom
run_cmd do
  let planted := [(`plantedClean, false), (`plantedSorry, true), (`plantedOther, true), (`plantedMissing, true),
    (`plantedDef, true), (`plantedAxiomUse, true)]
  for (thm, faulty) in planted do
    if (← fault thm `plantedStatement).isSome != faulty then throwError "{thm}: fault {!faulty}"
"""


@requires_lean
def test_the_credit_table_check_refuses_a_sorry_an_axiom_a_def_another_statement_and_a_missing_theorem(tmp_path):
    """`#check_credits` (in `TensorEngine.lean`, built by `lake build`) passes a theorem of its statement from the
    standard axioms and faults each planted one."""
    assert lake("build", "TensorEngine.Proofs.Core.CreditCheck").returncode == 0
    (tmp_path / "Planted.lean").write_text(PLANTED, encoding="utf-8")
    done = lean_file(tmp_path / "Planted.lean")
    assert done.returncode == 0, failure(done)
