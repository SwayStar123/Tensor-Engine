"""Controls for theorem premises, scalar specialization and axioms."""

import re

import pytest

from tests.lean_runner import ALLOWED_AXIOMS, requires_lean
from tests.primcheck_audit import _certificate_refusal, _coverage, _declaration, _fixture_export, coverage_build
from tests.primcheck_replay import OPS


@requires_lean
def test_real_formula_cannot_replace_primcheck_call(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, "def run (_ : String) : Parser (List Float) := pure []")
    equation = _declaration(dump, OPS + "sqrtAct_real")["statement"]["equation"]
    assert equation["refusal"] == "specialized_parameter"
    assert OPS + "sqrtAct" not in _coverage([dump])[1]


@requires_lean
def test_bundled_hypothesis_cannot_certify_coverage(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem bogus (h : {u : Unit // False}) (dy w : ℝ) :
    gainVjpX dy w = biasAdd dy w := False.elim h.property
example : gainVjpX (2 : ℝ) 3 ≠ biasAdd 2 3 := by norm_num [gainVjpX, biasAdd]
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    assert _declaration(dump, "bogus")["statement"]["equation"]["refusal"]
    covered = _coverage([dump])[1]
    assert OPS + "biasAdd" in covered
    assert OPS + "gainVjpX" not in covered


@requires_lean
@pytest.mark.parametrize("scope,ends", [("section", "end"), ("namespace Ambient", "end Ambient"),
                                        ("namespace Ambient\nsection", "end\nend Ambient")])
def test_rejects_elaborated_ambient_hypotheses(tmp_path, coverage_build, scope, ends):
    dump = _fixture_export(tmp_path, coverage_build, f"""
{scope}
variable (h : False)
include h
theorem bogus (dy w : ℝ) : gainVjpX dy w = biasAdd dy w := False.elim h
{ends}
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    name = "Ambient.bogus" if "namespace" in scope else "bogus"
    assert _declaration(dump, name)["statement"]["equation"]["refusal"] == "prop_premise"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
def test_additional_polymorphic_context_is_refused(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem bogus {α : Type} [Mul α] (h : {u : Unit // False}) (dy w : α) :
    gainVjpX dy w = gainMul w dy := False.elim h.property
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    assert _declaration(dump, "bogus")["statement"]["equation"]["refusal"] == "additional_context"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
@pytest.mark.parametrize("source,axiom", [
    ("axiom bad {α : Type} [Mul α] (u w : α) : gainVjpX u w = gainMul u u\n"
     "theorem bogus {α : Type} [Mul α] (u w : α) : gainVjpX u w = gainMul u u := bad u w", r"bad"),
    ("theorem bogus {α : Type} [Mul α] (u w : α) : gainVjpX u w = gainMul u w :=\n"
     "  have _h : (2 : Nat) + 2 = 4 := by native_decide\n  rfl", r"bogus\._native\.native_decide\.\w+"),
], ids=["declared-axiom", "native-decide"])
def test_nonstandard_axioms_are_refused(tmp_path, coverage_build, source, axiom):
    """The certificate's shape is accepted; only its axiom closure refuses it."""
    dump = _fixture_export(tmp_path, coverage_build, source + """
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    bogus = _declaration(dump, "bogus")
    assert bogus["statement"]["equation"]["refusal"] is None
    extra = set(bogus["axioms"]) - ALLOWED_AXIOMS
    assert extra and all(re.fullmatch(axiom, name) for name in extra), extra
    covered = _coverage([dump])[1]
    assert OPS + "gainMul" in covered
    assert OPS + "gainVjpX" not in covered
    assert _certificate_refusal(bogus, covered).startswith("nonstandard_axioms:")
