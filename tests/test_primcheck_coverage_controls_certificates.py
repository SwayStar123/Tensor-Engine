"""Controls for specialized and otherwise inadmissible certificates."""

import pytest

from tests.lean_runner import requires_lean
from tests.primcheck_audit import _certificate_refusal, _coverage, _declaration, _fixture_export, coverage_build
from tests.primcheck_replay import OPS


@requires_lean
def test_constructed_arithmetic_instances_cannot_certify_coverage(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem bogus (u v : ℝ) :
    @gainVjpX ℝ ⟨fun _ _ => (0 : ℝ)⟩ u v =
    @biasAdd ℝ ⟨fun _ _ => (0 : ℝ)⟩ u v := rfl
example : gainVjpX (2 : ℝ) 3 ≠ biasAdd 2 3 := by norm_num [gainVjpX, biasAdd]
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    assert _declaration(dump, "bogus")["statement"]["equation"]["refusal"] == "specialized_parameter"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
def test_constructed_instances_are_refused_with_an_abstract_scalar(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem bogus {α : Type} (u v : α) :
    @gainVjpX α ⟨fun _ _ => u⟩ u v = @biasAdd α ⟨fun _ _ => u⟩ u v := rfl
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    assert _declaration(dump, "bogus")["statement"]["equation"]["refusal"] == "specialized_parameter"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
def test_constructed_rhs_instances_are_not_erased(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem certificate {α : Type} [Mul α] (u v : α) :
    gainVjpX u v = @gainMul α ⟨fun x y => x * y⟩ u v := rfl
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    assert _declaration(dump, "certificate")["statement"]["equation"]["refusal"] == "unsupported_rhs_operation:Mul.mk"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
@pytest.mark.parametrize("lhs,rhs,proof,refusal", [
    ("gainVjpX (id u) w", "gainMul u w", "rfl", "specialized_parameter"),
    ("gainVjpX u u", "gainMul u u", "rfl", "repeated_parameter"),
    ("gainVjpX u w", "gainVjpX u w", "rfl", f"uncovered_rhs:['{OPS}gainVjpX']"),
    ("gainVjpX u w", "gainMul u w", "sorry", "unfinished_proof"),
])
def test_specialized_circular_and_unfinished_certificates_are_refused(
        tmp_path, coverage_build, lhs, rhs, proof, refusal):
    dump = _fixture_export(tmp_path, coverage_build, f"""
theorem bogus {{α : Type}} [Mul α] (u w : α) : {lhs} = {rhs} := by {proof}
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    covered = _coverage([dump])[1]
    assert OPS + "gainVjpX" not in covered
    declarations = {d["name"]: d for d in dump["declarations"]}
    assert _certificate_refusal(declarations["bogus"], covered) == refusal
