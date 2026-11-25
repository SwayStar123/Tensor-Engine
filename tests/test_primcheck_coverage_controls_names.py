"""Controls for unrelated operations and shadowed names."""

import pytest

from tests.lean_runner import requires_lean
from tests.primcheck_audit import _coverage, _declaration, _fixture_export, coverage_build
from tests.primcheck_replay import OPS


@requires_lean
def test_unknown_rhs_operation_blocks_composition(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
def unknown {α : Type} [Mul α] (u v : α) : α := gainMul u v
theorem certificate {α : Type} [Mul α] (u v : α) : gainVjpX u v = unknown u v := rfl
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    assert _declaration(dump, "certificate")["statement"]["equation"]["refusal"] == "unsupported_rhs_operation:unknown"
    covered = _coverage([dump])[1]
    assert OPS + "gainMul" in covered
    assert OPS + "gainVjpX" not in covered


@requires_lean
def test_polymorphic_decoy_theorem_cannot_certify_shipped_namesake(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
namespace Decoy
def gainVjpX {α : Type} [Add α] (u v : α) : α := biasAdd u v
theorem certificate {α : Type} [Add α] (u v : α) : gainVjpX u v = biasAdd u v := rfl
end Decoy
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    equation = _declaration(dump, "Decoy.certificate")["statement"]["equation"]
    assert equation["lhs"] == "Decoy.gainVjpX"
    assert equation["refusal"] == "unsupported_lhs_operation:Decoy.gainVjpX"
    assert OPS + "biasAdd" in _coverage([dump])[1]
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
@pytest.mark.parametrize("source", [
    """
namespace Decoy
def gainVjpX (x y : Float) := x + y
open TensorEngine.Ops
def dispatch (_ : String) : Parser (List Float) := pure [gainVjpX 2 3]
end Decoy
def run := Decoy.dispatch
""",
    """
namespace Decoy.Ops
def gainVjpX (x y : Float) := x + y
end Decoy.Ops
open Decoy
def run (_ : String) : Parser (List Float) := pure [Ops.gainVjpX 2 3]
""",
    "def run (_ : String) : Parser (List Float) := do\n  let gainVjpX ← float\n  pure [gainVjpX]",
    "def shadow (gainVjpX : Float) : Parser (List Float) := pure [gainVjpX]\ndef run (_ : String) := shadow 2",
    "def unused : Float := gainVjpX 2 3\ndef run (_ : String) : Parser (List Float) := pure []",
    "structure Box where\n  get : Float\ndef run (_ : String) : Parser (List Float) := pure [(Box.mk 2).get]",
    "def run (_ : String) : Parser (List Float) := pure [(some (2.0 : Float)).get (by decide)]",
], ids=["namespace", "opened-namespace", "local-let", "local-binder", "unused", "projection", "receiver"])
def test_rejects_decoys_and_local_shadowing(tmp_path, coverage_build, source):
    dump = _fixture_export(tmp_path, coverage_build, source)
    covered = _coverage([dump])[1]
    assert OPS + "gainVjpX" not in covered
    assert OPS + "Stored.get" not in covered
