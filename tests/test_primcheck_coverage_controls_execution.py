"""Controls for terms that do not reach observable execution."""

import pytest

from tests.lean_runner import requires_lean
from tests.primcheck_audit import _coverage, _declaration, _fixture_export, _reachable, coverage_build
from tests.primcheck_replay import OPS, _export


@requires_lean
@pytest.mark.parametrize("source", [
    """
def helper (_ : gainVjpX (2 : Float) 3 = gainVjpX 2 3) : Parser (List Float) := pure []
def run (_ : String) : Parser (List Float) := helper rfl
""",
    """
def helper (_ : Type) : Parser (List Float) := pure []
def run (_ : String) : Parser (List Float) := helper {x : Float // gainVjpX x 3 = x}
""",
    """
def run (_ : String) : Parser (List Float) :=
  let h : gainVjpX (2 : Float) 3 = gainVjpX 2 3 := rfl
  let helper (_ : gainVjpX (2 : Float) 3 = gainVjpX 2 3) : Parser (List Float) := pure []
  helper h
""",
], ids=["proof-argument", "type-argument", "local-proof"])
def test_erased_arguments_do_not_earn_executable_coverage(tmp_path, coverage_build, source):
    dump = _fixture_export(tmp_path, coverage_build, source)
    declarations = {d["name"]: d for d in dump["declarations"]}
    assert OPS + "gainVjpX" in _reachable(declarations, {"run"}, proofs=True)
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
@pytest.mark.parametrize("source", [
    """
def ignore (_ : Float → Float) : Parser (List Float) := pure []
def run (_ : String) : Parser (List Float) := ignore (fun x => gainVjpX x 3)
""",
    """
@[noinline] def discard (_ : Float) : Float := 5
def run (_ : String) : Parser (List Float) := pure [discard (gainVjpX 2 3)]
""",
    """
def run (op : String) : Parser (List Float) :=
  pure [if op == "unqueried" then gainVjpX 2 3 else 5]
""",
    """
def run (_ : String) : Parser (List Float) :=
  let y := gainVjpX 2 3
  pure [y - y]
""",
], ids=["uncalled-lambda", "discarded-result", "unqueried-branch", "cancelled-result"])
def test_references_without_observable_execution_do_not_earn_coverage(tmp_path, coverage_build, source):
    dump = _fixture_export(tmp_path, coverage_build, source)
    assert OPS + "gainVjpX" in _declaration(dump, "run")["body"]
    assert OPS + "gainVjpX" not in _coverage([dump])[1]
    refusal = next(item for item in dump["observations"]["refusals"] if item["op"] == OPS + "gainVjpX")
    assert refusal["reason"] == "no_observable_mutation"


@requires_lean
def test_uncalled_main_dispatch_is_refused(tmp_path, coverage_build):
    _, modules = coverage_build
    with pytest.raises(AssertionError, match="unsupported_primcheck_main"):
        _export(tmp_path, modules, """
open TensorEngine.Ops PrimCheck
def run (_ : String) : Parser (List Float) := pure [gainVjpX 2 3]
def ignore (_ : IO Unit) : IO Unit := pure ()
def main : IO Unit := ignore (mainWith run)
""")
