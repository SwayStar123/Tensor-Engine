"""Keep TensorEngine Lean modules from restoring Mathlib umbrella imports."""
from pathlib import Path

import pytest

from tests.cached import cache
from tools.lean_import_closure import LeanImport, import_commands, imports


ROOT = Path(__file__).resolve().parents[1] / "formal" / "TensorEngine"


BROAD_MATHLIB_IMPORTS = {
    "Mathlib",
    "Mathlib.Analysis",
    "Mathlib.MeasureTheory",
    "Mathlib.Probability",
    "Mathlib.Tactic",
}
MAX_DIRECT_MATHLIB_IMPORTS = 17


def _imports_mathlib(source):
    """Whether the module header names a forbidden Mathlib umbrella."""
    return not BROAD_MATHLIB_IMPORTS.isdisjoint(imports(source))


@pytest.mark.parametrize("source", [
    "import Mathlib\n", "import Mathlib -- comment\n", "import Mathlib Other.Module\n",
    "import Other.Module Mathlib\n", "import Mathlib", "public import Mathlib\n",
    "import /- nested /- comment -/ -/ Mathlib\n", "import\n  Mathlib\n", "/- -- comment -/\nimport Mathlib\n",
])
def test_broad_import_spellings(source):
    assert _imports_mathlib(source)


@pytest.mark.parametrize("module", (
    "Mathlib.Analysis", "Mathlib.MeasureTheory", "Mathlib.Probability", "Mathlib.Tactic",
))
def test_qualified_mathlib_umbrellas_are_broad(module):
    assert _imports_mathlib(f"import {module}\n")


@pytest.mark.parametrize("source", [
    "import Mathlib.Data.Real.Basic\n", "import Mathlib.Tactic.Ring\n", "-- import Mathlib\n",
    "/- import Mathlib /- nested -/ -/\n", "import Other.Mathlib\n",
    "import Other.Module\ndef s := \"import Mathlib\"\n", "def x := 1\nimport Mathlib\n",
])
def test_narrow_imports_and_comments(source):
    assert not _imports_mathlib(source)


@cache
def _module_imports(root):
    return {path.relative_to(root).as_posix(): imports(path.read_text(encoding="utf-8"))
            for path in root.rglob("*.lean")}


def test_lean_files_use_narrow_mathlib_imports():
    broad = [path for path, modules in _module_imports(ROOT).items() if not BROAD_MATHLIB_IMPORTS.isdisjoint(modules)]
    assert not broad, f"forbidden Mathlib umbrella imports: {broad}"


def test_lean_files_limit_direct_mathlib_imports():
    excessive = {
        path: mathlib_imports
        for path, modules in _module_imports(ROOT).items()
        if len(mathlib_imports := [module for module in modules if module.startswith("Mathlib.")])
        > MAX_DIRECT_MATHLIB_IMPORTS
    }
    assert not excessive, f"too many direct Mathlib imports (limit {MAX_DIRECT_MATHLIB_IMPORTS}): {excessive}"


def test_math_subset_broad_import_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    (tmp_path / "MathSubset.lean").write_text("import Mathlib", encoding="utf-8")
    with pytest.raises(AssertionError, match="forbidden Mathlib umbrella imports"):
        test_lean_files_use_narrow_mathlib_imports()


def test_direct_mathlib_import_ceiling_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    modules = " ".join(f"Mathlib.Data.Nat.{name}" for name in (
        "Basic", "Bits", "Choose.Basic", "Choose.Central", "Choose.Sum", "Factorial.Basic", "GCD.Basic",
        "Interval", "Lattice", "Log", "Order.Basic", "Pairing", "Prime.Basic", "Prime.Factorial", "Prime.Finite", "Prime.Infinite", "Prime.NormNum", "Prime.FourSquares",
    ))
    (tmp_path / "Crowded.lean").write_text(f"import {modules}\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="too many direct Mathlib imports"):
        test_lean_files_limit_direct_mathlib_imports()


def test_import_commands_report_public_flag_and_skip_modifiers():
    source = "module\npublic import A -- c\nmeta import B\nimport all C D\n/- import E -/\ndef x := 1\nimport F\n"
    assert import_commands(source) == (LeanImport("A", True), LeanImport("B", False), LeanImport("C", False),
                                       LeanImport("D", False))
