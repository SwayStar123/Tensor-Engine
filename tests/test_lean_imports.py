"""Keep TensorEngine Lean modules from restoring Mathlib umbrella imports."""
from pathlib import Path

import pytest

from tests.cached import cache
from tools import lean_imports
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


TACTIC_MODULE = """/- Tactic support. -/
import Mathlib.Tactic.Positivity
macro "scaling_reading" : tactic => `(tactic| ring1)
@[positivity Nat.cast _]
def evalCount : Nat := 0
attribute [simp, bound] Nat.zero_le
attribute [fun_prop] Continuous
local macro "private_tac" : tactic => `(tactic| rfl)
"""


@pytest.mark.parametrize("body,kept", [
    ("theorem t : True := by scaling_reading", True),            # a macro
    ("theorem t : (0 : Nat) <= 1 := by positivity", True),       # a `positivity` extension
    ("theorem t : (0 : Nat) <= 1 := by bound", True),            # an `attribute [bound]` tag
    ("theorem t : Continuous id := by fun_prop", True),          # an `attribute [fun_prop]` registration
    ("theorem t : True := by private_tac", False),               # `local` syntax is not exported
    ("-- scaling_reading\n/- positivity -/\ntheorem t : True := trivial", False),     # only in comments
    ("theorem scaling_reading' : True := by simp [bound]", False),      # other names and simp arguments
])
def test_needed_keeps_tactic_imports_the_source_uses(tmp_path, body, kept):
    """`--write` keeps an import, direct or through another module, whose only use is a tactic, and drops it
    otherwise."""
    sources = {"P.Tactic": TACTIC_MODULE, "P.Mid": "import P.Tactic\ntheorem mid : True := trivial\n",
               "P.User": f"import P.Tactic\n{body}\n", "P.Far": f"import P.Mid\n{body}\n"}
    paths = {}
    for module, text in sources.items():
        paths[module] = tmp_path / f"{module}.lean"
        paths[module].write_text(text, encoding="utf-8")
    dump = tmp_path / "uses.txt"
    dump.write_text("".join(f"{name}\t{module}\t2\t2\t\t\n" for name, module in
                            [("evalCount", "P.Tactic"), ("mid", "P.Mid"), ("t", "P.User"), ("t'", "P.Far")]),
                    encoding="utf-8")
    graph = {"P.Tactic": [], "P.Mid": ["P.Tactic"], "P.User": ["P.Tactic"], "P.Far": ["P.Mid"]}
    reach = {"P.Tactic": {"P.Tactic"}, "P.Mid": {"P.Mid", "P.Tactic"}, "P.User": {"P.User", "P.Tactic"},
             "P.Far": {"P.Far", "P.Mid", "P.Tactic"}}
    need = lean_imports.needed(lean_imports.Uses(dump), paths, graph, reach.__getitem__)
    assert need["P.User"] == ({"P.Tactic"} if kept else set())
    assert need["P.Far"] == ({"P.Mid"} if kept else set())
    assert need["P.Mid"] == ({"P.Tactic"} if kept else set())


def test_needed_keeps_the_home_of_a_declaration_an_attribute_command_tags(tmp_path):
    """An `attribute [...] name` command records no declaration use: its names' homes stay imported."""
    sources = {"P.Decl": "theorem tagged : True := trivial\n", "P.Other": "theorem other : True := trivial\n",
               "P.User": "import P.Decl\nimport P.Other\nattribute [simp] other'\nattribute [simp]\n  tagged\n"}
    paths = {}
    for module, text in sources.items():
        paths[module] = tmp_path / f"{module}.lean"
        paths[module].write_text(text, encoding="utf-8")
    dump = tmp_path / "uses.txt"
    dump.write_text("tagged\tP.Decl\t1\t1\t\t\nother\tP.Other\t1\t1\t\t\n", encoding="utf-8")
    graph = {"P.Decl": [], "P.Other": [], "P.User": ["P.Decl", "P.Other"]}
    reach = {"P.Decl": {"P.Decl"}, "P.Other": {"P.Other"}, "P.User": {"P.User", "P.Decl", "P.Other"}}
    assert lean_imports.needed(lean_imports.Uses(dump), paths, graph, reach.__getitem__)["P.User"] == {"P.Decl"}
