"""Keep new TensorEngine Lean modules from restoring Mathlib's all-modules umbrella import."""
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1] / "formal" / "TensorEngine"
# Tokens that end a module header: any command after the imports starts with one of these.
COMMANDS = {"def", "theorem", "lemma", "open", "namespace", "section", "variable", "set_option", "noncomputable",
            "universe", "instance", "structure", "inductive", "abbrev", "example", "attribute", "macro", "syntax",
            "private", "protected", "class", "end", "module"}
MATH_SUBSET_IMPORTS = {
    "Mathlib.Basic.Real.Basic",
    "Mathlib.Tactic",
}


def _strip_comments(source):
    """Lean source with line and nested block comments removed."""
    out, depth, i = [], 0, 0
    while i < len(source):
        if source.startswith("/-", i):
            depth, i = depth + 1, i + 2
        elif depth:
            depth, i = (depth - 1, i + 2) if source.startswith("-/", i) else (depth, i + 1)
        elif source.startswith("--", i):
            end = source.find("\n", i)
            i = len(source) if end < 0 else end
        else:
            out.append(source[i])
            i += 1
    return "".join(out)


def _header_imports(source):
    """Return module names from the leading `[public] import A B ...` commands."""
    imports = []
    importing = False
    for token in _strip_comments(source).split():
        if token in ("public", "prelude"):
            continue
        if token == "import":
            importing = True
        elif not importing or token in COMMANDS or not all(p.isidentifier() for p in token.split(".")):
            break
        else:
            imports.append(token)
    return imports


def _imports_mathlib(source):
    """Whether the module header names the all-modules `Mathlib` umbrella itself."""
    return "Mathlib" in _header_imports(source)


@pytest.mark.parametrize("source", [
    "import Mathlib\n", "import Mathlib -- comment\n", "import Mathlib Other.Module\n",
    "import Other.Module Mathlib\n", "import Mathlib", "public import Mathlib\n",
    "import /- nested /- comment -/ -/ Mathlib\n", "import\n  Mathlib\n", "/- -- comment -/\nimport Mathlib\n",
    "prelude\nimport Mathlib\n",
])
def test_broad_import_spellings(source):
    assert _imports_mathlib(source)


@pytest.mark.parametrize("source", [
    "import Mathlib.Data.Real.Basic\n", "-- import Mathlib\n",
    "/- import Mathlib /- nested -/ -/\n", "import Other.Mathlib\n",
    "import Other.Module\ndef s := \"import Mathlib\"\n", "def x := 1\nimport Mathlib\n",
])
def test_narrow_imports_and_comments(source):
    assert not _imports_mathlib(source)


def test_lean_files_use_narrow_mathlib_imports():
    broad = [path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*.lean")
             if _imports_mathlib(path.read_text(encoding="utf-8"))]
    assert not broad, f"direct `import Mathlib` is forbidden; use specific Mathlib modules: {sorted(broad)}"


def test_math_subset_only_has_small_common_imports():
    imports = set(_header_imports((ROOT / "MathSubset.lean").read_text(encoding="utf-8")))
    unexpected = imports - MATH_SUBSET_IMPORTS
    assert not unexpected, (
        "MathSubset is shared by every generated claim; keep analysis and probability imports local: "
        f"{sorted(unexpected)}")


def test_broad_import_has_no_allowlist(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    (tmp_path / "MathSubset.lean").write_text("import Mathlib", encoding="utf-8")
    with pytest.raises(AssertionError, match="direct `import Mathlib` is forbidden"):
        test_lean_files_use_narrow_mathlib_imports()


def test_math_subset_allowlist_rejects_heavy_import(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    (tmp_path / "MathSubset.lean").write_text(
        "import Mathlib.Basic.Real.Basic Mathlib.Probability.Independence.Integration\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="keep analysis and probability imports local"):
        test_math_subset_only_has_small_common_imports()
