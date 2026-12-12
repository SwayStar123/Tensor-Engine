"""Regression tests for Lean incremental rebuild size and import precision."""
from pathlib import Path

import pytest

from tests.lean_runner import failure, lake, requires_lean
from tools import lean_imports
from tools.lean_import_closure import strip_comments
from tools.lean_import_graph import import_graph, rebuild_line_counter, reverse_dependents, reverse_imports

FORMAL = Path(__file__).parents[1] / "formal"
# Rebuild sizes in source lines (the module and its transitive importers: what Lake re-elaborates; splitting a file
# adds modules, not lines), rounded up to the next thousand. Measured 2026-11-20 on master / with the HDEPTH producer
# (`Proofs/TrainedDeep/Flow.lean`, a reader of the executed norm): 29473 / 29482 (Rules.Model), 32053 / 32062
# (Rules.Forward), 32774 / 32783 (Rules.Delta), 2494 / 2494 (Rules.Backward), 44462 / 45045 (Ops.Norm); a generated
# claim file's at most 22567 / 23150 (Generated.Norm). With PNInitHolder at Gaussian init (`TrainedDeep/Init*`,
# `GaussShift`, `BallHolder`, `Witness7`): 47845 (Ops.Norm), 25734 (Generated.Norm); with HORTH at Gaussian init
# (`HorthGauss`): 48166, 26055; the others within budget. On train v43's head (#372's generated `TrainedDeep` claims):
# 29748, 32329, 33046 (Rules.Delta), 2496, 48209; 26096. With `paramActivation` out of `Rules.Model`
# (`Rules/ParamActivation.lean`, so `Proofs/RuleCheck/Param.lean` no longer imports `Rules.Delta`): 29431, 32012, 32729.
# With the derivation certificate checker and its proofs (`Core/Cert.lean`, `Core/Linear.lean`, `Proofs/Core/Cert.lean`,
# `Proofs/Core/Replay.lean`; 2026-12-09): 30012, 32599, 33317, 2500, 48915. With the checker's recipe-row proofs, its
# model-free parts out of `Core/Cert.lean` (`Core/CertData.lean`, `Core/Attained.lean`, `Core/Verdict.lean`) and its
# axiom checks out of `Proofs/Core/Axioms.lean` (`Proofs/Core/CertAxioms.lean`; 2026-12-11): 30182, 32769, 33487
# (Rules.Delta, 13 under budget), 2505, 48920; 26222 (Generated.Norm). With the propagation share's coverage (#727)
# and the scale ops' protocol out of `Core/Api.lean` (`Core/ScaleApi.lean`): 30146, 32743, 33451, 2505, 48920;
# 26222 (Generated.Norm).
BUDGETS = {"TensorEngine.Rules.Model": 31000, "TensorEngine.Rules.Forward": 33000, "TensorEngine.Rules.Delta": 33500,
           "TensorEngine.Rules.Backward": 3000, "TensorEngine.Ops.Norm": 49000}
GENERATED_BUDGET = 27000


def test_transitive_reverse_dependents(tmp_path: Path):
    package = tmp_path / "TensorEngine"
    package.mkdir()
    (package / "Leaf.lean").write_text("", encoding="utf-8")
    (package / "Middle.lean").write_text("import TensorEngine.Leaf\n", encoding="utf-8")
    (package / "Other.lean").write_text("import Mathlib\n", encoding="utf-8")
    (tmp_path / "TensorEngine.lean").write_text("import TensorEngine.Middle\nimport TensorEngine.Other\n",
                                                encoding="utf-8")
    paths, graph = import_graph(tmp_path)
    reverse = reverse_imports(graph)
    assert paths["TensorEngine.Leaf"] == package / "Leaf.lean"
    assert reverse_dependents(reverse, "TensorEngine.Leaf") == {"TensorEngine.Middle", "TensorEngine"}
    assert reverse_dependents(reverse, "TensorEngine.Other") == {"TensorEngine"}
    count_lines = rebuild_line_counter(paths, reverse)
    assert count_lines("TensorEngine.Leaf") == 3      # Leaf 0, Middle 1, TensorEngine 2


def test_import_graph_accepts_lean_import_forms(tmp_path: Path):
    package = tmp_path / "TensorEngine"
    package.mkdir()
    for name in ("Plain", "Public", "Meta", "All"):
        (package / f"{name}.lean").write_text("", encoding="utf-8")
    (package / "Root.lean").write_text(
        "import TensorEngine.Plain\npublic import TensorEngine.Public\n"
        "meta import TensorEngine.Meta\nimport all TensorEngine.All\n", encoding="utf-8")
    _, graph = import_graph(tmp_path)
    assert graph["TensorEngine.Root"] == {
        "TensorEngine.Plain", "TensorEngine.Public", "TensorEngine.Meta", "TensorEngine.All",
    }


@pytest.mark.parametrize("source, stripped", [
    ("a -- b\nc", "a \nc"), ("a /- b -/ c", "a  c"), ("a /- x /- y -/ z -/ b", "a  b"), ("a /-- doc -/ b", "a  b"),
    ("a -/ b", "a -/ b"), ("a /- -- -/ b", "a  b"), ("-/- x", "-"), ("a /- open", "a "),
    ("a --", "a "), ("a --- b\nc", "a \nc"),
])
def test_strip_comments_handles_nesting_and_line_comments(source, stripped):
    assert strip_comments(source) == stripped


def test_import_graph_ignores_comments_and_reads_multi_module_lines(tmp_path: Path):
    package = tmp_path / "TensorEngine"
    package.mkdir()
    for name in ("Commented", "First", "Second", "Hidden"):
        (package / f"{name}.lean").write_text("", encoding="utf-8")
    (package / "Root.lean").write_text(
        "/- import TensorEngine.Hidden -/\nimport TensorEngine.Commented -- note\n"
        "import TensorEngine.First TensorEngine.Second\n", encoding="utf-8")
    _, graph = import_graph(tmp_path)
    assert graph["TensorEngine.Root"] == {"TensorEngine.Commented", "TensorEngine.First", "TensorEngine.Second"}


class _FixtureExternal:
    """Mathlib.B imports Mathlib.A; Mathlib.C stands alone."""
    _imports = {"Mathlib.A": [], "Mathlib.B": ["Mathlib.A"], "Mathlib.C": []}
    files = {m: None for m in _imports}

    def imports(self, module):
        return self._imports.get(module, [])

    _namespaces = {"Mathlib.A": {"Ext", "Ext.Sub"}}
    core: set[str] = set()

    def namespaces(self, module):
        return self._namespaces.get(module, set())

    def closure(self, modules):
        seen, todo = set(), list(modules)
        while todo:
            if (m := todo.pop()) not in seen:
                seen.add(m)
                todo += self.imports(m)
        return seen

    def reduce(self, modules):
        below = set().union(*(self.closure(self.imports(m)) for m in modules)) if modules else set()
        return sorted(set(modules) - below)


def _fixture(tmp_path: Path, monkeypatch, sources: dict[str, str], uses: list[str]) -> lean_imports.Uses:
    """Project modules `TensorEngine.<name>` with these sources and a declaration-use dump of `uses` lines."""
    paths = {}
    for name, text in sources.items():
        paths[f"TensorEngine.{name}"] = tmp_path / f"{name}.lean"
        paths[f"TensorEngine.{name}"].write_text(text, encoding="utf-8")
    monkeypatch.setattr(lean_imports, "modules", lambda: paths)
    monkeypatch.setattr(lean_imports, "External", _FixtureExternal)
    dump = tmp_path / "uses.txt"
    dump.write_text("\n".join(uses) + "\n", encoding="utf-8")
    return lean_imports.Uses(dump)


def _decl(name: str, module: str, used: str = "", external: str = "") -> str:
    """A dump line: declaration, module, source lines, used declarations, used external modules."""
    return f"{name}\tTensorEngine.{module}\t3\t3\t{used}\t{external}"


def test_declaration_dump_imports_every_checked_module(tmp_path: Path, monkeypatch):
    paths = {"TensorEngine.Root": tmp_path / "Root.lean", "TensorEngine.ExeOnly": tmp_path / "ExeOnly.lean"}
    monkeypatch.setattr(lean_imports, "modules", lambda: paths)
    calls = []
    monkeypatch.setattr(lean_imports.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))

    lean_imports.run_lean(tmp_path / "uses.txt")

    command, kwargs = calls[0]
    assert command[-2:] == ["TensorEngine.ExeOnly", "TensorEngine.Root"]
    assert kwargs == {"cwd": lean_imports.FORMAL, "check": True}


def test_external_closure_is_the_cached_union_of_module_closures(tmp_path: Path, monkeypatch):
    package = tmp_path / ".lake" / "packages" / "dep"
    package.mkdir(parents=True)
    for name, text in {"A": "", "B": "import A\n", "C": "import B\nimport D\n", "D": "import A\n", "E": ""}.items():
        (package / f"{name}.lean").write_text(text, encoding="utf-8")
    monkeypatch.setattr(lean_imports, "FORMAL", tmp_path)
    external = lean_imports.External()
    for _ in range(2):
        assert external.closure(["C"]) == {"A", "B", "C", "D"}
        assert external.closure(["D", "E"]) == {"A", "D", "E"}
        assert external.closure([]) == set()
    assert external.reduce({"A", "B", "C", "E"}) == ["C", "E"]


def test_checker_reports_redundant_project_and_keeps_sole_external_import(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, {
        "A": "import TensorEngine.B\nimport Mathlib.A\ndef a := 1\n", "B": "def b := 1\n",
    }, [_decl("a", "A"), _decl("b", "B")])
    assert lean_imports.check(uses)["TensorEngine.A"] == (["TensorEngine.B"], [], [])


def test_checker_keeps_used_project_and_external_imports(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, {
        "A": "import TensorEngine.B\nimport Mathlib.A\ndef a := 1\n", "B": "def b := 1\n",
    }, [_decl("a", "A", "b", "Mathlib.A"), _decl("b", "B")])
    assert lean_imports.check(uses) == {}


def test_checker_keeps_external_import_reached_only_through_project_import(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, {
        "A": "import TensorEngine.B\nimport Mathlib.A\ndef a := 1\n", "B": "import Mathlib.B\ndef b := 1\n",
    }, [_decl("a", "A", "b", "Mathlib.A"), _decl("b", "B", "", "Mathlib.B")])
    assert lean_imports.check(uses) == {}


def test_checker_flags_external_import_reached_through_another_external_import(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, {"A": "import Mathlib.A\nimport Mathlib.B\ndef a := 1\n"},
                    [_decl("a", "A", "", "Mathlib.A")])
    assert lean_imports.check(uses) == {"TensorEngine.A": ([], [], ["Mathlib.A"])}


def test_checker_requires_no_imports_for_declaration_free_module(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, {"A": "import TensorEngine.B\n", "B": "def b := 1\n"}, [_decl("b", "B")])
    assert lean_imports.check(uses)["TensorEngine.A"] == (["TensorEngine.B"], [], [])


PRINT = "namespace TensorEngine\n#print axioms theorem_a\nend TensorEngine\n"
PRINT_SOURCES = {"Leaf": "theorem theorem_a : True := trivial\n", "Root": "import TensorEngine.Leaf\n"}
PRINT_USES = [_decl("TensorEngine.theorem_a", "Leaf")]


def test_checker_requires_printed_theorem_module_directly_when_unreached(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, {"Leaf": PRINT_SOURCES["Leaf"], "Axioms": PRINT}, PRINT_USES)
    assert lean_imports.check(uses) == {"TensorEngine.Axioms": ([], ["TensorEngine.Leaf"], [])}


def test_checker_accepts_printed_theorem_reached_through_imported_root(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, PRINT_SOURCES | {"Axioms": "import TensorEngine.Root\n" + PRINT},
                    PRINT_USES)
    assert lean_imports.check(uses) == {}


def test_checker_reports_import_unused_by_axiom_print_module(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, PRINT_SOURCES | {
        "Other": "def other := 1\n",
        "Axioms": "import TensorEngine.Root\nimport TensorEngine.Other\n" + PRINT,
    }, PRINT_USES + [_decl("other", "Other")])
    assert lean_imports.check(uses) == {"TensorEngine.Axioms": (["TensorEngine.Other"], [], [])}


def test_checker_rejects_unresolved_printed_name(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, PRINT_SOURCES | {
        "Axioms": "import TensorEngine.Root\n#print axioms missing\n"}, PRINT_USES)
    with pytest.raises(ValueError, match="TensorEngine.Axioms.*missing.*no project declaration"):
        lean_imports.check(uses)


def test_checker_resolves_printed_name_in_innermost_namespace(tmp_path: Path, monkeypatch):
    # as Lean does: inside `namespace N`, `t` is `N.t` even when a root `t` exists
    uses = _fixture(tmp_path, monkeypatch, {
        "One": "theorem t : True := trivial\n", "Two": "namespace N\ntheorem t : True := trivial\nend N\n",
        "Axioms": "import TensorEngine.One\nimport TensorEngine.Two\nnamespace N\n#print axioms t\nend N\n",
    }, [_decl("t", "One"), _decl("N.t", "Two")])
    assert lean_imports.check(uses) == {"TensorEngine.Axioms": (["TensorEngine.One"], [], [])}


def test_checker_rejects_ambiguous_root_and_opened_printed_name(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, {
        "One": "theorem t : True := trivial\n", "Two": "namespace N\ntheorem t : True := trivial\nend N\n",
        "Axioms": "import TensorEngine.One\nimport TensorEngine.Two\nopen N\n#print axioms t\n",
    }, [_decl("t", "One"), _decl("N.t", "Two")])
    with pytest.raises(ValueError, match="TensorEngine.Axioms.*t.*TensorEngine.One.*TensorEngine.Two"):
        lean_imports.check(uses)


def test_write_keeps_trailing_comments_and_external_imports_in_the_import_block(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, {
        "A": "import Mathlib.A\nimport TensorEngine.B -- why\nimport TensorEngine.C\ndef a := 1\n",
        "B": "def b := 1\n", "C": "def c := 1\n", "D": "def d := 1\n",
    }, [_decl("a", "A", "b d"), _decl("b", "B"), _decl("c", "C"), _decl("d", "D")])
    assert lean_imports.check(uses, write=True)["TensorEngine.A"] == (["TensorEngine.C"], ["TensorEngine.D"], [])
    assert (tmp_path / "A.lean").read_text(encoding="utf-8") == (
        "import Mathlib.A\nimport TensorEngine.B -- why\nimport TensorEngine.D\ndef a := 1\n")


def test_write_drops_open_of_namespace_only_removed_imports_declare(tmp_path: Path, monkeypatch):
    uses = _fixture(tmp_path, monkeypatch, {
        "A": "import Mathlib.A\nimport TensorEngine.B\nimport TensorEngine.C\nopen Rules Ext Pre\nopen Pre in\n"
             "def a := 1\n",
        "B": "def b := 1\n", "C": "namespace Pre\ndef c := 1\nend Pre\n",
    }, [_decl("a", "A", "b"), _decl("b", "B"), _decl("Pre.c", "C")])
    lean_imports.check(uses, write=True)
    assert (tmp_path / "A.lean").read_text(encoding="utf-8") == (
        "import Mathlib.A\nimport TensorEngine.B\nopen Rules Ext\ndef a := 1\n")


def test_write_keeps_open_of_core_namespace_removed_imports_also_declare(tmp_path: Path, monkeypatch):
    class Shared(_FixtureExternal):
        _namespaces = {"Mathlib.A": {"Nat", "List", "Ext"}}
        core = {"Nat", "List"}

    uses = _fixture(tmp_path, monkeypatch, {
        "A": "import TensorEngine.B\nimport TensorEngine.C\nopen Nat List Ext Pre\ndef a := 1\n",
        "B": "def b := 1\n", "C": "import Mathlib.A\nnamespace Pre\ndef c := 1\nend Pre\n",
    }, [_decl("a", "A", "b"), _decl("b", "B"), _decl("Pre.c", "C")])
    monkeypatch.setattr(lean_imports, "External", Shared)
    lean_imports.check(uses, write=True)
    assert (tmp_path / "A.lean").read_text(encoding="utf-8") == (
        "import TensorEngine.B\nopen Nat List\ndef a := 1\n")


@pytest.mark.parametrize("opens, rewritten", [
    ("open scoped Pre\nopen scoped Pre Rules\n", "open scoped Rules\n"),
    ("open Pre hiding c\nopen Rules hiding c\n", "open Rules hiding c\n"),
    ("open Pre renaming c → d\nopen Pre Rules\n", "open Rules\n"),
    ("open Pre (c d)\nopen Rules (c d)\n", "open Rules (c d)\n"),
    ("open Pre in\n", ""),
    ("open Pre hiding c in\n", ""),
    ("open Pre in def a := 1\n", "def a := 1\n"),
    ("open Nat List\nopen Self\n", "open Nat List\nopen Self\n"),
])
def test_write_rewrites_open_forms_validly(tmp_path: Path, monkeypatch, opens, rewritten):
    head = "import TensorEngine.B\nnamespace Self\nend Self\n"
    uses = _fixture(tmp_path, monkeypatch, {
        "A": head.replace("B\n", "B\nimport TensorEngine.C\n") + opens + ("" if "def a" in opens else "def a := 1\n"),
        "B": "namespace Rules\ndef b := 1\nend Rules\n", "C": "namespace Pre\ndef c := 1\nend Pre\nnamespace Self\nend Self\n",
    }, [_decl("a", "A", "Rules.b"), _decl("Rules.b", "B"), _decl("Pre.c", "C")])
    lean_imports.check(uses, write=True)
    assert (tmp_path / "A.lean").read_text(encoding="utf-8") == (
        head + rewritten + ("" if "def a" in rewritten else "def a := 1\n"))


@pytest.fixture(scope="module")
def rebuild_budget():
    paths, imports = import_graph(FORMAL)
    return paths, rebuild_line_counter(paths, reverse_imports(imports))


@pytest.mark.parametrize("module", sorted(BUDGETS))
def test_edit_rebuilds_only_its_users(rebuild_budget, module):
    paths, count = rebuild_budget
    assert module in paths
    size = count(module)
    assert size <= BUDGETS[module], f"editing {module} re-elaborates {size} lines (budget {BUDGETS[module]})"


def test_generated_claim_edit_rebuilds_only_its_users(rebuild_budget):
    paths, count = rebuild_budget
    generated = [m for m in paths if m.startswith("TensorEngine.Generated.")]
    sizes = {m: count(m) for m in generated}
    over = {m: n for m, n in sizes.items() if n > GENERATED_BUDGET}
    assert len(generated) > 40 and not over, f"generated claim files over budget {GENERATED_BUDGET}: {over}"


@requires_lean
def test_project_imports_are_what_modules_use(tmp_path):
    """Every checked module imports exactly the modules its declarations need (`tools/lean_imports.py`)."""
    build = lake("build", *lean_imports.modules())  # what it reads: the non-default libraries too
    assert build.returncode == 0, failure(build)
    uses = tmp_path / "uses.txt"
    lean_imports.run_lean(uses)
    wrong = lean_imports.check(lean_imports.Uses(uses))
    assert not wrong, f"imports differ from what the modules use (python tools/lean_imports.py --write): {wrong}"
