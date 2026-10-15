"""Incremental Lean rebuilds stay small: a module change rebuilds its transitive importers (`tools/lean_import_graph.py`),
so proofs import the claims and rule-model modules they use, not hubs that hold them."""
from pathlib import Path

import pytest

from tests.lean_runner import requires_lean
from tools import lean_imports
from tools.lean_import_graph import import_graph, reverse_dependents

FORMAL = Path(__file__).parents[1] / "formal"
# Rebuild sizes (the module and its transitive importers) measured on 2026-10-14 after the split, rounded up to the
# next ten; before it they were 347 (Generated.Norm, the largest area), 228 (Rules.Model), 229 (the claim table) and
# 432 (Ops.Norm). Master's trained-stack modules genuinely use Norm; the merged sizes are 114 and 143.
BUDGETS = {"TensorEngine.Rules.Model": 70, "TensorEngine.Rules.Forward": 80, "TensorEngine.Rules.Delta": 90,
           "TensorEngine.Rules.Backward": 20, "TensorEngine.Ops.Norm": 150}
GENERATED_BUDGET = 120


def test_transitive_reverse_dependents(tmp_path: Path):
    package = tmp_path / "TensorEngine"
    package.mkdir()
    (package / "Leaf.lean").write_text("", encoding="utf-8")
    (package / "Middle.lean").write_text("import TensorEngine.Leaf\n", encoding="utf-8")
    (package / "Other.lean").write_text("import Mathlib\n", encoding="utf-8")
    (tmp_path / "TensorEngine.lean").write_text("import TensorEngine.Middle\nimport TensorEngine.Other\n",
                                                encoding="utf-8")
    paths, graph = import_graph(tmp_path)
    assert paths["TensorEngine.Leaf"] == package / "Leaf.lean"
    assert reverse_dependents(graph, "TensorEngine.Leaf") == {"TensorEngine.Middle", "TensorEngine"}
    assert reverse_dependents(graph, "TensorEngine.Other") == {"TensorEngine"}


@pytest.fixture(scope="module")
def graph():
    return import_graph(FORMAL)


@pytest.mark.parametrize("module", sorted(BUDGETS))
def test_edit_rebuilds_only_its_users(graph, module):
    paths, imports = graph
    assert module in paths
    size = len(reverse_dependents(imports, module)) + 1
    assert size <= BUDGETS[module], f"editing {module} rebuilds {size} modules (budget {BUDGETS[module]})"


def test_generated_claim_edit_rebuilds_only_its_users(graph):
    paths, imports = graph
    generated = [m for m in paths if m.startswith("TensorEngine.Generated.")]
    sizes = {m: len(reverse_dependents(imports, m)) + 1 for m in generated}
    over = {m: n for m, n in sizes.items() if n > GENERATED_BUDGET}
    assert len(generated) > 40 and not over, f"generated claim files over budget {GENERATED_BUDGET}: {over}"


@requires_lean
def test_project_imports_are_what_modules_use(tmp_path):
    """Every checked module imports exactly the modules its declarations need (`tools/lean_imports.py`)."""
    uses = tmp_path / "uses.txt"
    lean_imports.run_lean(uses)
    wrong = lean_imports.check(lean_imports.Uses(uses))
    assert not wrong, f"imports differ from what the modules use (python tools/lean_imports.py --write): {wrong}"
