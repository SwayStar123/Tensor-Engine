"""Incremental Lean rebuilds stay small: a module change rebuilds its transitive importers (`tools/lean_import_graph.py`),
so proofs import the claims and rule-model modules they use, not hubs that hold them."""
from pathlib import Path

import pytest

from tools.lean_import_graph import import_graph, reverse_dependents

FORMAL = Path(__file__).parents[1] / "formal"
# Rebuild sizes (the module and its transitive importers) measured on 2026-10-13 after the split, rounded up to the
# next ten; before it they were 347 (Generated.Norm, the largest area), 228 (Rules.Model) and 229 (the claim table).
BUDGETS = {"TensorEngine.Rules.Model": 70, "TensorEngine.Rules.Forward": 80, "TensorEngine.Rules.Delta": 80,
           "TensorEngine.Rules.Backward": 70}
GENERATED_BUDGET = 110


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
def test_rule_model_edit_rebuilds_only_its_users(graph, module):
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
