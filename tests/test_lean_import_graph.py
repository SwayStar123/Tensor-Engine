from pathlib import Path

from tools.lean_import_graph import import_graph, reverse_dependents


def test_transitive_reverse_dependents(tmp_path: Path):
    package = tmp_path / "TensorEngine"
    package.mkdir()
    (package / "Leaf.lean").write_text("", encoding="utf-8")
    (package / "Middle.lean").write_text("import TensorEngine.Leaf\n", encoding="utf-8")
    (package / "Other.lean").write_text("import Mathlib\n", encoding="utf-8")
    (tmp_path / "TensorEngine.lean").write_text(
        "import TensorEngine.Middle\nimport TensorEngine.Other\n", encoding="utf-8"
    )

    paths, graph = import_graph(tmp_path)

    assert paths["TensorEngine.Leaf"] == package / "Leaf.lean"
    assert reverse_dependents(graph, "TensorEngine.Leaf") == {"TensorEngine.Middle", "TensorEngine"}
    assert reverse_dependents(graph, "TensorEngine.Other") == {"TensorEngine"}


def test_split_aggregates_are_not_import_hubs():
    formal = Path(__file__).parents[1] / "formal"
    _, graph = import_graph(formal)

    for module in (
        "TensorEngine.Proofs.Common",
        "TensorEngine.Proofs.Limits.Defs",
        "TensorEngine.Proofs.Programs.Defs",
    ):
        importers = [importer for importer, imports in graph.items() if module in imports]
        assert not importers, f"{module} is still imported by {importers}"
