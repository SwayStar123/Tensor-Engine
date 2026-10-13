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
