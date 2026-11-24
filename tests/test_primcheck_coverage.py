"""Audit the Lean Ops source inventory."""

from tests.primcheck_audit import _ops_modules
from tests.primcheck_replay import _probe_source


def test_inventory_imports_ops_modules_without_existing_importers(tmp_path):
    ops_dir = tmp_path / "TensorEngine/Ops/Nested"
    ops_dir.mkdir(parents=True)
    (tmp_path / "TensorEngine/Ops.lean").write_text("namespace TensorEngine.Ops\nend TensorEngine.Ops\n")
    (ops_dir / "Unimported.lean").write_text("def TensorEngine.Ops.unimported : Nat := 1\n")
    modules = _ops_modules(tmp_path)
    assert modules == ["TensorEngine.Ops", "TensorEngine.Ops.Nested.Unimported"]
    assert "import TensorEngine.Ops.Nested.Unimported\n" in _probe_source(modules, "")
