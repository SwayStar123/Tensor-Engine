"""Public library surface and README workflow regressions."""
import re
import subprocess
import sys
from pathlib import Path

from tools.package_check import readme_blocks

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_public_api_is_deliberate():
    import tensor_engine

    required = {"Rule", "ParamResult", "FrontendError", "EngineOptimizer"}
    assert required <= set(tensor_engine.__all__)
    for name in tensor_engine.__all__:
        assert getattr(tensor_engine, name) is not None


def test_no_lazy_attribute_is_named_like_a_submodule():
    """Importing that submodule first (e.g. `pkgutil.walk_packages`) would bind the package attribute to the module."""
    import pkgutil

    import tensor_engine

    submodules = {m.name for m in pkgutil.iter_modules(tensor_engine.__path__)}
    assert not {name for name, (_, attribute) in tensor_engine._LAZY.items() if attribute is not None} & submodules


def test_dir_lists_the_public_names_before_they_load():
    import tensor_engine

    assert set(tensor_engine.__all__) <= set(dir(tensor_engine))


def test_root_import_loads_only_the_ir_not_the_solver_the_torch_side_or_torch():
    heavy = ["scipy.optimize", "torch", *(f"tensor_engine.{module}" for module in (
        "solve", "parameterization", "geometry", "frontend", "torch_optim", "codegen", "validate"))]
    probe = ("import sys, tensor_engine; "
             f"print(sorted(set({heavy}) & set(sys.modules)), 'tensor_engine.graph' in sys.modules)")
    result = subprocess.run([sys.executable, "-c", probe], check=True, capture_output=True, text=True)
    assert result.stdout.split() == ["[]", "True"]


def test_without_torch_the_readme_derivation_runs_and_torch_names_name_the_extra():
    blocker = """
import importlib.abc, sys
class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.partition(".")[0] == "torch":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, NoTorch())
from pathlib import Path
from tools.package_check import check_library
check_library(Path("README.md").read_text(encoding="utf-8"), torch=False)
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", blocker], cwd=root, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_readme_library_python_blocks_run():
    blocks = readme_blocks(README)
    assert blocks
    namespace = {"__name__": "__readme__"}
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
    assert "W_h" in namespace["format_table"](namespace["parameterize"](
        namespace["derive_for"](namespace["graph"], namespace["ADAM"]), namespace["ADAM"]))


def test_no_doc_copies_the_formalization_maps_claim_counts():
    """The map is the only home of its figures (an integration train regenerates it); a copy would go stale."""
    text = (ROOT / "docs" / "formalization_map.md").read_text(encoding="utf-8")
    credited, read, total = re.search(
        r"\*\*claims: (\d+) credited of the (\d+) the engine computes from\*\* \((\d+) in all\)", text).groups()
    for doc in ("README.md", "docs/findings.md", "docs/formalization.md", "docs/todo.md"):
        words = " ".join((ROOT / doc).read_text(encoding="utf-8").split())
        assert not re.search(rf"\b({credited} of (the )?{read}|{read} of {total})\b", words), doc
