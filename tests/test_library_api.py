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

    required = {"Rule", "FrontendError", "EngineOptimizer"}
    assert required <= set(tensor_engine.__all__)
    for name in tensor_engine.__all__:
        assert getattr(tensor_engine, name) is not None


def test_no_lazy_attribute_is_named_like_a_submodule():
    """Importing that submodule first (e.g. `pkgutil.walk_packages`) would bind the package attribute to the module."""
    import pkgutil

    import tensor_engine

    submodules = {m.name for m in pkgutil.iter_modules(tensor_engine.__path__)}
    assert not {name for name, (_, attribute) in tensor_engine._LAZY.items() if attribute is not None} & submodules


def test_root_import_loads_only_the_ir_not_the_solver_the_torch_side_or_torch():
    """Root import is lightweight and dir() lists every public name before lazy loading."""
    heavy = ["scipy.optimize", "torch", *(f"tensor_engine.{module}" for module in (
        "solve", "parameterization", "geometry", "frontend", "torch_optim", "codegen", "validate"))]
    probe = ("import sys, tensor_engine\n"
             f"print(sorted(set({heavy}) & set(sys.modules)), 'tensor_engine.graph' in sys.modules)\n"
             "missing = sorted(set(tensor_engine.__all__) - set(dir(tensor_engine)))\n"
             "if missing:\n"
             "    raise AssertionError(f'Public names missing from dir(): {missing}')")
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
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


def test_readme_library_python_blocks_run(capsys):
    blocks = readme_blocks(README)
    assert blocks
    (hand_built,) = readme_blocks(README, torch=False)
    namespace = {"__name__": "__readme__"}
    output = {}
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
        output[block] = capsys.readouterr().out
    table = output[hand_built]
    assert any(line.split()[:1] == ["W_h"] for line in table.splitlines()), table


def test_readme_quickstart_training_learns():
    """The quickstart's optimizer moves every parameter and keeps training: the loss falls well below its start."""
    import torch
    torch.manual_seed(0)
    namespace = {"__name__": "__readme__"}
    for block in readme_blocks(README):
        exec(compile(block, "README.md", "exec"), namespace)
    model, optimizer, x, y = (namespace[name] for name in ("model", "optimizer", "x", "y"))

    def loss():
        return (model(x) - y).square().mean()

    start = {name: p.detach().clone() for name, p in model.named_parameters()}
    first = loss().item()
    for _ in range(150):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(not torch.equal(p, start[name]) for name, p in model.named_parameters())
    assert loss().item() < 0.5 * first, (first, loss().item())


def test_no_doc_copies_the_formalization_maps_claim_counts():
    """The map is the only home of its figures (an integration train regenerates it); a copy would go stale."""
    count = re.compile(r"\b\d+ of (the )?\d+ (read )?claims\b|\b\d+ (of those )?(claims )?(are )?credited\b")
    for doc in ("README.md", "docs/findings.md", "docs/formalization.md", "docs/todo.md"):
        assert not count.search(" ".join((ROOT / doc).read_text(encoding="utf-8").split())), doc
