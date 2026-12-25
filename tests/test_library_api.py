"""Public library surface and README workflow regressions."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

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
from tensor_engine import ADAM, Graph, Mono, derive_for
g = Graph()
x = g.linear(g.input("x", g.dim("features"), "dense"), g.dim("d", width=1), "lift")
y = g.scale(x, Mono(), "factor", base_factor=.5)
g.loss(g.linear(y, g.dim("classes"), "head"))
d = derive_for(g, ADAM)
assert d.forward[y.name] == d.forward[x.name]
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", blocker], cwd=root, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def decoder_block() -> str:
    (block,) = [block for block in readme_blocks(README) if "class Decoder" in block]
    return block


def test_readme_library_python_blocks_run(capsys):
    """Every block but the decoder quickstart, in one namespace (`test_readme_decoder_quickstart...` runs it alone)."""
    decoder = decoder_block()
    blocks = [block for block in readme_blocks(README) if block != decoder]
    assert blocks
    (hand_built,) = readme_blocks(README, torch=False)
    namespace = {"__name__": "__readme__"}
    output = {}
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
        output[block] = capsys.readouterr().out
    table = output[hand_built]
    assert any(line.split()[:1] == ["W_h"] for line in table.splitlines()), table


def test_readme_decoder_quickstart_runs_alone_and_its_premises_gate_setup():
    """The decoder block runs in a fresh namespace; its QK-norms' crossovers rest on premises (the prose says so), and
    setup refuses the target, and the reference behind its optimizer groups, without the premises `held` reads."""
    import torch

    from tensor_engine import ADAM, DerivationError
    namespace = {"__name__": "__readme__"}
    exec(compile(decoder_block(), "README.md", "exec"), namespace)
    validate, derivation, traced, rules, scale = (namespace[name] for name in
                                                  ("validate", "derivation", "traced", "rules", "scale"))
    located = validate.premised_locations(derivation)
    assert sorted(op.output.name for op in located) == ["normalize", "normalize_1"]
    assert all(op.kind == "norm" and op.attrs["norm_kind"] == "l2" for op in located), "the QK-norms"
    premised = {site.output.name for found in located.values() for site in found}
    assert premised == {"blocks.0.attn_norm.weight"} <= namespace["confirmed"], "resting on the pre-norm's weight"
    with pytest.raises(DerivationError, match="located under the premises"):
        traced.init_(namespace["model"], rules, scale)
    with pytest.raises(DerivationError, match="located under the premises"):
        traced.param_groups(namespace["model"], rules, scale, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                            optimizer=ADAM, reference=namespace["reference"], confirmed=namespace["confirmed"])
    assert all(torch.isfinite(p).all() for p in namespace["model"].parameters())


@pytest.mark.parametrize("seed", range(16))
def test_readme_quickstart_training_learns(seed):
    """The quickstart's own training loop (its last statement) moves every parameter, keeps them finite and lowers the
    loss on its data: its 100 steps take seeds 0-15 to 0.45-0.62 of the starting loss (0.8 leaves a margin)."""
    import ast

    import torch
    torch.manual_seed(seed)
    *setup, loop = ast.parse(readme_blocks(README)[0]).body
    assert isinstance(loop, ast.For)
    namespace = {"__name__": "__readme__"}
    exec(compile(ast.Module(setup, []), "README.md", "exec"), namespace)
    model, x, y = (namespace[name] for name in ("model", "x", "y"))

    def loss():
        return (model(x) - y).square().mean().item()

    start = {name: p.detach().clone() for name, p in model.named_parameters()}
    first = loss()
    exec(compile(ast.Module([loop], []), "README.md", "exec"), namespace)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(not torch.equal(p, start[name]) for name, p in model.named_parameters())
    assert loss() < 0.8 * first, (first, loss())


MAP_COUNT = re.compile(r"\b\d+ of (the )?\d+ (read )?claims\b|\b\d+ (of those )?(claims )?(are )?credited\b")


def test_no_shipped_doc_copies_the_formalization_maps_claim_counts():
    """The formalization map (a maintainer document) is the only home of its claim counts; a shipped copy would go
    stale."""
    for doc in ("README.md", "CONTRIBUTING.md"):
        assert not MAP_COUNT.search(" ".join((ROOT / doc).read_text(encoding="utf-8").split())), doc


def test_every_documented_call_passing_derived_factors_passes_their_branches():
    """`apply_multipliers` and `generate` check each factor's branch (`parameterization.factor_branches`) and refuse
    factors without it: every README and codegen example passing ``factors=`` passes ``branches=`` too."""
    import ast
    import textwrap

    from tensor_engine import codegen
    example = re.search(r"\n((?:    .*\n|\n)+)", codegen.__doc__).group(1)     # its indented usage block
    sources = [*re.findall(r"```python\n(.*?)```", README, flags=re.DOTALL), textwrap.dedent(example)]
    calls = [node for source in sources for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
             and "factors" in {k.arg for k in node.keywords}]
    assert calls
    assert all("branches" in {k.arg for k in call.keywords} for call in calls), [ast.unparse(c) for c in calls]
