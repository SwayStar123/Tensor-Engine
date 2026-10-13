"""Public library surface and README workflow regressions."""
import re
import subprocess
import sys
from pathlib import Path


def test_public_api_is_deliberate():
    import tensor_engine

    required = {"Rule", "ParamResult", "FrontendError", "EngineOptimizer"}
    assert required <= set(tensor_engine.__all__)
    for name in tensor_engine.__all__:
        assert getattr(tensor_engine, name) is not None


def test_root_import_does_not_load_scipy_optimize():
    result = subprocess.run(
        [sys.executable, "-c", "import sys, tensor_engine; assert 'scipy.optimize' not in sys.modules"],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_readme_library_python_blocks_run():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Library workflow", 1)[1].split("### Geometry and lr-free training", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    assert blocks
    namespace = {"__name__": "__readme__"}
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
    assert "W_h" in namespace["format_table"](namespace["parameterize"](
        namespace["derive"](namespace["graph"]), namespace["ADAM"]))


def test_format_table_has_no_line_end_padding():
    from tensor_engine import Mono, Rule, format_table

    rule = Rule("weight", "features", Mono(), Mono(), Mono(), None, Mono(), Mono(), plain_step=True)
    table = format_table({"weight": rule})
    assert all(line == line.rstrip() for line in table.splitlines())
