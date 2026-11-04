"""`tools/test_select.py` (`--changed-since`): the static import graph and the selection rule."""
import textwrap

import pytest

import tests.conftest
from tools.test_select import CONFTEST, Graph

LAZY_INIT = '''
    _EXPORTS = {"core": ("Foo",), "extra": ("Bar",)}
    _MODULES = ("whole",)


    def __getattr__(name):
        ...
'''
FILES = {
    "tensor_engine/__init__.py": LAZY_INIT,
    "tensor_engine/core.py": "from .base import X\n",
    "tensor_engine/base.py": "X = 1\n",
    "tensor_engine/extra.py": "",
    "tensor_engine/whole.py": "",
    "tests/__init__.py": "",
    "tests/conftest.py": "from tests import fixtures\n",
    "tests/fixtures.py": "",
    "tests/helper.py": "",
    "tests/test_lazy_name.py": "from tensor_engine import Foo\n",
    "tests/test_package.py": "import tensor_engine as te\n",
    "tests/test_helper.py": "from . import helper\n",
    "tests/test_dynamic.py": "import importlib\ndef load(name):\n    return importlib.import_module(name)\n",
    "tests/test_literal.py": 'import importlib\n\nimportlib.import_module("tensor_engine.extra")\n',
    "tests/test_prefix.py": 'import importlib\ndef f(n):\n    return importlib.import_module(f"tensor_engine.{n}")\n',
    "tests/test_marked.py": "import importlib\ndef load(n):\n    return importlib.import_module(n)  # test-select: x\n",
    "tests/test_subprocess.py": ("import subprocess\nimport sys\n\n\ndef run(code):\n"
                                 "    subprocess.run([sys.executable, '-c', code])\n"),
    "tests/child.py": "",
    "tests/test_dash_m.py": 'import subprocess\nimport sys\n\nsubprocess.run([sys.executable, "-m", "tests.child"])\n',
    "tests/test_dash_c.py": ('import subprocess\nimport sys\n\nCODE = "import tests.child\\n"\n'
                             'subprocess.run([sys.executable, "-c", CODE + "x = 1"])\n'),
    "tests/test_source.py": 'from pathlib import Path\n\nPath("tools/script.py").read_text()\n',
    "tools/script.py": "",
}
OPAQUE = ["tests/test_dynamic.py", "tests/test_subprocess.py"]


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(textwrap.dedent(text))
    return Graph(root)


def test_opaque_files_are_the_unresolved_dynamic_import_and_the_python_subprocess_of_unknown_code(graph):
    assert sorted(graph.opaque) == OPAQUE


def test_imports_resolve_through_packages_relative_imports_and_lazy_names(graph):
    assert graph.edges["tensor_engine/core.py"] == {"tensor_engine/__init__.py", "tensor_engine/base.py"}
    assert graph.edges["tests/test_lazy_name.py"] == {"tests/__init__.py", "tensor_engine/__init__.py",
                                                      "tensor_engine/core.py"}
    assert graph.edges["tests/test_helper.py"] == {"tests/__init__.py", "tests/helper.py"}
    lazy = {"tensor_engine/core.py", "tensor_engine/extra.py", "tensor_engine/whole.py"}
    assert lazy <= graph.edges["tests/test_package.py"]      # the bound package reaches every lazy name
    assert "tensor_engine/extra.py" in graph.edges["tests/test_literal.py"]
    assert {f for f in FILES if f.startswith("tensor_engine/")} <= graph.edges["tests/test_prefix.py"]
    assert "tools/script.py" in graph.edges["tests/test_source.py"]


@pytest.mark.parametrize("changed, selected", [
    ("tensor_engine/base.py", ["test_lazy_name", "test_package", "test_prefix"]),
    ("tensor_engine/extra.py", ["test_literal", "test_package", "test_prefix"]),
    ("tests/helper.py", ["test_helper"]),
    ("tests/child.py", ["test_dash_c", "test_dash_m"]),
    ("tools/script.py", ["test_source"]),
    ("tests/test_marked.py", ["test_marked"]),
])
def test_a_module_change_selects_the_tests_reaching_it_and_the_opaque_ones(graph, changed, selected):
    assert graph.select({changed}) == sorted([f"tests/{name}.py" for name in selected] + OPAQUE)


@pytest.mark.parametrize("changed", ["tests/conftest.py", "tests/fixtures.py", "formal/Rule.lean", "pyproject.toml",
                                     "tests/golden/execution.txt", "tests/deleted_module.py"])
def test_conftest_its_imports_and_a_file_outside_the_graph_select_everything(graph, changed):
    assert graph.select({changed}) == graph.tests() == sorted(f for f in FILES if f.startswith("tests/test_"))


def test_no_change_selects_nothing(graph):
    assert graph.select(set()) == []


@pytest.fixture(scope="module")
def repository():
    return Graph()


def test_in_the_repository_nothing_every_test_loads_is_opaque_and_a_test_selects_itself(repository):
    """An opaque file in conftest's closure would select every test file for any change."""
    assert not repository.closure(CONFTEST) & repository.opaque
    opaque = {test for test in repository.tests() if repository.closure(test) & repository.opaque}
    assert set(repository.select({"tests/test_test_select.py"})) == {"tests/test_test_select.py"} | opaque


@pytest.mark.parametrize("dist", [["-p", "no:xdist"], ["-n", "1"]], ids=["no-xdist", "xdist"])
def test_changed_since_runs_only_the_selected_files(monkeypatch, dist):
    """Under xdist the workers collect with the controller's selection (here a stub)."""
    class Stub:
        def __init__(self, root):
            pass

        def select(self, changed):
            return sorted(changed)
    monkeypatch.setattr(tests.conftest.test_select, "Graph", Stub)
    monkeypatch.setattr(tests.conftest.test_select, "changed_since", lambda ref, root: {f"tests/test_{ref}.py"})
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)

    class Reports:
        files = set()

        def pytest_runtest_logreport(self, report):
            self.files.add(report.nodeid.split("::", 1)[0])
    reports = Reports()
    args = ["-q", "-p", "no:cacheprovider", *dist, "--changed-since", "assumptions"]
    assert pytest.main(args, plugins=[reports]) == 0
    assert reports.files == {"tests/test_assumptions.py"}
