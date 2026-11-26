"""`tools/test_select.py` (`--changed-since`, `--train`): the static import graph and the selection rules."""
import subprocess
import textwrap

import pytest

import tests.merge_train
from tools.test_select import CONFTEST, MARKER, ROOT, Graph, marker_names, train_preflight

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
    "tests/helper.py": "import ast\nast.walk(ast.parse('x'))\n",      # ast.walk is not a directory walk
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
    "tests/test_typing.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from tensor_engine import base\n",
    "tests/runner/__init__.py": "",
    "tests/runner/__main__.py": "",
    "tests/test_dash_m_package.py": ("import subprocess\nimport sys\n"
                                     "subprocess.run([sys.executable, '-m', 'tests.runner'])\n"),
    "tests/test_dash_m_outside.py": 'import subprocess\nimport sys\nsubprocess.run([sys.executable, "-m", "pytest"])\n',
    "tests/test_nested_pytest.py": "import pytest\npytest.main([])\n",
    "tests/test_walk.py": "import os\nos.walk('.')\n",
    "tests/test_iterdir.py": "from pathlib import Path\nPath('.').iterdir()\n",
    "tests/test_shell.py": 'import shutil\nimport subprocess\nsubprocess.run([shutil.which("bash"), "run.sh"])\n',
    "tests/test_ls_files.py": 'import subprocess\nsubprocess.run(["git", "ls-files"])\n',
    "tests/test_built_path.py": 'name = "script"\npath = f"tools/{name}.py"\n',
}
OPAQUE = sorted(f"tests/test_{name}.py" for name in ("dynamic", "subprocess", "dash_m_outside", "nested_pytest", "walk",
                                                       "iterdir", "shell", "ls_files", "built_path"))


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(textwrap.dedent(text))
    return Graph(root)


def test_opaque_files_are_those_that_may_load_or_list_sources_the_graph_cannot_follow(graph):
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
    assert graph.edges["tests/test_typing.py"] == {"tests/__init__.py"}      # `if TYPE_CHECKING:` never runs
    assert {"tests/runner/__init__.py", "tests/runner/__main__.py"} <= graph.edges["tests/test_dash_m_package.py"]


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
    assert set(repository.select({"tests/test_damping.py"})) == {"tests/test_damping.py"} | opaque


def test_every_repository_shared_build_is_in_conftests_closure(repository):
    """The background build runs each declared builder in a subprocess: its declaration's marker is the only edge."""
    from tests.prebuild import BUILDS
    modules = {build.split(":")[0].replace(".", "/") + ".py" for build in BUILDS.values()}
    in_repository = modules & set(repository.files)      # nested test suites declare builds of their own
    assert "tests/rulecheck_differential_shared.py" in in_repository
    assert in_repository <= repository.closure(CONFTEST)


def test_a_marker_naming_a_module_that_does_not_exist_is_an_error(tmp_path):
    """A misspelt dotted name in a reason would drop its edge silently: the graph refuses it instead."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_typo.py").write_text(f"x = 1  {MARKER} (tests.no_such_module)\n")
    with pytest.raises(ValueError, match="tests/test_typo.py:1: the marker names tests.no_such_module"):
        Graph(tmp_path)


def test_the_repository_markers_name_their_launched_modules(repository):
    """The subprocess and exec sites and the shared-build declaration name, among them, the modules they run."""
    named = {name for rel in repository.files for line in (ROOT / rel).read_text(encoding="utf-8").splitlines()
             if MARKER in line for name in marker_names(line)}
    assert {"tensor_engine.frontend", "tests.prebuild_watchdog", "tests.rulecheck_differential_shared"} <= named


@pytest.fixture
def stubbed(monkeypatch):
    """`--changed-since NAME` selects tests/test_NAME.py; pytest.main runs with these arguments."""
    class Stub:
        def __init__(self, root):
            pass

        def select(self, changed):
            return sorted(changed)
    monkeypatch.setattr(tests.merge_train.test_select, "Graph", Stub)
    monkeypatch.setattr(tests.merge_train.test_select, "changed_since", lambda ref, root: {f"tests/test_{ref}.py"})
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)

    class Reports:
        files = set()

        def pytest_runtest_logreport(self, report):
            self.files.add(report.nodeid.split("::", 1)[0])

    def run(*args):
        reports = Reports()
        return pytest.main(["-q", "-p", "no:cacheprovider", *args], plugins=[reports]), reports.files
    return run


@pytest.mark.parametrize("dist", [["-p", "no:xdist"], ["-n", "1"]], ids=["no-xdist", "xdist"])
def test_changed_since_runs_only_the_selected_files(stubbed, dist):
    """Under xdist the workers collect with the controller's selection."""
    code, files = stubbed(*dist, "--changed-since", "claims_update_norms")
    assert (code, files) == (pytest.ExitCode.OK, {"tests/test_claims_update_norms.py"})


def test_a_test_file_named_on_the_command_line_runs_whatever_the_selection(stubbed):
    code, files = stubbed("-p", "no:xdist", "--changed-since", "assumptions", "tests/test_adam_sde_variants.py")
    assert (code, files) == (pytest.ExitCode.OK, {"tests/test_adam_sde_variants.py"})


def test_an_unknown_ref_is_a_usage_error(monkeypatch, capsys):
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    args = ["-q", "-p", "no:cacheprovider", "-p", "no:xdist", "--changed-since", "no-such-ref-x9"]
    assert pytest.main(args) == pytest.ExitCode.USAGE_ERROR
    assert "--changed-since no-such-ref-x9" in capsys.readouterr().err


TRAIN = {"tensor_engine/__init__.py": "", "tensor_engine/m.py": "X = 1\n", "tensor_engine/u.py": "Y = 1\n",
         "tests/__init__.py": "", "tests/conftest.py": "", "tests/test_m.py": "from tensor_engine import m\n",
         "tests/test_also_m.py": "from tensor_engine import m\n", "tests/test_u.py": "from tensor_engine import u\n"}


def git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                   capture_output=True)


@pytest.fixture
def train(tmp_path):
    """A train whose one squash since the tag ``base`` touched tests/test_m.py (reaching m), on a clean tree."""
    for rel, text in TRAIN.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "base")
    git(tmp_path, "tag", "base")
    (tmp_path / "tests/test_m.py").write_text("from tensor_engine import m\n\n\ndef test_x():\n    assert m.X\n")
    git(tmp_path, "commit", "-qam", "squash 1")
    return tmp_path


@pytest.mark.parametrize("incoming, staged, selected", [
    ({"tensor_engine/m.py": "X = 2\n"}, False, ["tests/test_m.py"]),
    ({"tensor_engine/m.py": "X = 2\n"}, True, ["tests/test_m.py"]),      # `git merge --squash` stages
    ({"tensor_engine/u.py": "Y = 2\n"}, False, []),
    ({"tensor_engine/u.py": "Y = 2\n", "tests/test_new.py": "from tensor_engine import u\n"}, False,
     ["tests/test_new.py"]),
    ({"docs/notes.md": "x\n"}, False, ["tests/test_m.py"]),     # outside the graph: every touched test
], ids=["reaches-the-squash-test", "staged", "unrelated", "own-new-test", "doc"])
def test_train_mode_selects_prefix_tests_the_incoming_change_reaches(train, incoming, staged, selected):
    """Untouched tests the incoming change reaches (test_also_m, test_u) are the full suite's, not the preflight's."""
    for rel, text in incoming.items():
        (train / rel).parent.mkdir(exist_ok=True)
        (train / rel).write_text(text)
    if staged:
        git(train, "add", ".")
    assert train_preflight(Graph(train), "base", train) == selected
