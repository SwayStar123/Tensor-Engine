"""The `corpus` marker: the abort on missing packages, and that every test using a corpus package carries it."""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tests.conftest as suite

pytest_plugins = ["pytester"]
TESTS = Path(__file__).parent


def corpus_modules() -> set[str]:
    """Import names of the corpus distributions (each imports under its own name), torch apart: the suite's."""
    return set(suite.corpus_distributions()) - {"torch"}


def imported_modules(tree: ast.AST) -> set[str]:
    """Top-level names a tree imports by statement or by a literal ``import_module("a.b")`` call."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
        elif (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "import_module"
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            names.add(node.args[0].value.split(".")[0])
    return names


def is_marked(function: ast.FunctionDef) -> bool:
    return any("mark.corpus" in ast.unparse(decorator) for decorator in function.decorator_list)


def module_marked(tree: ast.Module) -> bool:
    return any(isinstance(node, ast.Assign) and node.targets[0].id == "pytestmark" and "mark.corpus" in ast.unparse(node)
               for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name))


def reaches(tree: ast.Module) -> dict:
    """{test name: the local functions it calls or requests as fixtures, transitively, itself included}."""
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

    def reach(function):
        seen, todo = set(), [function.name]
        while todo:
            name = todo.pop()
            if name in functions and name not in seen:
                seen.add(name)
                node = functions[name]
                todo += [arg.arg for arg in node.args.args]
                calls = [call.func for call in ast.walk(node) if isinstance(call, ast.Call)]
                todo += [func.id for func in calls if isinstance(func, ast.Name)]
        return [functions[name] for name in seen]

    return {name: reach(function) for name, function in functions.items() if name.startswith("test_")}


def unmarked_corpus_tests(source: str, corpus: set[str]) -> list[str]:
    """The tests of a module without a module-level corpus mark that use a corpus package without a corpus mark: they
    import one, call a local function that does, or request a local fixture that does; a mark on any of those counts."""
    tree = ast.parse(source)
    if module_marked(tree):
        return []
    return [name for name, reached in reaches(tree).items()
            if any(imported_modules(function) & corpus for function in reached)
            and not any(is_marked(function) for function in reached)]


def opaque_corpus_tests(source: str, corpus: set[str]) -> list[str]:
    """The corpus-marked tests of a module without a module-level mark whose corpus use `unmarked_corpus_tests` cannot
    see (through another module): their file is checked by running it (`test_unmarked_tests_import_no_corpus_package`)."""
    tree = ast.parse(source)
    if module_marked(tree):
        return []
    return [name for name, reached in reaches(tree).items() if any(is_marked(function) for function in reached)
            and not any(imported_modules(function) & corpus for function in reached)]


def test_every_test_that_uses_a_corpus_package_is_marked():
    corpus = corpus_modules()
    unmarked = {path.name: names for path in sorted(TESTS.glob("test_*.py"))
                if (names := unmarked_corpus_tests(path.read_text(), corpus))}
    assert unmarked == {}


def test_the_scan_sees_direct_helper_and_fixture_uses_and_accepts_marks():
    source = """
import importlib
import pytest

def helper():
    return importlib.import_module("timm.layers")

@pytest.fixture
def made():
    return helper()

def test_direct():
    import transformers

def test_through_helper():
    helper()

def test_through_fixture(made):
    pass

@pytest.mark.corpus
def test_marked():
    helper()

def test_clean():
    pass

@pytest.mark.corpus
def test_through_another_module():
    experiments.build()
"""
    assert unmarked_corpus_tests(source, {"timm", "transformers"}) == ["test_direct", "test_through_helper",
                                                                     "test_through_fixture"]
    assert opaque_corpus_tests(source, {"timm", "transformers"}) == ["test_through_another_module"]
    module = "import pytest\npytestmark = pytest.mark.corpus\n" + source
    assert unmarked_corpus_tests(module, {"timm"}) == opaque_corpus_tests(module, {"timm"}) == []


@pytest.mark.slow
def test_unmarked_tests_import_no_corpus_package():
    """A file whose corpus marks the scan cannot see the reason for runs under `-m "not corpus"` with every corpus
    package's import refused (`tests.corpus_blocker`): every test it leaves passes."""
    corpus = corpus_modules()
    files = [path.name for path in sorted(TESTS.glob("test_*.py")) if opaque_corpus_tests(path.read_text(), corpus)]
    assert {"test_hf_transfer.py", "test_hf_pergroup.py"} <= set(files)
    result = subprocess.run([sys.executable, "-m", "pytest", "-p", "tests.corpus_blocker", "-p", "no:cacheprovider",
                             "-m", "not corpus", "-q", *(f"tests/{name}" for name in files)],
                            cwd=TESTS.parent, env={**os.environ, "CORPUS_BLOCKED": ",".join(sorted(corpus))},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-4000:]


def test_the_scan_finds_the_files_that_import_corpus_packages():
    corpus = corpus_modules()
    found = {path.name for path in TESTS.glob("test_*.py") if imported_modules(ast.parse(path.read_text())) & corpus}
    assert {"test_dropout.py", "test_frontend.py", "test_frontend_moe.py", "test_community_model_corpus.py"} <= found


def test_missing_packages_are_those_without_a_distribution(tmp_path, monkeypatch):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("# pins\npytest>=1  # installed\nno-such-distribution-xyz==1.0\n")
    monkeypatch.setattr(suite, "CORPUS_REQUIREMENTS", requirements)
    assert suite.missing_corpus_packages() == ["no-such-distribution-xyz"]


CASES = """
import pytest

@pytest.mark.corpus
def test_needs_the_corpus():
    pass

def test_does_not():
    pass
"""


@pytest.fixture
def missing_requirement(pytester, tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("no-such-distribution-xyz==1.0\n")
    pytester.makeconftest(f"""
import pathlib
import tests.conftest as suite

suite.CORPUS_REQUIREMENTS = pathlib.Path({str(requirements)!r})
pytest_collection_finish = suite.pytest_collection_finish

def pytest_configure(config):
    config.addinivalue_line("markers", "corpus: needs the corpus packages")
""")
    pytester.makepyfile(CASES)
    return pytester


def test_selecting_a_corpus_test_without_its_packages_aborts_the_run(missing_requirement):
    result = missing_requirement.runpytest()
    assert "corpus tests are selected but ['no-such-distribution-xyz'] are not installed" in result.stderr.str()
    assert result.ret == pytest.ExitCode.USAGE_ERROR


def test_deselecting_the_corpus_tests_runs_the_rest(missing_requirement):
    result = missing_requirement.runpytest("-m", "not corpus")
    result.assert_outcomes(passed=1, deselected=1)
