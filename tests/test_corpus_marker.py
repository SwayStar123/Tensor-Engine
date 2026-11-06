"""The `corpus` marker: the abort on missing packages, and that every test file importing a corpus package carries it."""
import ast
import importlib.metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import tests.conftest as suite

pytest_plugins = ["pytester"]
TESTS = Path(__file__).parent


def corpus_modules() -> set[str]:
    """Import names of the corpus distributions (each imports under its distribution name), torch apart: the suite's own."""
    with open(suite.CORPUS_REQUIREMENTS) as lines:
        names = {Requirement(line).name for line in map(str.strip, lines) if line and not line.startswith("#")}
    return names - {"torch"}


def imported_modules(tree: ast.AST) -> set[str]:
    """Top-level names a file imports by statement or by a literal ``import_module("a.b")`` call."""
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


def test_every_test_file_importing_a_corpus_package_is_marked():
    corpus = corpus_modules()
    unmarked = []
    for path in sorted(TESTS.glob("test_*.py")):
        source = path.read_text()
        if path != Path(__file__) and imported_modules(ast.parse(source)) & corpus and "mark.corpus" not in source:
            unmarked.append(path.name)
    assert unmarked == []


def test_the_scan_finds_the_files_that_import_corpus_packages():
    found = {path.name for path in TESTS.glob("test_*.py") if imported_modules(ast.parse(path.read_text())) & corpus_modules()}
    assert {"test_dropout.py", "test_frontend.py", "test_frontend_moe.py", "test_community_model_corpus.py"} <= found


def test_missing_packages_are_those_without_a_distribution(tmp_path, monkeypatch):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("# pins\npytest>=1\nno-such-distribution-xyz==1.0\n")
    monkeypatch.setattr(suite, "CORPUS_REQUIREMENTS", requirements)
    assert suite.missing_corpus_packages() == ["no-such-distribution-xyz"]
    assert importlib.metadata.version("pytest")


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
