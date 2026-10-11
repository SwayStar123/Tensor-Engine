from pathlib import Path

import pytest

from tools.affected_tests import select_tests


def write(repo: Path, path: str, text: str = "") -> None:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


@pytest.fixture
def mini_repo(tmp_path: Path) -> Path:
    write(tmp_path, "tensor_engine/__init__.py")
    write(tmp_path, "tensor_engine/core.py", "VALUE = 1\n")
    write(tmp_path, "tensor_engine/middle.py", "from tensor_engine import core\n")
    write(tmp_path, "tests/test_direct.py", "import tensor_engine.core\n")
    write(tmp_path, "tests/test_transitive.py", "import tensor_engine.middle\n")
    write(tmp_path, "tests/test_other.py", "pass\n")
    return tmp_path


def test_transitive_absolute_and_lazy_imports(mini_repo: Path) -> None:
    write(mini_repo, "tools/helper.py", "def load():\n    import tensor_engine.middle\n")
    write(mini_repo, "tests/test_lazy.py", "def test_it():\n    import tools.helper\n")

    selected = select_tests(mini_repo, ["tensor_engine/core.py"])

    assert set(selected) == {
        "tests/test_direct.py",
        "tests/test_lazy.py",
        "tests/test_transitive.py",
    }


def test_relative_and_from_submodule_imports(mini_repo: Path) -> None:
    write(mini_repo, "tensor_engine/pkg/__init__.py")
    write(mini_repo, "tensor_engine/pkg/leaf.py")
    write(mini_repo, "tensor_engine/pkg/user.py", "from . import leaf\n")
    write(mini_repo, "tests/test_relative.py", "from tensor_engine.pkg import user\n")

    assert "tests/test_relative.py" in select_tests(mini_repo, ["tensor_engine/pkg/leaf.py"])


def test_conftest_scope(mini_repo: Path) -> None:
    write(mini_repo, "tests/nested/conftest.py", "import tensor_engine.core\n")
    write(mini_repo, "tests/nested/test_inner.py", "pass\n")
    write(mini_repo, "tests/elsewhere/test_outer.py", "pass\n")

    selected = select_tests(mini_repo, ["tests/nested/conftest.py"])

    assert set(selected) == {"tests/nested/test_inner.py"}

    imported = select_tests(mini_repo, ["tensor_engine/core.py"])
    assert "tests/nested/test_inner.py" in imported


def test_data_path_literals_and_path_joins(mini_repo: Path) -> None:
    write(
        mini_repo,
        "tests/test_data.py",
        "from pathlib import Path\nDATA = Path('docs') / 'table.json'\n",
    )

    selected = select_tests(mini_repo, ["docs/table.json"])

    assert selected == {"tests/test_data.py": "references changed data path docs/table.json"}


@pytest.mark.parametrize(
    ("changed", "fragment"),
    [
        ("pyproject.toml", "global input"),
        ("tests/conftest.py", "global input"),
        ("tensor_engine/__init__.py", "global input"),
        ("unknown.bin", "cannot attribute"),
    ],
)
def test_global_fallbacks_select_everything(mini_repo: Path, changed: str, fragment: str) -> None:
    selected = select_tests(mini_repo, [changed])

    assert set(selected) == {
        "tests/test_direct.py",
        "tests/test_other.py",
        "tests/test_transitive.py",
    }
    assert all(fragment in reason for reason in selected.values())


def test_unresolved_dynamic_import_fallback(mini_repo: Path) -> None:
    write(mini_repo, "tools/plugin.py", "import importlib\nimportlib.import_module(NAME)\n")

    selected = select_tests(mini_repo, ["tensor_engine/core.py"])

    assert set(selected) == {
        "tests/test_direct.py",
        "tests/test_other.py",
        "tests/test_transitive.py",
    }
    assert all("unresolved dynamic import" in reason for reason in selected.values())


def test_unparseable_source_fallback(mini_repo: Path) -> None:
    write(mini_repo, "tools/broken.py", "this is not python !!!")

    selected = select_tests(mini_repo, ["tensor_engine/core.py"])

    assert len(selected) == 3
    assert all("cannot analyze tools/broken.py" in reason for reason in selected.values())


def test_formal_fallbacks(mini_repo: Path) -> None:
    write(mini_repo, "tests/test_lean.py", "import pytest\npytestmark = pytest.mark.lean\n")
    write(mini_repo, "tests/test_formal_reader.py", "PATH = 'formal/Thing.lean'\n")
    write(mini_repo, "tests/test_claims.py")

    ordinary = select_tests(mini_repo, ["formal/TensorEngine/Proofs/Thing.lean"])
    generated = select_tests(mini_repo, ["formal/TensorEngine/Generated/Thing.lean"])

    assert {"tests/test_lean.py", "tests/test_formal_reader.py"} <= set(ordinary)
    assert "tests/test_claims.py" in generated


def test_changed_test_selects_itself(mini_repo: Path) -> None:
    assert select_tests(mini_repo, ["tests/test_other.py"]) == {
        "tests/test_other.py": "test file changed"
    }


def test_repository_solve_change_reaches_uniqueness() -> None:
    root = Path(__file__).resolve().parents[1]

    selected = select_tests(root, ["tensor_engine/solve.py"])

    assert "tests/test_uniqueness.py" in selected


def test_repository_test_change_selects_that_file() -> None:
    root = Path(__file__).resolve().parents[1]

    selected = select_tests(root, ["tests/test_uniqueness.py"])

    assert "tests/test_uniqueness.py" in selected
