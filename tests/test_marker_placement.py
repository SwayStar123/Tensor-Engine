"""`pytest.mark.*` decorators take effect only on tests (and classes of them); on a helper they silently do nothing."""
import ast
from pathlib import Path

import pytest

TESTS = Path(__file__).parent


def is_mark(decorator: ast.expr) -> bool:
    return "pytest.mark." in ast.unparse(decorator)


def is_fixture(function: ast.AST) -> bool:
    return any("pytest.fixture" in ast.unparse(decorator) for decorator in function.decorator_list)


def misplaced(tree: ast.Module) -> list[str]:
    return [f"{node.name}:{node.lineno}" for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(map(is_mark, node.decorator_list))
            and not node.name.startswith("test") and not is_fixture(node)]


@pytest.mark.parametrize("path", sorted(TESTS.glob("*.py")), ids=lambda p: p.name)
def test_marks_sit_on_tests(path):
    assert misplaced(ast.parse(path.read_text(encoding="utf-8"))) == []
