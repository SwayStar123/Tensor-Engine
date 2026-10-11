"""Conservatively select test files affected by a git change."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
from pathlib import Path, PurePosixPath
import subprocess


SOURCE_ROOTS = ("tests", "tensor_engine", "tools", "experiments")
DATA_ROOTS = ("tests/golden", "formal", "docs", "references", "tensor_engine")
CONFIG_NAMES = {"pyproject.toml", "pytest.ini", "tox.ini", "setup.cfg"}
CLAIMS_STALENESS_TESTS = {
    "tests/test_claims.py",
    "tests/test_claims_solver.py",
    "tests/test_coefficient_certificates.py",
    "tests/test_rulecheck.py",
}


def _module(path: str) -> str:
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _literal_path(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _literal_path(node.left)
        right = _literal_path(node.right)
        return f"{left}/{right}" if left is not None and right is not None else None
    if isinstance(node, ast.Call):
        name = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else ""
        )
        if name in {"Path", "PurePath", "join", "joinpath"}:
            values = [_literal_path(arg) for arg in node.args]
            if values and all(value is not None for value in values):
                prefix = _literal_path(node.func.value) if name == "joinpath" else None
                return "/".join(([prefix] if prefix else []) + values)  # type: ignore[list-item]
    return None


class SourceInfo(ast.NodeVisitor):
    def __init__(self, module: str, known: set[str], package: str) -> None:
        self.module = module
        self.package = package
        self.known = known
        self.imports: set[str] = set()
        self.paths: set[str] = set()
        self.unresolved_dynamic = False
        self.lean = False
        self.importlib_names = {"importlib"}
        self.import_module_names: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.update(alias.name for alias in node.names)
        for alias in node.names:
            if alias.name == "importlib":
                self.importlib_names.add(alias.asname or alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        package = self.package.split(".") if self.package else []
        if node.level:
            keep = len(package) - node.level + 1
            base = ".".join(package[:keep] + ([node.module] if node.module else []))
        else:
            base = node.module or ""
        if base:
            self.imports.add(base)
        for alias in node.names:
            candidate = f"{base}.{alias.name}" if base else alias.name
            if candidate in self.known:
                self.imports.add(candidate)
            if not node.level and node.module == "importlib" and alias.name == "import_module":
                self.import_module_names.add(alias.asname or alias.name)

    def _dynamic_import(self, node: ast.Call) -> None:
        if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
            self.unresolved_dynamic = True
            return
        target = node.args[0].value
        if target.startswith("."):
            package = self.package
            if len(node.args) > 1:
                argument = node.args[1]
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    package = argument.value
                elif not (isinstance(argument, ast.Name) and argument.id == "__package__"):
                    self.unresolved_dynamic = True
                    return
            level = len(target) - len(target.lstrip("."))
            parts = package.split(".") if package else []
            if level > len(parts):
                self.unresolved_dynamic = True
                return
            suffix = target[level:]
            target = ".".join(parts[:len(parts) - level + 1] + ([suffix] if suffix else []))
        self.imports.add(target)

    def visit_Call(self, node: ast.Call) -> None:
        is_import_module = (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.importlib_names
            and node.func.attr == "import_module"
        ) or (isinstance(node.func, ast.Name) and node.func.id in self.import_module_names)
        if is_import_module or (isinstance(node.func, ast.Name) and node.func.id == "__import__"):
            self._dynamic_import(node)
        value = _literal_path(node)
        if value:
            self.paths.add(value)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            value = node.value.replace("\\", "/")
            if any(value == root or value.startswith(root + "/") for root in DATA_ROOTS):
                self.paths.add(value)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "lean":
            self.lean = True
        self.generic_visit(node)


def _python_files(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix()
        for name in SOURCE_ROOTS
        if (root / name).exists()
        for path in (root / name).rglob("*.py")
    )


def _all_tests(files: list[str], reason: str) -> dict[str, str]:
    return {
        path: reason
        for path in files
        if path.startswith("tests/") and PurePosixPath(path).name.startswith("test_")
    }


def select_tests(root: Path, changed: list[str]) -> dict[str, str]:
    """Return ``{test file: reason}`` for repository-relative changed paths."""
    root = root.resolve()
    files = _python_files(root)
    tests = [
        path for path in files
        if path.startswith("tests/") and PurePosixPath(path).name.startswith("test_")
    ]
    known = {_module(path): path for path in files}
    info: dict[str, SourceInfo] = {}
    for path in files:
        try:
            tree = ast.parse((root / path).read_text(encoding="utf-8"), filename=path)
        except (OSError, SyntaxError) as error:
            return _all_tests(files, f"all tests: cannot analyze {path}: {error}")
        module = _module(path)
        package = module if PurePosixPath(path).name == "__init__.py" else module.rpartition(".")[0]
        parsed = SourceInfo(module, set(known), package)
        parsed.visit(tree)
        info[path] = parsed

    changed = sorted({PurePosixPath(path).as_posix().lstrip("./") for path in changed})
    for path in changed:
        if path in CONFIG_NAMES or path == "tests/conftest.py" or path == "tensor_engine/__init__.py":
            return _all_tests(files, f"all tests: global input changed: {path}")

    changed_modules = {_module(path) for path in changed if path.endswith(".py") and _module(path) in known}
    unattributed = [
        path for path in changed
        if not (
            path in files
            or any(path == base or path.startswith(base + "/") for base in DATA_ROOTS)
            or path in {"CLAUDE.md", "README.md"}
            or path.startswith(".github/")
        )
    ]
    if unattributed:
        return _all_tests(files, f"all tests: cannot attribute {unattributed[0]}")
    reverse: dict[str, set[str]] = defaultdict(set)
    for path, parsed in info.items():
        for imported in parsed.imports:
            candidate = imported
            while candidate:
                if candidate in known:
                    reverse[known[candidate]].add(path)
                    break
                candidate = candidate.rpartition(".")[0]
            parts = imported.split(".")
            for length in range(1, len(parts)):
                package = ".".join(parts[:length])
                package_path = known.get(package)
                if package_path and PurePosixPath(package_path).name == "__init__.py":
                    reverse[package_path].add(path)
    for conftest in (path for path in files if PurePosixPath(path).name == "conftest.py"):
        directory = str(PurePosixPath(conftest).parent)
        for test in tests:
            if test.startswith(directory + "/"):
                reverse[conftest].add(test)

    def consumers(paths: set[str]) -> set[str]:
        queue = deque(paths)
        reached = set(paths)
        while queue:
            dependency = queue.popleft()
            for consumer in reverse[dependency]:
                if consumer not in reached:
                    reached.add(consumer)
                    queue.append(consumer)
        return reached

    queue = deque(known[module] for module in changed_modules)
    reached = consumers(set(queue))
    dependency_reached = set(reached)

    dynamic_tests: dict[str, str] = {}
    if changed_modules:
        for culprit, parsed in info.items():
            if parsed.unresolved_dynamic:
                for test in consumers({culprit}) & set(tests):
                    reached.add(test)
                    dynamic_tests[test] = culprit

    selected: dict[str, str] = {}
    for test in tests:
        if test in reached:
            sources = sorted(path for path in changed if path == test or _module(path) in changed_modules)
            if test in dynamic_tests and test not in dependency_reached:
                selected[test] = f"may reach unresolved dynamic import in {dynamic_tests[test]}"
            else:
                selected[test] = f"imports changed module ({', '.join(sources)})"

    for path in changed:
        if path.startswith("tests/") and path.endswith(".py") and path in tests:
            selected[path] = "test file changed"
        if path.endswith("conftest.py") and path.startswith("tests/"):
            directory = str(PurePosixPath(path).parent)
            for test in tests:
                if test.startswith(directory + "/"):
                    selected[test] = f"scoped conftest changed: {path}"

    data_changes = [
        path for path in changed
        if path not in files
        and not path.startswith("formal/")
        and any(path == base or path.startswith(base + "/") for base in DATA_ROOTS)
    ]
    attributed_data: set[str] = set()
    for source, parsed in info.items():
        for reference in parsed.paths:
            normalized = reference.replace("\\", "/").removeprefix("./")
            for path in data_changes:
                if path == normalized or path.startswith(normalized.rstrip("/") + "/"):
                    attributed_data.add(path)
                    for test in consumers({source}) & set(tests):
                        selected.setdefault(test, f"references changed data path {path}")
    formal_changes = [path for path in changed if path.startswith("formal/")]
    if formal_changes:
        generated = any(
            path.startswith("formal/TensorEngine/Generated/") or path.startswith("formal/TensorEngine/Axioms/")
            for path in formal_changes
        )
        if generated:
            for test in CLAIMS_STALENESS_TESTS & set(tests):
                selected.setdefault(test, f"generated Lean changed: {formal_changes[0]}")
        else:
            owners = {
                source for source, parsed in info.items()
                if parsed.lean or any(ref == "formal" or ref.startswith("formal/") for ref in parsed.paths)
            }
            for test in consumers(owners) & set(tests):
                selected.setdefault(test, f"formal source changed: {formal_changes[0]}")
            if not owners:
                return _all_tests(files, f"all tests: cannot attribute data path {formal_changes[0]}")
    unattributed_data = set(data_changes) - attributed_data - set(formal_changes)
    if unattributed_data:
        path = sorted(unattributed_data)[0]
        return _all_tests(files, f"all tests: cannot attribute data path {path}")
    return dict(sorted(selected.items()))


def changed_paths(root: Path, base: str | None) -> list[str]:
    if base is None:
        base = subprocess.check_output(
            ["git", "merge-base", "master", "HEAD"], cwd=root, text=True
        ).strip()
    output = subprocess.check_output(
        ["git", "diff", "--name-only", base, "--"], cwd=root, text=True
    )
    return output.splitlines()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", help="git base ref (default: merge-base with master)")
    parser.add_argument("--why", action="store_true", help="print each selection reason")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for path, reason in select_tests(root, changed_paths(root, args.base)).items():
        print(f"{path}\t{reason}" if args.why else path)


if __name__ == "__main__":
    main()
