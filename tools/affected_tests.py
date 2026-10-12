"""Select tests from dependencies recorded by the pytest dependency plugin."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess


CONFIG_NAMES = {"pyproject.toml", "pytest.ini", "tox.ini", "setup.cfg"}


def _test_files(root: Path) -> list[str]:
    tests = root / "tests"
    if not tests.exists():
        return []
    return sorted(
        path.relative_to(root).as_posix()
        for path in tests.rglob("test*.py")
        if path.is_file()
    )


def _all_tests(tests: list[str], reason: str) -> dict[str, str]:
    return {test: f"all tests: {reason}" for test in tests}


def _normalize(path: str) -> str:
    return PurePosixPath(path.replace("\\", "/")).as_posix().removeprefix("./")


def _read_map(path: Path) -> dict[str, set[str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("dependency map must be an object")
    result: dict[str, set[str]] = {}
    for test, dependencies in value.items():
        if not isinstance(test, str) or not isinstance(dependencies, list):
            raise ValueError("dependency map entries must be path/list pairs")
        if not all(isinstance(dependency, str) for dependency in dependencies):
            raise ValueError(f"dependencies for {test} must be paths")
        result[_normalize(test)] = {_normalize(dependency) for dependency in dependencies}
    return result


def select_tests(
    root: Path,
    changed: list[str],
    map_path: Path | None = None,
) -> dict[str, str]:
    """Return selected test files and the reason each was selected."""
    root = root.resolve()
    tests = _test_files(root)
    changed = sorted({_normalize(path) for path in changed})
    if map_path is None:
        return _all_tests(tests, "no dependency map")
    try:
        dependency_map = _read_map(map_path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return _all_tests(tests, f"cannot read dependency map {map_path}: {error}")

    for path in changed:
        name = PurePosixPath(path).name
        if name in CONFIG_NAMES or name == "conftest.py":
            return _all_tests(tests, f"pytest configuration changed: {path}")

    test_set = set(tests)
    changed_tests = {path for path in changed if path in test_set}
    missing_tests = changed_tests - dependency_map.keys()
    if missing_tests:
        return _all_tests(
            tests,
            f"changed test was not collected: {sorted(missing_tests)[0]}",
        )

    recorded = set().union(*dependency_map.values()) if dependency_map else set()
    unrecorded = [path for path in changed if path not in test_set and path not in recorded]
    if unrecorded:
        return _all_tests(tests, f"changed file was not recorded: {unrecorded[0]}")

    selected: dict[str, str] = {}
    for test in sorted(changed_tests):
        selected[test] = "test file changed"
    changed_set = set(changed)
    for test, dependencies in sorted(dependency_map.items()):
        affected = sorted(changed_set & dependencies)
        if affected and test in test_set:
            selected.setdefault(test, f"recorded dependency changed: {', '.join(affected)}")
    return selected


def _git_lines(root: Path, *args: str) -> list[str]:
    output = subprocess.check_output(["git", *args], cwd=root, text=True)
    return output.splitlines()


def changed_paths(root: Path, base: str | None) -> list[str]:
    """Return committed, staged, unstaged, and untracked paths changed from base."""
    if base is None:
        base = subprocess.check_output(
            ["git", "merge-base", "master", "HEAD"], cwd=root, text=True
        ).strip()
    paths = set(_git_lines(root, "diff", "--name-only", f"{base}..HEAD", "--"))
    paths.update(_git_lines(root, "diff", "--name-only", "HEAD", "--"))
    paths.update(_git_lines(root, "ls-files", "--others", "--exclude-standard"))
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="git base ref")
    parser.add_argument(
        "--map",
        type=Path,
        default=os.environ.get("TENSOR_ENGINE_DEPENDENCY_MAP"),
        help="JSON dependency map (default: TENSOR_ENGINE_DEPENDENCY_MAP)",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for path, reason in select_tests(root, changed_paths(root, args.base), args.map).items():
        print(f"{path}\t{reason}")


if __name__ == "__main__":
    main()
