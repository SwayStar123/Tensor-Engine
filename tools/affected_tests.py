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


def _read_map(
    path: Path,
) -> tuple[dict[str, set[str]], list[str], str, int, list[str], list[str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("dependency map must be an object")
    required = {
        "dependencies",
        "collected_tests",
        "revision",
        "exit_status",
        "incomplete_reasons",
        "selected_items",
        "run_items",
        "unselectable_tests",
    }
    if set(value) != required:
        raise ValueError(f"dependency map must contain {sorted(required)}")
    entries = value["dependencies"]
    collected = value["collected_tests"]
    revision = value["revision"]
    exit_status = value["exit_status"]
    incomplete_reasons = value["incomplete_reasons"]
    unselectable = value["unselectable_tests"]
    if not isinstance(entries, dict):
        raise ValueError("dependency map dependencies must be an object")
    if not isinstance(collected, list) or not all(isinstance(test, str) for test in collected):
        raise ValueError("dependency map collected_tests must be a list of paths")
    if not isinstance(revision, str) or not isinstance(exit_status, int):
        raise ValueError("dependency map revision/exit_status are invalid")
    if not isinstance(incomplete_reasons, list) or not all(
        isinstance(reason, str) for reason in incomplete_reasons
    ):
        raise ValueError("dependency map incomplete_reasons must be a list of strings")
    if not isinstance(unselectable, list) or not all(
        isinstance(test, str) for test in unselectable
    ):
        raise ValueError("dependency map unselectable_tests must be a list of paths")
    for name in ("selected_items", "run_items"):
        if not isinstance(value[name], list) or not all(
            isinstance(nodeid, str) for nodeid in value[name]
        ):
            raise ValueError(f"dependency map {name} must be a list of node IDs")
    if set(value["selected_items"]) - set(value["run_items"]):
        incomplete_reasons.append("not every selected test item ran")
    result: dict[str, set[str]] = {}
    for test, dependencies in entries.items():
        if not isinstance(test, str) or not isinstance(dependencies, list):
            raise ValueError("dependency map entries must be path/list pairs")
        if not all(isinstance(dependency, str) for dependency in dependencies):
            raise ValueError(f"dependencies for {test} must be paths")
        result[_normalize(test)] = {_normalize(dependency) for dependency in dependencies}
    return (
        result,
        sorted({_normalize(test) for test in collected}),
        revision,
        exit_status,
        incomplete_reasons,
        sorted({_normalize(test) for test in unselectable}),
    )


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
        dependency_map, collected, revision, exit_status, incomplete_reasons, unselectable = (
            _read_map(map_path)
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return _all_tests(tests, f"cannot read dependency map {map_path}: {error}")

    if exit_status != 0:
        return _all_tests(tests, f"dependency run failed with exit status {exit_status}")
    if incomplete_reasons:
        return _all_tests(tests, f"dependency run was incomplete: {incomplete_reasons[0]}")
    missing_collected = set(tests) - set(collected)
    if missing_collected:
        return _all_tests(
            tests,
            f"dependency run did not collect {sorted(missing_collected)[0]}",
        )
    current_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    if revision != current_revision:
        try:
            revision_changes = set(_git_lines(root, "diff", "--name-only", revision, current_revision, "--"))
        except subprocess.CalledProcessError:
            return _all_tests(tests, f"dependency map revision is unavailable: {revision}")
        outside_changes = revision_changes - set(changed)
        if outside_changes:
            return _all_tests(
                tests,
                f"files outside changed set differ from map revision: {sorted(outside_changes)[0]}",
            )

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
    for test in unselectable:
        if test in test_set:
            selected[test] = "test started a child process during dependency recording"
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
