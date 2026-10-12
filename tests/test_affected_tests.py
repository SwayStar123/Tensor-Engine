import json
from pathlib import Path
import subprocess

import pytest

from tools.affected_tests import changed_paths, select_tests


def write(repo: Path, path: str, text: str = "") -> None:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


@pytest.fixture
def mini_repo(tmp_path: Path) -> Path:
    write(tmp_path, "tensor_engine/core.py")
    write(tmp_path, "tensor_engine/other.py")
    write(tmp_path, "tests/test_core.py")
    write(tmp_path, "tests/test_other.py")
    write(tmp_path, "tests/nested/test_nested.py")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=tmp_path, check=True)
    return tmp_path


def dependency_map(
    repo: Path,
    value: dict[str, list[str]],
    *,
    collected: list[str] | None = None,
    exit_status: int = 0,
    incomplete_reasons: list[str] | None = None,
    revision: str | None = None,
    unselectable: list[str] | None = None,
) -> Path:
    path = repo / "dependencies.json"
    if collected is None:
        collected = [
            "tests/nested/test_nested.py", "tests/test_core.py", "tests/test_other.py"
        ]
    if revision is None:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
    payload = {
        "revision": revision,
        "exit_status": exit_status,
        "incomplete_reasons": incomplete_reasons or [],
        "selected_items": [],
        "run_items": [],
        "unselectable_tests": unselectable or [],
        "collected_tests": collected,
        "dependencies": value,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_selects_exact_recorded_consumers_and_changed_test(mini_repo: Path) -> None:
    path = dependency_map(
        mini_repo,
        {
            "tests/test_core.py": ["tensor_engine/core.py", "docs/core.json"],
            "tests/test_other.py": ["tensor_engine/other.py"],
            "tests/nested/test_nested.py": ["tensor_engine/core.py"],
        },
    )

    selected = select_tests(
        mini_repo,
        ["tensor_engine/core.py", "tests/test_other.py"],
        path,
    )

    assert selected == {
        "tests/nested/test_nested.py": "recorded dependency changed: tensor_engine/core.py",
        "tests/test_core.py": "recorded dependency changed: tensor_engine/core.py",
        "tests/test_other.py": "test file changed",
    }


def test_unselectable_test_is_in_every_affected_selection(mini_repo: Path) -> None:
    path = dependency_map(
        mini_repo,
        {
            "tests/test_core.py": ["tensor_engine/core.py"],
            "tests/test_other.py": ["tensor_engine/other.py"],
            "tests/nested/test_nested.py": [],
        },
        unselectable=["tests/test_other.py"],
    )

    selected = select_tests(mini_repo, ["tensor_engine/core.py"], path)

    assert selected == {
        "tests/test_core.py": "recorded dependency changed: tensor_engine/core.py",
        "tests/test_other.py": "test started a child process during dependency recording",
    }


@pytest.mark.parametrize(
    ("changed", "map_value", "reason"),
    [
        (["tensor_engine/core.py"], None, "no dependency map"),
        (["tensor_engine/new.py"], {"tests/test_core.py": ["tensor_engine/core.py"]}, "not recorded"),
        (["tests/test_other.py"], {"tests/test_core.py": []}, "not collected"),
        (["tests/conftest.py"], {"tests/test_core.py": ["tests/conftest.py"]}, "configuration"),
        (["tests/nested/conftest.py"], {"tests/test_core.py": ["tests/nested/conftest.py"]}, "configuration"),
        (["pyproject.toml"], {"tests/test_core.py": ["pyproject.toml"]}, "configuration"),
        (["pytest.ini"], {"tests/test_core.py": ["pytest.ini"]}, "configuration"),
    ],
)
def test_expected_fallbacks_select_everything(
    mini_repo: Path,
    changed: list[str],
    map_value: dict[str, list[str]] | None,
    reason: str,
) -> None:
    path = dependency_map(mini_repo, map_value) if map_value is not None else None

    selected = select_tests(mini_repo, changed, path)

    assert set(selected) == {
        "tests/nested/test_nested.py",
        "tests/test_core.py",
        "tests/test_other.py",
    }
    assert all(reason in message for message in selected.values())


def test_invalid_map_selects_everything(mini_repo: Path) -> None:
    path = mini_repo / "invalid.json"
    path.write_text("[]", encoding="utf-8")

    selected = select_tests(mini_repo, ["tensor_engine/core.py"], path)

    assert len(selected) == 3
    assert all("cannot read dependency map" in reason for reason in selected.values())


def test_partial_and_failed_maps_select_everything(mini_repo: Path) -> None:
    partial = dependency_map(
        mini_repo,
        {
            "tests/test_core.py": ["tensor_engine/core.py"],
            "tests/test_other.py": ["tensor_engine/other.py"],
        },
        collected=["tests/test_core.py"],
    )
    selected = select_tests(mini_repo, ["tensor_engine/core.py"], partial)
    assert len(selected) == 3
    assert all("did not collect" in reason for reason in selected.values())

    failed = dependency_map(
        mini_repo,
        {"tests/test_core.py": ["tensor_engine/core.py"]},
        exit_status=1,
    )
    selected = select_tests(mini_repo, ["tensor_engine/core.py"], failed)
    assert len(selected) == 3
    assert all("run failed" in reason for reason in selected.values())


def test_windows_paths_are_normalized(mini_repo: Path) -> None:
    path = dependency_map(
        mini_repo,
        {"tests\\test_core.py": ["tensor_engine\\core.py"]},
    )

    selected = select_tests(mini_repo, ["tensor_engine/core.py"], path)

    assert set(selected) == {"tests/test_core.py"}


def test_revision_mismatch_requires_all_differences_in_changed_set(
    mini_repo: Path,
) -> None:
    old_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=mini_repo, text=True
    ).strip()
    path = dependency_map(
        mini_repo,
        {
            "tests/test_core.py": ["tensor_engine/core.py"],
            "tests/test_other.py": ["tensor_engine/other.py"],
        },
        revision=old_revision,
    )
    write(mini_repo, "tensor_engine/core.py", "changed\n")
    write(mini_repo, "tensor_engine/other.py", "also changed\n")
    subprocess.run(["git", "commit", "-qam", "new revision"], cwd=mini_repo, check=True)

    refused = select_tests(mini_repo, ["tensor_engine/core.py"], path)
    accepted = select_tests(
        mini_repo,
        ["tensor_engine/core.py", "tensor_engine/other.py"],
        path,
    )

    assert len(refused) == 3
    assert all("outside changed set" in reason for reason in refused.values())
    assert set(accepted) == {"tests/test_core.py", "tests/test_other.py"}


def test_changed_paths_includes_branch_worktree_and_untracked(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    write(tmp_path, "committed.py", "before\n")
    write(tmp_path, "working.py", "before\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=tmp_path, check=True)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    write(tmp_path, "committed.py", "after\n")
    subprocess.run(["git", "commit", "-qam", "branch"], cwd=tmp_path, check=True)
    write(tmp_path, "working.py", "after\n")
    write(tmp_path, "untracked.py")

    changed = changed_paths(tmp_path, base)

    assert changed == ["committed.py", "untracked.py", "working.py"]
