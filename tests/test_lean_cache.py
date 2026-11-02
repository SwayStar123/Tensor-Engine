"""`tools/lean_cache.py` against throwaway repositories and a local bare remote; `lake` itself is replaced."""
import subprocess
import tomllib
from pathlib import Path

import pytest

from tools import lean_cache


def run(cwd: Path, *args: str, input: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          input=input).stdout.strip()


def commit_file(repo: Path, path: str, text: str) -> str:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    run(repo, "add", path)
    run(repo, "commit", "-m", f"{path} {text}")
    return run(repo, "rev-parse", "HEAD")


def configured_repo(path: Path) -> Path:
    path.mkdir()
    run(path, "init", "-b", "master")
    run(path, "config", "user.name", "tester")
    run(path, "config", "user.email", "tester@example.com")
    (path / ".git" / "info" / "exclude").write_text(".lake/\n")
    return path


@pytest.fixture
def lake_calls(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(lean_cache, "lake", fake)
    return calls


def use(monkeypatch, repo: Path) -> None:
    monkeypatch.setattr(lean_cache, "ROOT", repo)
    monkeypatch.setattr(lean_cache, "FORMAL", repo / "formal")
    monkeypatch.setattr(lean_cache, "BUILD", repo / "formal" / ".lake" / "build")


@pytest.fixture
def project(tmp_path, monkeypatch, lake_calls):
    """A working repository with three master commits, pushed to a bare remote named `origin`."""
    remote = tmp_path / "remote.git"
    remote.mkdir()
    run(remote, "init", "--bare", "-b", "master")
    repo = configured_repo(tmp_path / "work")
    commits = [commit_file(repo, "formal/A.lean", str(i)) for i in range(3)]
    run(repo, "remote", "add", "origin", str(remote))
    run(repo, "push", "origin", "master")
    use(monkeypatch, repo)
    return repo, remote, commits


def write_build(repo: Path, files: dict[str, str]) -> None:
    build = repo / "formal" / ".lake" / "build"
    for path, text in files.items():
        (build / path).parent.mkdir(parents=True, exist_ok=True)
        (build / path).write_text(text)


def published(remote: Path) -> list[str]:
    return [line.split("/", 1)[1] for line in run(remote, "for-each-ref", "--format=%(refname:short)",
                                                  "refs/heads/lean-cache").splitlines()]


def test_targets_are_the_lakefiles_default_targets():
    lakefile = tomllib.loads((Path(__file__).resolve().parents[1] / "formal" / "lakefile.toml").read_text())
    assert lean_cache.TARGETS == lakefile["defaultTargets"] and "TensorEngine" in lean_cache.TARGETS


def test_nearest_is_the_closest_cached_ancestor_and_never_a_descendant_or_unrelated_commit(project):
    repo, _, (root, older, head) = project
    unrelated = run(repo, "commit-tree", f"{root}^{{tree}}", "-m", "unrelated")
    assert lean_cache.nearest([root, older, unrelated], head) == older
    assert lean_cache.nearest([older, head], head) == head
    assert lean_cache.nearest([head], older) is None              # a descendant's build is not restored
    assert lean_cache.nearest([unrelated], head) is None
    assert lean_cache.nearest(["0" * 40, older], head) == older   # a commit missing from the clone is skipped


def test_nearest_prefers_the_ancestor_whose_formal_tree_matches_over_a_closer_one(tmp_path, monkeypatch):
    """Lake rebuilds what differs under formal/, so the build to restore is the one with the fewest differing files."""
    repo = configured_repo(tmp_path / "repo")
    use(monkeypatch, repo)
    matching = commit_file(repo, "formal/A.lean", "1")
    commit_file(repo, "docs.md", "a")
    differing = commit_file(repo, "formal/B.lean", "2")
    head = commit_file(repo, "docs.md", "b")
    assert lean_cache.nearest([matching, differing], head) == differing
    run(repo, "rm", "formal/B.lean")
    run(repo, "commit", "-m", "drop B")
    head = commit_file(repo, "docs.md", "c")
    assert lean_cache.nearest([matching, differing], head) == matching


def test_publish_pushes_the_build_without_setup_files_chained_to_the_previous_build(project, lake_calls, capsys):
    repo, remote, (_, older, head) = project
    write_build(repo, {"x/a.olean": "1", "x/a.setup.json": "{}", "b.ilean": "2"})
    lean_cache.publish("origin")
    assert "WARNING" in capsys.readouterr().err                 # no base: a full upload
    assert published(remote) == [head]
    branch = f"refs/heads/lean-cache/{head}"
    assert run(remote, "ls-tree", "-r", "--name-only", branch).splitlines() == ["b.ilean", "x/a.olean"]
    assert run(remote, "rev-list", "--parents", "-n", "1", branch).split()[1:] == []
    assert lake_calls[0][:2] == ("build", "--no-build") and lake_calls[0][2:] == tuple(lean_cache.TARGETS)

    newer = commit_file(repo, "formal/A.lean", "3")
    run(repo, "push", "origin", "master")
    write_build(repo, {"b.ilean": "3"})
    lean_cache.publish("origin")
    assert "WARNING" not in capsys.readouterr().err
    assert sorted(published(remote)) == sorted([head, newer])
    chained = f"refs/heads/lean-cache/{newer}"
    assert run(remote, "rev-parse", f"{chained}^") == run(remote, "rev-parse", branch)
    assert run(remote, "show", f"{chained}:b.ilean") == "3"
    assert run(remote, "show", f"{chained}:x/a.olean") == "1"


def test_publish_refuses_a_commit_that_is_not_on_master_or_has_uncommitted_formal_changes(project):
    repo, _, _ = project
    (repo / "formal" / "A.lean").write_text("dirty")
    with pytest.raises(SystemExit, match="uncommitted"):
        lean_cache.publish("origin")
    run(repo, "checkout", "--", "formal/A.lean")
    commit_file(repo, "formal/A.lean", "local only")
    with pytest.raises(SystemExit, match="only master builds"):
        lean_cache.publish("origin")


def test_fetch_restores_the_nearest_builds_tree_replacing_the_old_build(project, lake_calls, capsys):
    repo, remote, (_, older, head) = project
    write_build(repo, {"x/a.olean": "1", "gone": "old"})
    run(repo, "checkout", "-q", older)
    lean_cache.publish("origin")                                # the cached build of the middle commit
    run(repo, "checkout", "-q", "master")
    write_build(repo, {"stale": "x"})
    (repo / "formal" / ".lake" / "build" / "gone").unlink()
    lean_cache.fetch("origin")
    build = repo / "formal" / ".lake" / "build"
    assert lake_calls[-1] == ("exe", "cache", "get")
    assert sorted(p.relative_to(build).as_posix() for p in build.rglob("*") if p.is_file()) == ["gone", "x/a.olean"]
    assert (build / "x" / "a.olean").read_text() == "1"
    assert not build.with_name("build.restoring").exists()
    assert f"restored the build of {older[:12]} (1 commits behind HEAD)" in capsys.readouterr().out


def test_fetch_without_a_cached_ancestor_leaves_the_build_and_says_so(project, capsys):
    repo, _, _ = project
    write_build(repo, {"keep": "1"})
    lean_cache.fetch("origin")
    assert (repo / "formal" / ".lake" / "build" / "keep").exists()
    assert "from scratch" in capsys.readouterr().out


def test_fetch_in_a_shallow_clone_deepens_to_reach_the_cached_commit(project, tmp_path, monkeypatch, capsys):
    repo, remote, (root, _, head) = project
    write_build(repo, {"x/a.olean": "1"})
    run(repo, "checkout", "-q", root)
    lean_cache.publish("origin")
    run(repo, "checkout", "-q", "master")
    shallow = tmp_path / "shallow"
    run(tmp_path, "clone", "-q", "--depth", "1", f"file://{remote}", str(shallow))
    assert run(shallow, "rev-parse", "--is-shallow-repository") == "true"
    assert subprocess.run(["git", "cat-file", "-e", root], cwd=shallow).returncode        # beyond the boundary
    use(monkeypatch, shallow)
    lean_cache.fetch("origin")
    assert (shallow / "formal" / ".lake" / "build" / "x" / "a.olean").read_text() == "1"
    assert f"restored the build of {root[:12]} (2 commits behind HEAD)" in capsys.readouterr().out


def test_fetch_stops_when_the_clone_cannot_be_deepened(project, tmp_path, monkeypatch):
    repo, remote, (root, _, _) = project
    write_build(repo, {"x/a.olean": "1"})
    run(repo, "checkout", "-q", root)
    lean_cache.publish("origin")
    shallow = tmp_path / "shallow"
    run(tmp_path, "clone", "-q", "--depth", "1", f"file://{remote}", str(shallow))
    use(monkeypatch, shallow)
    real = lean_cache.git

    def no_deepening(*args, **kwargs):
        return real(*(("fetch", "--depth=1", "origin") if args[:1] == ("fetch",) and "--deepen" in args[1] else args),
                    **kwargs)

    monkeypatch.setattr(lean_cache, "git", no_deepening)
    with pytest.raises(SystemExit, match="cannot deepen"):
        lean_cache.fetch("origin")
