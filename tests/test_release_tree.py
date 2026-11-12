"""The public release tree (`tools/release_tree.py`): what it drops, what it must never contain, and its refusal."""
import subprocess
from pathlib import Path

import pytest

from tools import release_tree

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_ONLY = {"secret", "local path", "private line"}  # never in the export; the other kinds block the release


@pytest.fixture(scope="module")
def head():
    return release_tree.head_files()


@pytest.fixture(scope="module")
def export(head):
    return {path: data for path, data in head.items() if release_tree.public(path)}


@pytest.mark.parametrize("path, shipped", [
    ("CLAUDE.md", False), ("results/pro_prompts/P1.md", False), ("docs/cloud_leads/1.md", False),
    ("docs/cloud_tasks.md", False), ("notes.txt", False), ("references/papers/tp5/main.tex", False),
    ("tensor_engine/graph.py", True), ("docs/papers/tp5.md", True), ("LICENSE", True), ("NOTICE", True),
])
def test_the_allowlist(path, shipped):
    assert release_tree.public(path) is shipped


def test_the_export_drops_only_the_excluded_paths(head, export):
    """Holds in this repository and in the exported one, which has nothing left to drop."""
    dropped = set(head) - set(export)
    assert {"LICENSE", "NOTICE", "README.md", "pyproject.toml", "tools/release_tree.py"} <= set(export)
    assert all(path.startswith(release_tree.EXCLUDE) for path in dropped), sorted(dropped)
    ignored = subprocess.run(["git", "ls-files", "-ci", "--exclude-standard"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
    assert not set(ignored) & set(export), "a tracked file the .gitignore ignores (e.g. results/) is exported"


def test_the_export_has_no_secret_local_path_or_private_line(export):
    found = [line for line in release_tree.problems(export) if line.rsplit(": ", 1)[1] in SHIPPED_ONLY]
    assert not found, "\n".join(found)


@pytest.mark.parametrize("kind, text", [
    ("secret", 'key = "AKIA' + "Q" * 16 + '"'),
    ("secret", "-----BEGIN RSA PRIVATE KEY-----"),
    ("secret", "R2_SECRET_ACCESS_KEY='" + "a1" * 16 + "'"),
    ("secret", "endpoint https://" + "0f" * 16 + ".r2.cloudflarestorage.com"),
    ("local path", "see D:" + "\\MyStuff\\project"),
    ("local path", "C:" + "/Users/someone/file"),
    ("local path", "/home/" + "user/repo"),
    ("private line", "an lr" + "-free step"),
    ("internal process", "docs/cloud" + "_leads/1.md"),
    ("internal process", "a Co" + "dex review"),
])
def test_each_detector_fires(kind, text):
    assert release_tree.problems({"x.md": f"first\n{text}\n".encode()}) == [f"x.md:2: {kind}"]


@pytest.mark.parametrize("text", [
    "Credential=AKIA" + "IOSFODNN7EXAMPLE",          # AWS's documented example key
    '{"R2_ACCESS_KEY_ID": "ACCESSKEYPLACEHOLDER"}',  # a placeholder: letters only
    r"$X:\Omega\to\mathbb R$, the map f:\R^n\to\R",
    "parameter-free norms; a learning rate held free of the width",
])
def test_detectors_ignore_examples_placeholders_and_tex(text):
    assert release_tree.problems({"x.md": text.encode()}) == []


def test_every_paper_file_has_one_licence_verdict(export):
    verdicts = release_tree.licence_rows(export[release_tree.LICENCES].decode("utf-8"))
    papers = {Path(path).stem for path in export if path.startswith("docs/papers/") and path.endswith(".md")}
    assert set(verdicts) == papers - {"index", "licences"}
    assert set(verdicts.values()) <= {"ship", "paraphrase", "owner-decides"}


TABLE = ("| file | source | licence | verdict | quoted words |\n|---|---|---|---|---|\n"
         "| a | arXiv 1 | CC BY 4.0 | {} | 3 |\n")


@pytest.mark.parametrize("verdict, code", [("ship", 0), ("paraphrase", 1)])
def test_main_writes_the_tree_only_without_blockers(verdict, code, tmp_path, monkeypatch):
    files = {"README.md": b"readme\n", "docs/papers/a.md": b"# a\n",
             release_tree.LICENCES: TABLE.format(verdict).encode(), "CLAUDE.md": b"internal\n"}
    monkeypatch.setattr(release_tree, "head_files", lambda: files)
    assert release_tree.main(tmp_path) == code
    written = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()}
    assert written == (set(files) - {"CLAUDE.md"} if code == 0 else set())
