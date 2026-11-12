"""The public release tree (`tools/release_tree.py`): the allowlist, the generic detectors and the refusal. Holds in
this repository and in the exported one (where the private list is absent and nothing is excluded)."""
import os
import re
import subprocess
from pathlib import Path

import pytest

from tools import release_tree

ROOT = Path(__file__).resolve().parents[1]
RULES = release_tree.private()
EXCLUDE = RULES.EXCLUDE if RULES else ()


@pytest.fixture(scope="module")
def head():
    return release_tree.head_files()


@pytest.fixture(scope="module")
def export(head):
    return {path: data for path, (_, data) in head.items() if release_tree.public(path, EXCLUDE)}


@pytest.mark.parametrize("path, shipped", [
    ("tensor_engine/graph.py", True), ("docs/papers/tp5.md", True), ("LICENSE", True), ("NOTICE", True),
    ("README.md", True), ("README.md.bak", False), ("notes.txt", False), ("references/papers/tp5/main.tex", False),
])
def test_the_allowlist(path, shipped):
    assert release_tree.public(path, ()) is shipped


def test_the_export_drops_only_the_excluded_paths(head, export):
    dropped = set(head) - set(export)
    assert {"LICENSE", "NOTICE", "README.md", "pyproject.toml", "tools/release_tree.py"} <= set(export)
    assert all(path.startswith(EXCLUDE) for path in dropped), sorted(dropped)
    ignored = subprocess.run(["git", "ls-files", "-ci", "--exclude-standard"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
    assert not set(ignored) & set(export), "a tracked file the .gitignore ignores is exported"


def test_the_export_has_no_secret_or_local_path(export):
    found = release_tree.problems(export, release_tree.GENERIC)
    assert not found, "\n".join(found)


@pytest.mark.parametrize("kind, text", [
    ("secret", 'key = "AKIA' + "Q" * 16 + '"'),
    ("secret", "ASIA" + "Q7" * 8),
    ("secret", "-----BEGIN RSA " + "PRIVATE KEY-----"),
    ("secret", "export R2_SECRET_ACCESS_KEY=" + "a1" * 16),
    ("secret", "aws_secret_access_key = " + "wJ7x" * 10),
    ("secret", '"private_key": "' + "k3" * 12 + '"'),
    ("secret", "Authorization: Bearer " + "eyJ0" * 8),
    ("secret", "github_pat_" + "A1" * 30),
    ("secret", "hf_" + "Ab" * 17),
    ("secret", "endpoint https://" + "0f" * 16 + ".r2.cloudflarestorage.com"),
    ("secret", 'secret = "' + release_tree.AWS_EXAMPLES[1] + 'x9"'),  # not the documented example
    ("local path", "see D:" + "\\Data\\project"),
    ("local path", "see E:" + "\\projects\\x"),
    ("local path", "share \\" + "\\server\\data"),
    ("local path", "c:/us" + "ers/someone/file"),
    ("local path", "/home/" + "john.doe/repo"),
    ("local path", "/Users/" + "someone"),
    ("local path", "cache in /ro" + "ot/.cache"),
    ("local path", "run `/d/" + "Tools/lake`"),
])
def test_each_generic_detector_fires(kind, text):
    assert release_tree.problems({"x.md": f"first\n{text}\n".encode()}, release_tree.GENERIC) == [f"x.md:2: {kind}"]


@pytest.mark.parametrize("text", [
    "Credential=" + release_tree.AWS_EXAMPLES[0],
    "access, secret = " + ", ".join(f'"{key}"' for key in release_tree.AWS_EXAMPLES),
    '{"R2_ACCESS_KEY_ID": "ACCESSKEYPLACEHOLDER"}',  # a placeholder: letters only
    "token_budget = 2e9; max_tokens = 4096; token_ids = torch.arange(16)",
    "secret_sauce = compute_value_v2(x); password_hash = sha256_of_input_v2; seed_token=0x1234abcd5678ef90",
    r"$X:\Omega\to\mathbb R$, the map f:\R^n\to\R, a map F:\Omega\to\R, T:\Theta\to\Theta, a \\ b \\ c",
    "https://arxiv.org/abs/2203.03466, https://api.github.com/users/octocat, path /a/b/c, docs/papers/tp5.md",
])
def test_detectors_ignore_examples_placeholders_code_and_tex(text):
    assert release_tree.problems({"x.md": text.encode()}, release_tree.GENERIC) == []


def test_mentions_of_dropped_files_are_found():
    text = b"see `notes/a.md:3`, not notes/a.mdx or my_notes/a.md\n"
    assert release_tree.problems({"x.md": text}, {}, frozenset({"notes/a.md"})) == ["x.md:1: names a dropped file"]


def test_every_paper_file_has_one_licence_verdict(export):
    rows = release_tree.licence_rows(export[release_tree.LICENCES].decode("utf-8"))
    assert sorted(stem for stem, _ in rows) == sorted(release_tree.paper_stems(export))
    assert {verdict for _, verdict in rows} <= {"ship", "paraphrase", "owner-decides"}


TABLE = ("| file | source | licence | verdict | quoted words |\n|---|---|---|---|---|\n"
         "| a | arXiv 1 | CC BY 4.0 | {} | 3 |\n")


class Rules:
    EXCLUDE = ("internal/",)
    TERMS = {"term": (re.compile("hidden"),)}


@pytest.mark.parametrize("verdict, readme, code", [
    ("ship", b"readme\n", 0), ("paraphrase", b"readme\n", 1), ("ship", b"the hidden word\n", 1),
    ("ship", b"see internal/x.md\n", 1),
])
def test_main_writes_the_tree_only_without_blockers(verdict, readme, code, tmp_path, monkeypatch):
    files = {"README.md": (0o644, readme), "docs/papers/a.md": (0o644, b"# a\n"),
             "tools/run.sh": (0o755, b"#!/bin/sh\n"), release_tree.LICENCES: (0o644, TABLE.format(verdict).encode()),
             "internal/x.md": (0o644, b"private\n")}
    monkeypatch.setattr(release_tree, "private", lambda: Rules)
    monkeypatch.setattr(release_tree, "head_files", lambda: files)
    assert release_tree.main(tmp_path) == code
    written = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()}
    assert written == (set(files) - {"internal/x.md"} if code == 0 else set())
    if code == 0 and os.name == "posix":  # Windows keeps no executable bit
        assert (tmp_path / "tools/run.sh").stat().st_mode & 0o777 == 0o755
