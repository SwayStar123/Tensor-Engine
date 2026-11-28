"""The public release tree (`tools/release_tree.py`): the allowlist, the generic detectors, the citation rewrite and
the refusal. Holds in this repository and in the exported one (where the private list is absent, nothing is excluded
and nothing is left to cite)."""
import os
import re
import subprocess
from pathlib import Path

import pytest

from tests import known_misses
from tools import release_tree

ROOT = Path(__file__).resolve().parents[1]
RULES = release_tree.private()
EXCLUDE = RULES.EXCLUDE if RULES else ()


@pytest.fixture(scope="module")
def head():
    return release_tree.head_files()


@pytest.fixture(scope="module")
def export(head):
    """The public tree's texts: here the export, in the exported tree itself."""
    files = release_tree.export(head, RULES) if RULES else head
    return {path: data for path, (_, data) in files.items()}


@pytest.mark.parametrize("path, shipped", [
    ("tensor_engine/graph.py", True), ("tensor_engine/primitives/norm.py", True), ("docs/findings.md", True),
    ("formal/TensorEngine/Proofs/A/B.lean", True), ("tools/bootstrap.sh", True), ("LICENSE", True), ("NOTICE", True),
    ("README.md", True), ("CONTRIBUTING.md", True), ("README.md.bak", False), ("notes.txt", False),
    ("references/papers/tp5/main.tex", False), ("docs/todo.md", False), ("docs/new_note.md", False),
    ("tools/sub/x.sh", False), ("tensor_engine/graph.pyc", False), ("xtensor_engine/graph.py", False),
])
def test_the_allowlist(path, shipped):
    assert release_tree.public(path, ()) is shipped


def test_every_file_of_head_is_allowlisted_or_excluded(head, export):
    assert {"LICENSE", "NOTICE", "README.md", "CONTRIBUTING.md", "pyproject.toml", "tools/release_tree.py"} <= set(export)
    assert release_tree.unreviewed(head, EXCLUDE) == []
    ignored = subprocess.run(["git", "ls-files", "-ci", "--exclude-standard"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
    assert not set(ignored) & set(export), "a tracked file the .gitignore ignores is exported"


def test_the_export_has_no_secret_or_local_path(export):
    found = release_tree.problems(release_tree.readable({path: (0, data) for path, data in export.items()}),
                                  release_tree.GENERIC)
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
    "https://arxiv.org/abs/2203.03466, https://api.github.com/users/octocat, path /a/b/c, docs/todo.md",
])
def test_detectors_ignore_examples_placeholders_code_and_tex(text):
    assert release_tree.problems({"x.md": text.encode()}, release_tree.GENERIC) == []


def test_binary_files_and_paths_are_read():
    files = {"a.bin": (0o644, b"\0data"), "docs/hidden.md": (0o644, b"text\n")}
    assert release_tree.problems(release_tree.readable(files), {"term": (re.compile("hidden"),)}) == [
        "a.bin:1: binary file (unscanned)", "docs/hidden.md (path):1: term"]


def test_mentions_of_dropped_files_are_found():
    text = b"see `notes/a.md:3`, not notes/a.mdx or my_notes/a.md\n"
    assert release_tree.problems({"x.md": text}, {}, frozenset({"notes/a.md"})) == ["x.md:1: names a dropped file"]


def test_mentions_below_a_dropped_dir_are_found():
    text = b"see `lib/a.md`\nand lib/\nnot mylib/a.md\nhttps://host/blob/main/lib/a.md, ./lib/b.md\n"
    assert release_tree.problems({"x.md": text}, {}, frozenset({"lib/"})) == [
        "x.md:1: names a dropped file", "x.md:2: names a dropped file", "x.md:4: names a dropped file"]


CITATIONS = {"lib/a.md": "A Paper (arXiv:2001.00001)"}


@pytest.mark.parametrize("text, cited", [
    ("see `lib/a.md`.", "see A Paper (arXiv:2001.00001)."),
    ("(`lib/a.md:3,7-9`, §4.1)", "(A Paper (arXiv:2001.00001), §4.1)"),
    ("rows (lib/a.md:72, 83) and `lib/a.md` 9b item 4;",
     "rows (A Paper (arXiv:2001.00001)) and A Paper (arXiv:2001.00001);"),
    ("_SOURCE = \"lib/a.md\"", "_SOURCE = \"A Paper (arXiv:2001.00001)\""),
    ("`lib/a.md`:62 and `lib/a.md` 9a.1", "A Paper (arXiv:2001.00001) and A Paper (arXiv:2001.00001)"),
    ("not mylib/a.md, lib/a.mdx or lib/b.md", "not mylib/a.md, lib/a.mdx or lib/b.md"),
])
def test_cite_rewrites_each_reference_into_its_citation(text, cited):
    assert release_tree.cite({"x.py": text.encode()}, CITATIONS) == {"x.py": cited.encode()}


@pytest.mark.parametrize("citation", ["Don't (arXiv:1)", 'a "b"', "a `b`", "a|b", "a {b}", "a -/ b", "a /- b"])
def test_cite_refuses_a_citation_unsafe_in_a_string_or_table(citation):
    with pytest.raises(ValueError, match="unsafe"):
        release_tree.cite({}, {"lib/a.md": citation})


def test_path_keyed_json_listings_lose_the_dropped_paths():
    listing = b'{\n "a.py": 1,\n "lib/a.md": 2\n}\n'
    assert release_tree.unlisted(listing, {"lib/a.md"}) == b'{\n "a.py": 1\n}\n'
    assert release_tree.unlisted(listing, {"x.md"}) == listing
    assert release_tree.unlisted(b'{ "lib/a.md":2}', {"lib/a.md"}) == b'{ "lib/a.md":2}'  # not reproducible: kept


class Rules:
    EXCLUDE = ("internal/", "lib/")
    CITED_DIRS = ("lib/",)
    TERMS = {"term": (re.compile("hidden"),)}

    @staticmethod
    def citations(head):
        return CITATIONS


@pytest.mark.parametrize("readme, code", [
    (b"readme, after `lib/a.md`\n", 0), (b"the hidden word\n", 1), (b"see internal/x.md\n", 1),
    (b"see lib/b.md\n", 1), (b"see `b.md`\n", 1),  # a reference with no citation, by path or by its unique name
])
def test_main_writes_the_cited_tree_only_without_blockers(readme, code, tmp_path, monkeypatch):
    files = {"README.md": (0o644, readme), ".gitignore": (0o644, b"build/"), "tools/run.sh": (0o755, b"#!/bin/sh\n"),
             "internal/x.md": (0o644, b"private\n"), "lib/a.md": (0o644, b"# a\n"), "lib/b.md": (0o644, b"# b\n")}
    monkeypatch.setattr(release_tree, "private", lambda: Rules)
    monkeypatch.setattr(release_tree, "head_files", lambda: files)
    monkeypatch.setattr(known_misses, "MISSES", ())     # the tree's own blockers only
    assert release_tree.main(tmp_path) == code
    written = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()}
    assert written == ({"README.md", ".gitignore", "tools/run.sh"} if code == 0 else set())
    if code == 0:
        assert (tmp_path / "README.md").read_bytes() == b"readme, after A Paper (arXiv:2001.00001)\n"
        assert (tmp_path / ".gitignore").read_bytes() == b"build/\nlib/\n"
    if code == 0 and os.name == "posix":  # Windows keeps no executable bit
        assert (tmp_path / "tools/run.sh").stat().st_mode & 0o777 == 0o755


def test_private_material_under_a_public_dir_is_refused_by_default(tmp_path, monkeypatch, capsys):
    files = {"README.md": (0o644, b"readme\n"), ".gitignore": (0o644, b"build/"), "tools/run.py": (0o644, b"x = 1\n"),
             "tools/HANDOFF.md": (0o644, b"handoff\n"), "docs/research/TE-alpha.md": (0o644, b"plan\n")}
    monkeypatch.setattr(release_tree, "private", lambda: Rules)
    monkeypatch.setattr(release_tree, "head_files", lambda: files)
    monkeypatch.setattr(known_misses, "MISSES", ())
    assert set(release_tree.export(files, Rules)) == {"README.md", ".gitignore", "tools/run.py"}
    assert release_tree.main(tmp_path) == 0
    written = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()}
    assert written == {"README.md", ".gitignore", "tools/run.py"}
    assert capsys.readouterr().out.splitlines()[:3] == [
        "docs/research/TE-alpha.md: refused (neither allowlisted nor excluded)",
        "tools/HANDOFF.md: refused (neither allowlisted nor excluded)", "2 files refused by default; allowlist or exclude each"]


def test_main_refuses_while_a_release_model_has_a_known_miss(tmp_path, monkeypatch):
    files = {"README.md": (0o644, b"readme\n"), ".gitignore": (0o644, b"build/")}
    monkeypatch.setattr(release_tree, "private", lambda: Rules)
    monkeypatch.setattr(release_tree, "head_files", lambda: files)
    miss = known_misses.Miss("g", "ln_f", "0.44 of the executed step", "undiagnosed", "todo R1", model="llama dense")
    monkeypatch.setattr(known_misses, "MISSES", (miss,))
    assert release_tree.main(tmp_path) == 1 and not any(tmp_path.iterdir())
