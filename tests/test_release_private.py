"""The private half of the release check (`tools/release_private.py`): never exported, so it may name what it hides."""
import pytest

from tools import release_tree

RULES = release_tree.private()


@pytest.fixture(scope="module")
def head():
    return release_tree.head_files()


@pytest.fixture(scope="module")
def export(head):
    return {path: data for path, (_, data) in release_tree.export(head, RULES).items()}


def test_the_private_list_excludes_itself():
    assert {"tools/release_private.py", "tests/test_release_private.py"} <= set(RULES.EXCLUDE)
    assert not release_tree.public("tools/release_private.py", RULES.EXCLUDE)


def test_every_paper_and_cited_note_has_a_safe_citation(head):
    citations = RULES.citations(head)
    papers = {path for path in head if path.startswith(RULES.PAPERS) and path.endswith(".md")}
    assert set(citations) == papers - {f"{RULES.PAPERS}index.md", RULES.CITATIONS} | {"docs/research/lr_large_scale.md"}
    assert all(not release_tree.public(path, RULES.EXCLUDE) for path in citations)
    release_tree.cite({}, citations)  # raises on an unsafe citation


def test_the_export_references_no_cited_path(head, export):
    """Every reference to a paper's source or a cited note became its citation (the other dropped files are release
    blockers, listed by the CLI)."""
    found = release_tree.problems(export, {}, frozenset(RULES.citations(head)) | frozenset(RULES.CITED_DIRS))
    assert not found, "\n".join(found)


def test_a_reference_in_code_becomes_its_citation(head, export):
    assert b'_TP5 = "docs/papers/tp5.md"' in head["tests/references.py"][1]
    assert '_TP5 = "Tensor Programs V: ' in export["tests/references.py"].decode("utf-8")


def test_the_export_names_no_private_line(export):
    found = release_tree.problems(export, {"private line": RULES.TERMS["private line"]})
    assert not found, "\n".join(found)


@pytest.mark.parametrize("kind, text", [
    ("private line", "an lr-free step"), ("private line", "a learning-rate-free optimizer"),
    ("private line", "few-run scaling laws"),
    ("internal process", "see docs/cloud_leads/1.md"), ("internal process", "a Codex review"),
    ("internal process", "codex_errors.log"), ("internal process", "pro_answers/p8.txt"),
    ("internal process", "D:/MyStuff/x"), ("internal process", "astra round"), ("internal process", "a Claude review"),
    ("internal process", "in .claude/worktrees/"),
])
def test_each_private_term_fires(kind, text):
    assert release_tree.problems({"x.md": text.encode()}, RULES.TERMS) == [f"x.md:1: {kind}"]


@pytest.mark.parametrize("text", ["parameter-free norms", "a learning rate held free of the width", "astray"])
def test_private_terms_ignore_ordinary_words(text):
    assert release_tree.problems({"x.md": text.encode()}, RULES.TERMS) == []
