"""The private half of the release check (`tools/release_private.py`): never exported, so it may name what it hides."""
import pytest

from tools import release_tree

RULES = release_tree.private()


def test_the_private_list_excludes_itself():
    assert {"tools/release_private.py", "tests/test_release_private.py"} <= set(RULES.EXCLUDE)
    assert not release_tree.public("tools/release_private.py", RULES.EXCLUDE)


def test_the_export_names_no_private_line():
    export = {path: data for path, (_, data) in release_tree.head_files().items()
              if release_tree.public(path, RULES.EXCLUDE)}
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
