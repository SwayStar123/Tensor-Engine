"""What `release_tree.py` keeps out of the public tree: internal paths, the papers' transcriptions (cited instead), and
the terms of internal process and of the private research lines. Never exported (it names them)."""
import re

PAPERS = "docs/papers/"
CITATIONS = PAPERS + "licences.md"
# dirs whose files are cited, never pointed at, and ignored by the public tree's .gitignore
CITED_DIRS = (PAPERS,)
# agent instructions, task briefs, pro prompts and answers, the transcriptions and the tests that read them, a cited
# note, and this list with its test
EXCLUDE = ("CLAUDE.md", "results/", "docs/cloud_leads/", "docs/cloud_tasks.md", PAPERS,
           "docs/research/lr_large_scale.md", "tests/test_paper_references.py", "tests/test_reverse_audit.py",
           "tools/release_tree.private.py", "tests/test_release_private.py",
           "experiments/d6_corpus/editable_finder.txt")   # the d6 corpus pin: byte-exact, holds the image's install path
TERMS = {
    "internal process": tuple(re.compile(term, re.I) for term in (
        "cloud_leads", "cloud_tasks", "ccpool", "codex", r"CTO\.md", "pro_prompts", "pro_answers", "pro-answers",
        "staged/results", r"\bastra\b", r"\bclaude\b(?!\.md)", "MyStuff")),
    "private line": tuple(re.compile(term, re.I) for term in (
        r"\blr[-_ ]?free\b", r"learning[- ]rate[- ]free", r"few[- ]run scaling")),
}


def citations(head: dict[str, tuple[int, bytes]]) -> dict[str, str]:
    """Repository path -> citation, from the citation table's paper rows and cited-note rows."""
    text = head[CITATIONS][1].decode("utf-8")
    papers = re.findall(r"^\| ([a-z0-9_]+) \|(?: [^|]+ \|){4} ([^|]+?) \|\r?$", text, flags=re.M)
    notes = re.findall(r"^\| ([a-z0-9_]+) \| ([^|]+?) \|\r?$", text, flags=re.M)
    return {f"{PAPERS}{stem}.md": citation for stem, citation in papers if stem != "file"} | {
        f"docs/research/{stem}.md": citation for stem, citation in notes if stem != "note"}
