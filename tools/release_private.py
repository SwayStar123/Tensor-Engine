"""What `release_tree.py` keeps out of the public tree: internal paths, and the terms of internal process and of the
private research lines. Never exported (it names them)."""
import re

# agent instructions, task briefs, pro prompts and answers, and this list with its test
EXCLUDE = ("CLAUDE.md", "results/", "docs/cloud_leads/", "docs/cloud_tasks.md", "tools/release_private.py",
           "tests/test_release_private.py")
TERMS = {
    "internal process": tuple(re.compile(term, re.I) for term in (
        "cloud_leads", "cloud_tasks", "ccpool", "codex", r"CTO\.md", "pro_prompts", "pro_answers", "pro-answers",
        "staged/results", r"\bastra\b", r"\.claude/", "/tmp/claude", "MyStuff")),
    "private line": tuple(re.compile(term, re.I) for term in (
        r"\blr[-_ ]?free\b", r"learning[- ]rate[- ]free", r"few[- ]run scaling")),
}
