"""What `release_tree.py` keeps out of the public tree: internal paths, the papers' transcriptions (cited instead), and
the terms of internal process and of the private research lines. Never exported (it names them)."""
import re

PAPERS = "docs/papers/"
CITATIONS = PAPERS + "licences.md"
# dirs whose files are cited, never pointed at, and ignored by the public tree's .gitignore
CITED_DIRS = (PAPERS,)
# files reviewed as private (the manifest never lists them): agent instructions, task briefs, pro prompts and answers,
# the working notes (research notes, todo, done, findings, the formalization checklist and map, the internal probes'
# notes), a generated coverage snapshot, the transcriptions and the tests that read them or the working notes, and this
# list
EXCLUDE = ("CLAUDE.md", "AGENTS.md", "results/", "docs/cloud_leads/", "docs/cloud_tasks.md", "docs/research/",
           "docs/todo.md", "docs/done.md", "docs/findings.md", "docs/findings_log.md", "docs/formalization.md",
           "docs/formalization_map.md", "docs/probes.md", "docs/coverage_unchecked.md", PAPERS,
           "tests/test_paper_references.py", "tests/test_reverse_audit.py", "tools/release_tree.private.py",
           "tests/test_private_docs.py")
# the .gitignore blocks naming private local material: dropped from the public one
LOCAL_IGNORES = ("# Local reference material, not part of this project\nsignal_engine_case_a_source_verified1/\n"
                 "signal_engine_case_a_source_verified1.zip\n\n",
                 "# Agent worktrees (local only)\n.claude/worktrees/\n\n")
TERMS = {
    "internal process": tuple(re.compile(term, re.I) for term in (
        "cloud_leads", "cloud_tasks", "ccpool", "codex", r"(?-i:\bCTO\b)",
        r"(?<![a-z])pro[-_ ](?:answer|prompt)s?(?![a-z])", "staged/results", r"\bastra\b", r"\bclaude\b(?!\.md)",
        "MyStuff", r"\bgpt-(?:\d+(?:\.\d+)?-)?(?:pro|sol|astra)\b",
        r"(?<![\w-])cl-[a-z0-9][\w-]*", r"\blead (?=[0-9a-f]*\d)[0-9a-f]{7,}\b",
        r"\b(?:train|task \d+|fix|[\w-]+-conformance) leads?\b",
        r"\bthe leads?(?:'s)?\b(?!\s+(?:\([^)]*\)\s+)?(?:axis|axes|dims?|entr(?:y|ies)|terms?|order|coefficient|"
        r"branch)\b|\s+[-−]?\d)",
        r"pending the user", r"(?-i:\b(?:Opus|Sonnet|Haiku)\b)", r"\btasks? \d+\b", r"(?-i:\bgaps? G\d+[a-z]?\b)",
        r"\b(?:blind )?wave[- ]\d+\b", r"\bbreak-it\b", r"(?-i:\bPRs? #?\d+\b)", r"\bengine findings? \d+\b")),
    # a path into the gitignored dir of reference implementations and paper sources (a dir or file in it, or a repo @
    # commit), at the root or behind `./`
    "local material": (re.compile(r"(?<![\w.-])(?<![\w-]/)references/[\w-]+(?:\.\w+\b|/| @)"),),
    # a pro answer's id: P10-P999 outside code (=, call, power, binder, id list) and statistics (p99 latency); any id
    # with a part (p7c, P60c, P449d2) or possessive (p8's); P1-P9 before a locator or a cited name, or after "as in"
    "answer id": (re.compile(r"(?<![\w.\\/-])[pP](?:[1-9]\d{1,2}(?!\w|\.\d|[\[(]|\s*=(?!=)|\s+:|\)?\s*[²^]|"
                             r",\s*[a-z]+\d|\s+(?:percentiles?|quantiles?|latency)\b)|[1-9]\d{0,2}[a-z]\d?\b|"
                             r"[1-9]\d{0,2}(?:[a-z]\d?)?'s\b|[1-9](?=(?:'s)?\s+(?:§|Thms?\b|Theorems?\b|Lemmas?\b|"
                             r"Props?\b|Cor\b|Corollary|Counterexample|item\b|`|\(\d+(?:\.\d+)*\))))"),
                  # a bare P1-P9 opening a comment, docstring or sentence as a label (`p8:`), after "as in", before a
                  # snake_case name it cites, or opening a parenthetical before a verb (`(p8 spends`)
                  re.compile(r"(?:(?<=/-\s)|(?<=/--\s)|(?<=#\s)|(?<=\.\s)|(?<=^))[pP][1-9]:\s", re.M),
                  re.compile(r"(?i:\bas in )[pP][1-9]\b"),
                  re.compile(r"(?<![\w.\\/-])[pP][1-9]\s+[a-z]+_\w+"),
                  re.compile(r"\([pP][1-9]\s+(?!(?:and|or|to|in|is|of|the|with|at)\b)[a-z]{3,}\b")),
    # a dated pointer into a dropped working doc (`findings 2026-11-10`, `todo (2026-11-28)`), also across a comma, a
    # line wrap, a comment marker or a string break
    "dated working-doc pointer": (re.compile(r"\b(?:findings(?:_log)?|todo|done)(?: entry| log)?[\s,(#/*\"'-]{1,16}"
                                             r"20\d\d-\d\d-\d\d", re.I),),
    # an item id of the dropped todo list (`todo O22`, `todo P0.10.1`, `todo 10.1`, `todo: P0.14`)
    "todo item pointer": (re.compile(r"(?-i:\btodo:? (?:[A-Z]{1,2})?\d+(?:\.\d+)*[a-z]?\b)"),),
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
