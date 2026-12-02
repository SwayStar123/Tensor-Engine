"""The private half of the release check (`tools/release_tree.private.py`, never exported): it names what it hides."""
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
    assert {"tools/release_tree.private.py", "tests/test_release_private.py"} <= set(RULES.EXCLUDE)
    assert release_tree.PRIVATE.name == "release_tree.private.py"


def test_every_paper_and_cited_note_has_a_safe_citation(head):
    citations = RULES.citations(head)
    papers = {path for path in head if path.startswith(RULES.PAPERS) and path.endswith(".md")}
    assert set(citations) == papers - {f"{RULES.PAPERS}index.md", RULES.CITATIONS} | {"docs/research/lr_large_scale.md"}
    assert not set(citations) & release_tree.public(head, RULES.EXCLUDE)
    release_tree.cite({}, citations)  # raises on an unsafe citation


def test_the_export_references_no_cited_path(head, export):
    """Every reference to a paper's source or a cited note became its citation (the other dropped files are release
    blockers, listed by the CLI)."""
    found = release_tree.problems(export, {}, frozenset(RULES.citations(head)) | frozenset(RULES.CITED_DIRS))
    assert not found, "\n".join(found)


def test_a_reference_in_code_becomes_its_citation(head, export):
    assert b'_TP5 = "docs/papers/tp5.md"' in head["tests/references.py"][1]
    assert '_TP5 = "Tensor Programs V: ' in export["tests/references.py"].decode("utf-8")


def test_the_exported_gitignore_names_no_local_material(head, export):
    local = {line for block in RULES.LOCAL_IGNORES for line in block.splitlines() if line and not line.startswith("#")}
    assert local <= set(head[".gitignore"][1].decode("utf-8").splitlines())
    assert not local & set(export[".gitignore"].decode("utf-8").splitlines())


def test_the_export_names_no_private_line(export):
    found = release_tree.problems(export, {"private line": RULES.TERMS["private line"]})
    assert not found, "\n".join(found)


@pytest.mark.parametrize("kind, text", [
    ("private line", "an lr-free step"), ("private line", "a learning-rate-free optimizer"),
    ("private line", "few-run scaling laws"),
    ("internal process", "see docs/cloud_leads/1.md"), ("internal process", "a Codex review"),
    ("internal process", "codex_errors.log"), ("internal process", "pro_answers/p8.txt"),
    ("internal process", "D:/MyStuff/x"), ("internal process", "astra round"), ("internal process", "a Claude review"),
    ("internal process", "in .claude/worktrees/"), ("internal process", "gpt-6-pro's answer"),
    ("internal process", "on `cl-hdit` at"), ("internal process", "for the fix leads"),
    ("internal process", "owned by the lr-conformance lead"), ("internal process", "Left to the lead."),
    ("internal process", "the lead's allowance"), ("internal process", "two Sonnet reviewers"),
    ("internal process", "choice pending the user"),
    ("internal process", "gpt-pro's answer"), ("internal process", "a GPT-pro proof"), ("internal process", "GPT-sol"),
    ("internal process", "the pro answers"), ("internal process", "a pro-answer claim"),
    ("internal process", "see results/pro_prompts/p8.md"), ("internal process", "PRO_ANSWER_CLAIMS = ()"),
    ("internal process", "decided by the CTO"), ("internal process", "fix lead 64ef9156 (depth)"),
    ("internal process", "undiagnosed (lead c412647d)"), ("local material", "(references/papers/mars/main.tex:418)"),
    ("local material", "Modula (references/modula @ 3a0b776)"), ("local material", "./references/papers/local.tex"),
    ("local material", "see references/modula.py"), ("local material", "from `references/a-b.tar.gz`"),
    ("answer id", "P402"), ("answer id", "the bound (P40)"), ("answer id", "p15 (4.7)"),
    ("answer id", "P51 Theorem 1A"), ("answer id", "(P47 6(f))"), ("answer id", "p36 (the P36 check)"),
    ("answer id", "p8 Lemmas 6-9"), ("answer id", "p9 Thm 14"), ("answer id", "P7 item 2"), ("answer id", "p8 (1.5)"),
    ("answer id", "p8 §3"), ("answer id", "p29–p35 triage"), ("answer id", "p19's closed form"),
    ("answer id", "P135: η* = 1"), ("answer id", "c = P300 (8)"), ("answer id", "[P49](log.md#p49)"),
])
def test_each_private_term_fires(kind, text):
    assert release_tree.problems({"x.md": text.encode()}, RULES.TERMS) == [f"x.md:1: {kind}"]


@pytest.mark.parametrize("text", ["parameter-free norms", "a learning rate held free of the width", "astray",
                                  "the lead axis a concat joins", "The lead (non-feature) axes", "a GPT-2 baseline",
                                  "of the lead term at r", "magnum opus", "match the leads 1, 3/2, 1",
                                  "the leads −1/2 and 0", "a gpt-2 run", "the approach answers it",
                                  "a proper answer", "pro rata", "reprompt", "Doctor of medicine", "a lead deadbeef",
                                  "tests/references.py", "the references/notes", "references/",
                                  "see the references/notes.", "lib/references/a.py", "a.references/b.py",
                                  "p8 = 0.3", "L_p norms", "the P2 projection", "p1, p2 = f(x)", "a p-value",
                                  "P(x) and P_2", "p < 0.05", "fp16 on sm_80", "p99 latency", "the p90 quantile", "P50 percentiles", "todo P0.7.6 item 5", "todo P2.13",
                                  "c512, p512 = runs[k]", "c = p84(k)", "simp only [aRow, p22, p32, l22]",
                                  "have p32 : x = 1", "(ms a − P11)² + P12^2", "the preregistered P1/P2 fail",
                                  "h^p1 (p1 < 1/2)", "mul_pos p1 (by linarith)", "test_p06_jupiter.py",
                                  "TP4 Theorem 7.4", "p5(t)² peaks", "P3 fail 3/24", "x.p25 = 1"])
def test_private_terms_ignore_ordinary_words(text):
    assert release_tree.problems({"x.md": text.encode()}, RULES.TERMS) == []
