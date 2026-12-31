"""The public release tree (`tools/release_tree.py`): the allowlist, the generic detectors, the citation rewrite and
the refusal. Holds in this repository and in the exported one (where the private list is absent, nothing is excluded
and nothing is left to cite)."""

import ast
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


def test_the_manifest_lists_files_of_head_once_each_and_none_excluded(head):
    paths = head[release_tree.MANIFEST][1].decode("utf-8").split()
    assert paths == sorted(set(paths))
    assert set(paths) <= set(head), "the manifest lists a file HEAD does not hold"
    assert not [path for path in paths if path.startswith(EXCLUDE)]


def test_every_file_of_head_is_listed_or_excluded(head, export):
    assert {"LICENSE", "NOTICE", "README.md", "CONTRIBUTING.md", "pyproject.toml", "tools/release_tree.py",
            release_tree.MANIFEST} <= set(export)
    assert release_tree.unreviewed(head, EXCLUDE) == []
    ignored = subprocess.run(["git", "ls-files", "-ci", "--exclude-standard"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
    assert not set(ignored) & set(export), "a tracked file the .gitignore ignores is exported"


def _literal_join(node) -> tuple[list[str], ast.AST]:
    """The trailing string literals of a `/`-join (`ROOT / "docs" / "a.md"` -> ["docs", "a.md"]) and what they join."""
    parts = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant):
        parts.insert(0, str(node.right.value))
        node = node.left
    return parts, node


def _repository_paths(source: str) -> set[str]:
    """Each string literal of ``source``, and each `/`-join of literals (`ROOT / "docs" / "a.md"`), a join onto a name
    bound to such a join included, through any chain of bindings (`docs = ROOT / "docs"`, then `docs / "a.md"`)."""
    tree = ast.parse(source)
    joins = {node.targets[0].id: node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
             and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}

    def resolved(node, seen: frozenset = frozenset()) -> list[str]:
        """The literal path parts of a join, its base name's binding resolved (a cycle stops it)."""
        parts, base = _literal_join(node)
        if isinstance(base, ast.Name) and base.id in joins and base.id not in seen:
            return resolved(joins[base.id], seen | {base.id}) + parts
        return parts

    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.add(node.value)
        found.add("/".join(resolved(node)))
    return found


def test_repository_paths_reads_literals_and_joins():
    source = 'A = ROOT / "notes" / "plan.md"\nB = Path("notes/a/b.md").read_text()\nC = tmp / name / "x"\n'
    assert {"notes/plan.md", "notes/a/b.md"} <= _repository_paths(source)
    assert "name/x" not in _repository_paths(source)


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
    ("local path", "run `/d/" + "lean/locked/lake`"),
    ("local path", "under c:" + "\\users\\someone"),
    ("local path", 'ROOT = "c:' + '\\\\users\\\\someone"'),
    ("local path", 'see "D:' + '\\\\Lean\\\\elan"'),
    ("local path", "/HOME/" + "someone/repo"),
    ("local path", "in D:" + "\\work\\repo"),
    ("local path", "(c:" + "\\tmp\\x.log)"),
    ("local path", 'p = "e:' + '\\\\work\\\\repo"'),
    ("local path", "in D:" + "\\client work\\repo"),
    ("local path", 'p = "d:' + '\\\\client work\\\\repo"'),
    ("email", "mail jane.doe@" + "gmail.com"),
    ("email", "<someone@" + "lab.university.edu>"),
    ("email", "mail person@" + "example.ai"),
    ("email", "mail person@" + "example.com.au."),
    ("email", "mail person@" + "mytest.dev"),
    ("email", "mail jane.doe@" + "Company.Com"),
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
    "https://arxiv.org/abs/2203.03466, https://api.github.com/users/octocat, path /a/b/c, docs/notes.md",
    "noreply@anthropic.com, http://user:pw@proxy.example:3128, a@b.example.com, x@example.org, me@host.test",
    "@pytest.mark.slow, 'import pytest\\n@pytest.mark.slow', x = a @ b, torch@2.4.0, pkg@1.2.3",
    "m/s/s, d/dx, (?i:\\bterm\\b), E:\\n    pass",
    'except E:\\n    pass; raise ValueError("Error:\\nfoo"); print("C:\\n" + x); s = "a:\\tb:\\tc"',
    r"$f:\to\mathbb R$, $\{k:\lambda_k\ge B\}$, X:\alpha\mapsto\beta, a:\\b, D:\x\y",
    "x@example.org., a@sub.example.net, u@host.localhost, v@a.invalid, w@b.c.test, z@ex.example",
    "bundle@TensorEngine.Rules.Attend",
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
    nested = b'{\n "fresh": 1,\n "units": {\n  "a.py": [0.3, 0.0],\n  "lib/a.md": [0.1, 0.0]\n }\n}\n'
    assert release_tree.unlisted(nested, {"lib/a.md"}) == b'{\n "fresh": 1,\n "units": {\n  "a.py": [0.3, 0.0]\n }\n}\n'


def test_gitattributes_lose_the_dropped_paths_lines():
    attributes = b"*.sh text eol=lf\nlib/a.md merge=union\nlib/a.mdx merge=union\n"
    assert release_tree.attributes(attributes, {"lib/a.md"}) == b"*.sh text eol=lf\nlib/a.mdx merge=union\n"


def _manifest(*paths: str) -> dict[str, tuple[int, bytes]]:
    listing = "".join(f"{path}\n" for path in sorted({*paths, release_tree.MANIFEST}))
    return {release_tree.MANIFEST: (0o644, listing.encode())}


class Rules:
    EXCLUDE = ("internal/", "lib/")
    CITED_DIRS = ("lib/",)
    LOCAL_IGNORES = ()
    TERMS = {"term": (re.compile("hidden"),)}

    @staticmethod
    def citations(head):
        return CITATIONS


def test_main_refuses_while_a_release_model_has_a_known_miss(tmp_path, monkeypatch):
    files = {"README.md": (0o644, b"readme\n"), ".gitignore": (0o644, b"build/"),
             **_manifest("README.md", ".gitignore")}
    monkeypatch.setattr(release_tree, "private", lambda: Rules)
    monkeypatch.setattr(release_tree, "head_files", lambda: files)
    miss = known_misses.Miss("g", "ln_f", "0.44 of the executed step", "undiagnosed", "an owner", model="llama dense")
    monkeypatch.setattr(known_misses, "MISSES", (miss,))
    assert release_tree.main(tmp_path) == 1 and not any(tmp_path.iterdir())


def test_main_requires_a_passing_release_gate_run_on_its_tree(tmp_path, monkeypatch):
    """Each release model's gate must have run on the exported tree and passed: never run, run on another tree or
    failed refuses; passing on this tree exports."""
    from experiments.release import replica_gate
    files = {"README.md": (0o644, b"readme\n"), ".gitignore": (0o644, b"build/"),
             **_manifest("README.md", ".gitignore")}
    monkeypatch.setattr(release_tree, "private", lambda: Rules)
    monkeypatch.setattr(release_tree, "head_files", lambda: files)
    monkeypatch.setattr(known_misses, "MISSES", ())
    monkeypatch.setattr(replica_gate, "RECORDS", tmp_path / "records")
    monkeypatch.setattr(replica_gate, "ROOT", tmp_path)
    monkeypatch.setattr(replica_gate, "tree", lambda: "t1")
    runs = (None, ("t0", []), ("t1", ["unlisted miss: w lr"]), ("t1", []))
    for k, run in enumerate(runs):
        if run is not None:
            for model in known_misses.RELEASE_MODELS:
                replica_gate.record(model, run[1], 8, None, run[0])
        out = tmp_path / f"out{k}"
        out.mkdir()
        assert release_tree.main(out) == (0 if k == len(runs) - 1 else 1), run
        assert any(out.iterdir()) == (k == len(runs) - 1)
