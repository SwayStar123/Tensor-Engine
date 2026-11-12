"""The public release tree: the files of HEAD on an allowlist, for the squashed release commit.
`python tools/release_tree.py <empty dir>` writes it. It refuses while a shipped file holds a secret-shaped string, a
local path, a mention of a dropped file or a private term, or while a `docs/papers/licences.md` row is not `ship`.
The excluded paths and private terms live in `release_private.py` beside this file, itself never exported."""
from __future__ import annotations

import importlib.util
import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {"LICENSE", "NOTICE", "README.md", "pyproject.toml", "MANIFEST.in", ".gitignore", ".gitattributes"}
DIRS = ("tensor_engine/", "tests/", "tools/", "formal/", "experiments/", "docs/")
PRIVATE = Path(__file__).with_name("release_private.py")
LICENCES = "docs/papers/licences.md"
AWS_EXAMPLES = ("AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")  # AWS's documented example pair
# a literal of letters and digits, 16+: quoted, or unquoted and not code (a call, an attribute, a hex number)
VALUE = (r"\s*[:=]\s*(?:(?P<q>['\"])(?=[\w/+=-]*[0-9])(?=[\w/+=-]*[A-Za-z])[\w/+=-]{16,}(?P=q)|"
         r"(?!0x)(?=[A-Za-z0-9/+=-]*[0-9])(?=[A-Za-z0-9/+=-]*[A-Za-z])[A-Za-z0-9/+=-]{16,}(?![\w(.]))")
TEX = r"(?!(?:Omega|Theta|Delta|Gamma|Lambda|Sigma|Phi|Psi|Pi|Xi|Upsilon|[RNZQC])\b)"  # capitalised TeX commands
# kind -> patterns, each led by a literal (one alternation would scan the tree an order of magnitude slower)
GENERIC = {
    # a Windows drive path (a capitalised directory or a system root, not a TeX command) or UNC share, a POSIX home,
    # an MSYS drive (`/<drive letter>/<Dir>/`)
    "local path": tuple(map(re.compile, (
        r":\\(?<=(?<![\w\\$,{(|])[A-Za-z]:\\)" + TEX +
        r"(?:[A-Z0-9][\w .-]*\\|(?i:users|documents|projects|data|program files|windows|temp)\b)",
        r":/(?<=(?<![\w/])[A-Za-z]:/)[\w .-]+/",
        r"\\\\(?<=(?<![\w\\]\\\\))[A-Za-z][\w.-]*\\[\w$.-]+",
        r"/(?<![\w.]/)(?:home|[Uu]sers)/[^/\s\"'`]+",
        r"/root(?<![\w.]/root)(?=/)",
        r"/(?<![\w./-]/)[a-z]/(?:Users|[A-Z][\w.-]*)/"))),
    # a known token format, or such a value assigned to a credential-named key
    "secret": tuple(map(re.compile, (
        r"AKIA[0-9A-Z]{16}(?![0-9A-Z])", r"ASIA[0-9A-Z]{16}(?![0-9A-Z])", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"sk-(?<!\wsk-)(?=[\w-]*\d)[\w-]{32,}", r"gh[pousr]_[A-Za-z0-9]{30,}", r"github_pat_\w{50,}",
        r"hf_[A-Za-z]{30,}", r"AIza[\w-]{35}", r"xox[abpr]-[A-Za-z0-9-]{10,}",
        r"\.r2\.cloudflarestorage(?<=[0-9a-f]{32}\.r2\.cloudflarestorage)", r"(?i)bearer\s+[\w.~+/-]{20,}",
        *(f"(?i:{key})['\"]?{VALUE}" for key in (r"secret\w*", r"passw(?:or)?d\w*", r"api[-_]?key\w*",
                                                  r"private[-_]?key\w*", r"access[-_]?key\w*",
                                                  r"token(?<![a-z]token)\b"))))),
}


def private():
    """`release_private` (EXCLUDE, TERMS), or None where it is absent: the exported tree."""
    if not PRIVATE.exists():
        return None
    spec = importlib.util.spec_from_file_location("release_private", PRIVATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def public(path: str, exclude: tuple[str, ...]) -> bool:
    return (path in ROOT_FILES or path.startswith(DIRS)) and not path.startswith(exclude)


def head_files(root: Path = ROOT) -> dict[str, tuple[int, bytes]]:
    """Path -> (mode, bytes) of every file of HEAD as committed: no untracked or ignored file, no EOL conversion."""
    command = ["git", "-c", "core.autocrlf=false", "archive", "--format=tar", "HEAD"]
    archive = subprocess.run(command, cwd=root, capture_output=True, check=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        return {m.name: (m.mode, tar.extractfile(m).read()) for m in tar.getmembers() if m.isfile()}


def problems(texts: dict[str, bytes], patterns: dict[str, tuple[re.Pattern, ...]],
             names: frozenset[str] = frozenset()) -> list[str]:
    """`path:line: kind`, once per line and kind, for each pattern match in a text file and each mention of one of
    ``names`` (dropped files, which a shipped file must not point at)."""
    lowered = {name.lower() for name in names}
    if names:
        patterns = patterns | {"names a dropped file": (re.compile(r"(?<![\w/])(?:" + "|".join(
            map(re.escape, sorted(names, key=len, reverse=True))) + r")(?![\w/])", re.I),)}
    found = {}
    for path, data in sorted(texts.items()):
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        for kind, group in patterns.items():
            if kind == "names a dropped file" and not any(name in text.lower() for name in lowered):
                continue
            for match in (match for pattern in group for match in pattern.finditer(text)):
                if not (kind == "secret" and set(re.findall(r"[\w/+=-]+", match.group())) & set(AWS_EXAMPLES)):
                    found[f"{path}:{text.count(chr(10), 0, match.start()) + 1}: {kind}"] = None
    return list(found)


def paper_stems(paths) -> list[str]:
    return [m.group(1) for path in paths if (m := re.fullmatch(r"docs/papers/([^/]+)\.md", path))
            and m.group(1) not in {"index", "licences"}]


def licence_rows(text: str) -> list[tuple[str, str]]:
    """(file stem, verdict) per row of the licence table."""
    return re.findall(r"^\| ([a-z0-9_]+) \|.*\| ([a-z-]+) \| \d+ \|\r?$", text, flags=re.M)


def blockers(texts: dict[str, bytes], dropped: set[str], terms: dict[str, tuple[re.Pattern, ...]]) -> list[str]:
    """Why the tree cannot be released."""
    rows = licence_rows(texts[LICENCES].decode("utf-8"))
    verdicts = dict(rows)
    licence = ([f"{LICENCES}: duplicate rows"] if len(rows) != len(verdicts) else []) + [
        f"docs/papers/{stem}.md: no licence row" for stem in sorted(set(paper_stems(texts)) - set(verdicts))] + [
        f"docs/papers/{stem}.md: {verdict}" for stem, verdict in sorted(verdicts.items()) if verdict != "ship"]
    return problems(texts, GENERIC | terms, frozenset(dropped)) + licence


def main(out: Path) -> int:
    rules = private()
    if rules is None:
        sys.exit(f"{PRIVATE.name} is missing: the release is exported from the private repository")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    head = head_files()
    files = {path: entry for path, entry in head.items() if public(path, rules.EXCLUDE)}
    found = blockers({path: data for path, (_, data) in files.items()}, set(head) - set(files), rules.TERMS)
    if found:
        print("\n".join(found))
        print(f"refused: {len(found)} release blockers; nothing written")
        return 1
    for path, (mode, data) in files.items():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_bytes(data)
        (out / path).chmod(mode)
    print(f"wrote {len(files)} files to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
