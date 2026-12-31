"""The public release tree: the files of HEAD its manifest lists (`MANIFEST`; every other file is refused), for the
squashed release commit, with each reference to a cited file (a paper's source) rewritten into its citation.
`python tools/release_tree.py <empty dir>` writes it and lists the files neither listed nor excluded. It refuses
while a shipped file holds a secret-shaped string, a local path, a mention of a dropped file or a private term, and
while a release model has a known conformance miss (`tests/known_misses.py`) or lacks a passing release gate run on
this tree (`experiments/release/replica_gate.py`, `unverified`).
The excluded paths, citations and private terms live beside this file, in its `.private.py` sibling."""
from __future__ import annotations

import collections
import importlib.util
import io
import itertools
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout, not the editable install
# the reviewed public files, one path per line: every file it does not name is refused (a new file is exported only
# once a reviewed change lists it)
MANIFEST = "tools/release_files.txt"
PRIVATE = Path(__file__).with_suffix(".private.py")  # never exported
DROPPED = "names a dropped file"
BINARY = "binary file (unscanned)"
AWS_EXAMPLES = ("AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")  # AWS's documented example pair
# a literal of letters and digits, 16+: quoted, or unquoted and not code (a call, an attribute, a hex number)
VALUE = (r"\s*[:=]\s*(?:(?P<q>['\"])(?=[\w/+=-]*[0-9])(?=[\w/+=-]*[A-Za-z])[\w/+=-]{16,}(?P=q)|"
         r"(?!0x)(?=[A-Za-z0-9/+=-]*[0-9])(?=[A-Za-z0-9/+=-]*[A-Za-z])[A-Za-z0-9/+=-]{16,}(?![\w(.]))")
TEX = r"(?!(?:Omega|Theta|Delta|Gamma|Lambda|Sigma|Phi|Psi|Pi|Xi|Upsilon|[RNZQC])\b)"  # capitalised TeX commands
TEX_MAP = r"(?!(?:to|mapsto|[a-z]*arrow|times|ge|le|geq|leq|in|subset|mathbb|mathcal)\b)"  # a map's TeX
# kind -> patterns, each led by a literal (one alternation would scan the tree an order of magnitude slower)
GENERIC = {
    # a Windows drive path (a capitalised directory or a system root, or two segments of 2+ characters, the first
    # possibly spaced, not TeX such as `f:\Omega\to` or an escape such as `E:\n`; `\\` escaped or not) or UNC share,
    # a POSIX home, an MSYS drive (`/<drive letter>/<dir>/`)
    "local path": tuple(map(re.compile, (
        r":\\(?<=(?<![\w\\$,{(|?])[A-Za-z]:\\)\\?" + TEX +
        r"(?:[A-Z0-9][\w .-]*\\|(?i:users|documents|projects|data|program files|windows|temp)\b)",
        r":\\(?<=(?<![\w\\{$])[A-Za-z]:\\)\\?" + TEX + TEX_MAP + r"[\w.-]{2,}(?: [\w.-]+)*\\\\?" + TEX_MAP +
        r"[\w.-]{2,}",
        r":/(?<=(?<![\w/])[A-Za-z]:/)[\w .-]+/",
        r"\\\\(?<=(?<![\w\\]\\\\))[A-Za-z][\w.-]*\\[\w$.-]+",
        r"/(?<![\w.]/)(?i:home|users)/[^/\s\"'`]+",
        r"/root(?<![\w.]/root)(?=/)",
        r"/(?<![\w./-]/)[A-Za-z]/[A-Za-z][\w.-]+/"))),
    # an address other than a reserved domain's (RFC 2606 / 6761: example.com/.net/.org and the .example, .test,
    # .invalid, .localhost top levels, with their subdomains) or a no-reply one (not `\n@decorator`)
    "email": (re.compile(r"@(?<=[\w.%+-]@)(?<!\\[a-z]@)(?<!noreply@)"
                         r"(?!(?:[\w-]+\.)*(?:example\.(?:com|net|org)|example|test|invalid|localhost)(?![\w-]|\.\w))"
                         # a TLD (lower, upper or a title-case common one), not a CamelCase Lean name
                         r"[\w-]+(?:\.[\w-]+)*\.(?:[a-z]{2,}|[A-Z]{2,}|Com|Org|Net|Edu|Gov|Io)\b"),),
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
    """The private list (EXCLUDE, CITED_DIRS, LOCAL_IGNORES, TERMS, citations), or None where it is absent (the exported
    tree)."""
    if not PRIVATE.exists():
        return None
    spec = importlib.util.spec_from_file_location("release_tree_private", PRIVATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def listed(head: dict[str, tuple[int, bytes]]) -> frozenset[str]:
    """The paths the manifest of ``head`` names."""
    return frozenset(head[MANIFEST][1].decode("utf-8").split())


def public(head: dict[str, tuple[int, bytes]], exclude: tuple[str, ...]) -> set[str]:
    """The files of ``head`` its manifest lists, less the excluded ones."""
    return {path for path in listed(head) & set(head) if not path.startswith(exclude)}


def unreviewed(head: dict[str, tuple[int, bytes]], exclude: tuple[str, ...]) -> list[str]:
    """The files of ``head`` neither listed nor excluded: refused by default, to be classified."""
    return sorted(path for path in set(head) - listed(head) if not path.startswith(exclude))


def head_files(root: Path = ROOT) -> dict[str, tuple[int, bytes]]:
    """Path -> (mode, bytes) of every file of HEAD as committed: no untracked or ignored file, no EOL conversion."""
    command = ["git", "-c", "core.autocrlf=false", "archive", "--format=tar", "HEAD"]
    archive = subprocess.run(command, cwd=root, capture_output=True, check=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        return {m.name: (m.mode, tar.extractfile(m).read()) for m in tar.getmembers() if m.isfile()}


def problems(texts: dict[str, bytes], patterns: dict[str, tuple[re.Pattern, ...]],
             names: frozenset[str] = frozenset(), detail: bool = False) -> list[str]:
    """`path:line: kind`, once per line and kind, for each pattern match in a text file and each mention of one of
    ``names`` (dropped files, and dirs ending in `/` with anything below them, behind any prefix such as `./` or a URL),
    which a shipped file must not name, and each binary file (the detectors read text only); with ``detail``,
    `path:line: kind: 'match'` once per match (never a secret's text)."""
    lowered = {name.rstrip("/").lower() for name in names}
    if names:
        patterns = patterns | {DROPPED: (re.compile(r"(?<!\w)(?:" + "|".join(
            re.escape(name.rstrip("/")) + (r"(?:/[\w./-]*)?" if name.endswith("/") else "")
            for name in sorted(names, key=len, reverse=True)) + r")(?![\w/])", re.I),)}
    found = {}
    for path, data in sorted(texts.items()):
        if b"\0" in data:
            found[f"{path}:1: {BINARY}"] = None
            continue
        text = data.decode("utf-8", errors="replace")
        lower = text.lower()
        for kind, group in patterns.items():
            if kind == DROPPED and not any(name in lower for name in lowered):
                continue
            for match in (match for pattern in group for match in pattern.finditer(text)):
                if not (kind == "secret" and set(re.findall(r"[\w/+=-]+", match.group())) & set(AWS_EXAMPLES)):
                    shown = f": {match.group()!r}" if detail and kind != "secret" else ""
                    found[f"{path}:{text.count(chr(10), 0, match.start()) + 1}: {kind}{shown}"] = None
    return list(found)


def cite(texts: dict[str, bytes], citations: dict[str, str]) -> dict[str, bytes]:
    """Each mention of a cited path, with its backticks, `:line` anchors (inside or after the backticks) and a `9a` /
    `9b` note item (anchors into the dropped file), replaced by the citation. A citation holds no quote, backtick,
    backslash, brace, pipe or Lean comment delimiter, so it is safe in any string literal, table or comment."""
    unsafe = [path for path, citation in citations.items() if re.search(r"[\"'`\\{}|\n]|-/|/-", citation)]
    if unsafe:
        raise ValueError(f"citations with an unsafe character: {unsafe}")
    if not citations:
        return texts
    keys = sorted(citations, key=len, reverse=True)
    anchor = r"(?::\d+(?:-\d+)?(?:, ?\d+(?:-\d+)?)*)?"
    pattern = re.compile(r"`?(?<![\w/])(" + "|".join(map(re.escape, keys)) + r")(?![\w/])" + anchor + "`?" + anchor +
                         r"(?: 9[ab](?:\.\d+)*(?: item \d+)?)?")
    encoded = [key.encode() for key in keys]
    return {path: data if b"\0" in data or not any(key in data for key in encoded) else
            pattern.sub(lambda match: citations[match.group(1)], data.decode("utf-8", "surrogateescape"))
            .encode("utf-8", "surrogateescape") for path, data in texts.items()}


def unlisted(data: bytes, dropped: set[str]) -> bytes:
    """A JSON object keyed by repository paths (at any depth) without the dropped ones' keys: each such key's line,
    when the object holds one key per line, or the whole object re-serialised, when that reproduces the committed
    bytes; else unchanged (its mentions then block the export)."""
    try:
        listing = json.loads(data)
    except ValueError:
        return data
    kept = _without(listing, dropped)
    if kept == listing:
        return data
    lines = data.decode("utf-8").splitlines(keepends=True)
    key = re.compile(r'\s*"((?:[^"\\]|\\.)*)":')
    out: list[str] = []
    for line in lines:
        found = key.match(line)
        if found and json.loads(f'"{found[1]}"') in dropped:
            continue
        if line.lstrip().startswith(("}", "]")) and out and out[-1].rstrip().endswith(","):
            out[-1] = out[-1].rstrip()[:-1] + out[-1][len(out[-1].rstrip()):]
        out.append(line)
    try:
        if json.loads("".join(out)) == kept:
            return "".join(out).encode()
    except ValueError:
        pass
    for indent, end in itertools.product((None, 1, 2, 4), ("", "\n")):
        if (json.dumps(listing, indent=indent, ensure_ascii=False) + end).encode() == data:
            return (json.dumps(kept, indent=indent, ensure_ascii=False) + end).encode()
    return data


def _without(value, dropped: set[str]):
    """``value`` with every dict key in ``dropped`` removed, at any depth."""
    if isinstance(value, dict):
        return {k: _without(v, dropped) for k, v in value.items() if k not in dropped}
    if isinstance(value, list):
        return [_without(v, dropped) for v in value]
    return value


def ignores(data: bytes, blocks: tuple[str, ...]) -> bytes:
    """A .gitignore without ``blocks`` (those naming private local material), each of which it must hold."""
    text = data.decode("utf-8")
    missing = [block for block in blocks if block not in text]
    if missing:
        raise ValueError(f".gitignore blocks to drop that it does not hold: {missing}")
    for block in blocks:
        text = text.replace(block, "")
    return text.encode()


def attributes(data: bytes, dropped: set[str]) -> bytes:
    """A .gitattributes without the lines whose pattern is a dropped path."""
    return b"".join(line for line in data.splitlines(keepends=True)
                    if line.split(maxsplit=1)[:1] not in ([path.encode()] for path in dropped))


def export(head: dict[str, tuple[int, bytes]], rules) -> dict[str, tuple[int, bytes]]:
    """The public files of ``head``: cited, path-keyed JSON listings without the dropped paths, the .gitattributes
    without their lines, the .gitignore without private local material."""
    files = {path: head[path] for path in public(head, rules.EXCLUDE)}
    dropped = set(head) - set(files)
    kept = {path: unlisted(data, dropped) if path.endswith(".json") else
            attributes(data, dropped) if path == ".gitattributes" else data for path, (_, data) in files.items()}
    cited = cite(kept, rules.citations(head)) | {".gitignore": ignores(files[".gitignore"][1], rules.LOCAL_IGNORES)}
    return {path: (mode, cited[path]) for path, (mode, _) in files.items()}


def readable(files: dict[str, tuple[int, bytes]]) -> dict[str, bytes]:
    """What the detectors read: each file's text, and each path as a text of its own (`<path> (path)`)."""
    return {path: data for path, (_, data) in files.items()} | {f"{path} (path)": path.encode() for path in files}


def blockers(head: dict[str, tuple[int, bytes]], files: dict[str, tuple[int, bytes]], rules) -> list[str]:
    """Why the tree cannot be released, per match in a file or a path: the generic detectors, the private terms, and
    mentions of a dropped file (by path, or by a file name no other file of HEAD has) or of a cited dir (a reference the
    citation table does not map)."""
    dropped = set(head) - set(files)
    names = collections.Counter(path.rsplit("/", 1)[-1] for path in head)
    unique = {path.rsplit("/", 1)[-1] for path in dropped if names[path.rsplit("/", 1)[-1]] == 1}
    return problems(readable(files), GENERIC | rules.TERMS, frozenset(dropped | unique) | frozenset(rules.CITED_DIRS),
                    detail=True)


def main(out: Path) -> int:
    rules = private()
    if rules is None:
        sys.exit(f"{PRIVATE.name} is missing: the release is exported from the private repository")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    from experiments.release.replica_gate import tree, unverified
    from tests.known_misses import RELEASE_MODELS, release_blockers
    head = head_files()
    files = export(head, rules)
    refused = unreviewed(head, rules.EXCLUDE)
    if refused:
        print("\n".join(f"{path}: refused (neither listed nor excluded)" for path in refused))
        print(f"{len(refused)} files refused by default; list ({MANIFEST}) or exclude each")
    at = tree() or "a work tree off HEAD"
    found = blockers(head, files, rules) + [f"{m.model} {m.group} {m.key!r}: known conformance miss"
                                            for m in release_blockers()] + [
        f"{model}: release gate: {why}" for model in RELEASE_MODELS for why in unverified(model, at)]
    if found:
        print("\n".join(found))
        counts = sorted(collections.Counter(line.split(": ")[1] for line in found).items())
        print(f"refused: {len(found)} release blockers ({', '.join(f'{kind} {n}' for kind, n in counts)}); "
              "nothing written")
        return 1
    mode, ignore = files[".gitignore"]
    ignore += b"" if ignore.endswith(b"\n") else b"\n"
    files[".gitignore"] = mode, ignore + "".join(f"{line}\n" for line in rules.CITED_DIRS).encode()
    for path, (mode, data) in files.items():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_bytes(data)
        (out / path).chmod(mode)
    print(f"wrote {len(files)} files to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
