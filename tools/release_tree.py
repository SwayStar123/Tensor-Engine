"""The public release tree: the tracked files of HEAD on an allowlist, minus the internal paths, for the squashed
release commit. `python tools/release_tree.py <empty dir>` writes it; it refuses while a forbidden string is in the
tree or a `docs/papers/licences.md` row is not `ship`."""
from __future__ import annotations

import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ("LICENSE", "NOTICE", "README.md", "pyproject.toml", "MANIFEST.in", ".gitignore", ".gitattributes",
           "tensor_engine/", "tests/", "tools/", "formal/", "experiments/", "docs/")
# internal process (agent instructions, task briefs, pro prompts and answers); references/ is gitignored, never tracked
EXCLUDE = ("CLAUDE.md", "results/", "docs/cloud_leads/", "docs/cloud_tasks.md")
LICENCES = "docs/papers/licences.md"
FORBIDDEN = {
    "internal process": re.compile(r"cloud_leads|ccpool|\bcodex\b|CTO\.md|pro_prompts|pro_answers|pro-answers|"
                                   r"staged/results", re.I),
    "private line": re.compile(r"\blr[-_ ]?free\b|learning[- ]rate[- ]free|few[- ]run scaling", re.I),
    "local path": re.compile(r"(?<![\w\\])[A-Z]:[\\/](?:Users|MyStuff|Lean|Scratch)\b|/home/\w+/|/Users/\w+/|"
                             r"/tmp/claude|/d/(?:Lean|MyStuff)\b"),
    # a literal credential: a known key format, or a mixed letter-and-digit value assigned to a credential-named key;
    # AWS's documented example credentials end in EXAMPLE
    "secret": re.compile(r"AKIA(?![0-9A-Z]*EXAMPLE)[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
                         r"\bsk-[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bxox[abpr]-[A-Za-z0-9-]{10,}|"
                         r"[0-9a-f]{32}\.r2\.cloudflarestorage|"
                         r"(?i:(?:secret|token|password|access_key|api_key)\w*['\"]?\s*[:=]\s*['\"])"
                         r"(?![\w/+=-]*EXAMPLE)(?=[\w/+=-]*[0-9])(?=[\w/+=-]*[A-Za-z])[\w/+=-]{16,}['\"]"),
}
SCANNER = ("tools/release_tree.py", "tests/test_release_tree.py")  # they spell the patterns out


def public(path: str) -> bool:
    return path.startswith(INCLUDE) and not path.startswith(EXCLUDE)


def head_files(root: Path = ROOT) -> dict[str, bytes]:
    """Every file of HEAD as committed (untracked and ignored files cannot leak in; no EOL conversion)."""
    command = ["git", "-c", "core.autocrlf=false", "archive", "--format=tar", "HEAD"]
    archive = subprocess.run(command, cwd=root, capture_output=True, check=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        return {member.name: tar.extractfile(member).read() for member in tar.getmembers() if member.isfile()}


def problems(files: dict[str, bytes]) -> list[str]:
    """`path:line: kind` for each forbidden string in a text file."""
    found = []
    for path, data in sorted(files.items()):
        if b"\0" in data or path in SCANNER:
            continue
        text = data.decode("utf-8", errors="replace")
        found += [f"{path}:{text.count(chr(10), 0, match.start()) + 1}: {kind}"
                  for kind, pattern in FORBIDDEN.items() for match in pattern.finditer(text)]
    return found


def licence_rows(text: str) -> dict[str, str]:
    """File stem -> verdict, from the licence table."""
    return dict(re.findall(r"^\| ([a-z0-9_]+) \|.*\| ([a-z-]+) \| \d+ \|\r?$", text, flags=re.M))


def blockers(files: dict[str, bytes]) -> list[str]:
    """Why the tree cannot be released: forbidden strings and paper files not cleared to ship."""
    verdicts = licence_rows(files[LICENCES].decode("utf-8"))
    papers = {Path(path).stem for path in files if re.fullmatch(r"docs/papers/[^/]+\.md", path)} - {"index", "licences"}
    unlisted = [f"docs/papers/{stem}.md: no licence row" for stem in sorted(papers - set(verdicts))]
    held = [f"docs/papers/{stem}.md: {verdict}" for stem, verdict in sorted(verdicts.items()) if verdict != "ship"]
    return problems(files) + unlisted + held


def main(out: Path) -> int:
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    files = {path: data for path, data in head_files().items() if public(path)}
    found = blockers(files)
    if found:
        print("\n".join(found))
        print(f"refused: {len(found)} release blockers; nothing written")
        return 1
    for path, data in files.items():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_bytes(data)
    print(f"wrote {len(files)} files to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
