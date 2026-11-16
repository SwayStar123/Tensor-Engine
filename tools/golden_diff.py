"""Classify the changes of the derivation golden (`tests/golden/derivation/`, written by `tools/behaviour_dump.py`).

    python tools/golden_diff.py [--base REV] [--head REV] [--fail-on-values]

Per shard, between --base (default origin/master) and --head (default the working tree): (a) rows whose values changed,
old -> new; (b) rows whose stated set changed (a reorder is not); (c) annotation-only changes by kind (star markers,
footnotes, reordered stated lists); (d) rows added or removed. A row is a `key: value` line or a rule-table row.
A changed table label or row key reads as (d), so `--fail-on-values` does not see value changes under it.
"""
from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SHARDS = Path("tests/golden/derivation")
DASHES = re.compile(r"^-+(  -+)*$")
ASSIGNMENT = re.compile(r"^(\w+)=(.*)$")
STATED_SUFFIX = re.compile(r"^(.*?)\s*stated=(\[.*\])$")


@dataclass(frozen=True)
class Row:
    fields: tuple          # ((column, text), ...): one pair for a line, one per column for a table row
    stated: tuple | None = None
    star: bool = False


@dataclass
class ShardDiff:
    values: list = field(default_factory=list)       # (row key, ((column, old, new), ...))
    stated: list = field(default_factory=list)       # (row key, added names, removed names)
    annotations: Counter = field(default_factory=Counter)
    added: list = field(default_factory=list)
    removed: list = field(default_factory=list)

    def merge(self, other: ShardDiff) -> None:
        self.values += other.values
        self.stated += other.stated
        self.annotations += other.annotations
        self.added += other.added
        self.removed += other.removed


def _line_row(line: str) -> tuple[str, Row]:
    if match := ASSIGNMENT.match(line):
        key, value = match.groups()
    else:
        key, _, value = line.partition(": ")
    stated = None
    if match := STATED_SUFFIX.match(value):
        value, stated = match.group(1), tuple(ast.literal_eval(match.group(2)))
    return key, Row((("", value),), stated)


def _table_rows(header: str, dashes: str, body: list[str]) -> list[tuple[str, Row]]:
    spans, start = [], 0
    for dash in dashes.split("  "):
        spans.append((start, start + len(dash)))
        start += len(dash) + 2

    def cells(line):
        return [line[a:b].strip() if i < len(spans) - 1 else line[a:].strip() for i, (a, b) in enumerate(spans)]

    columns = cells(header)
    out = []
    for line in body:
        if line.startswith("* "):
            out.append(("footnote", Row((("", line),))))
            continue
        name, *rest = cells(line)
        out.append((name.rstrip("*"), Row(tuple(zip(columns[1:], rest)), star=name.endswith("*"))))
    return out


def parse_shard(text: str) -> dict[tuple, list[Row]]:
    """Row key (case, table, key) -> its rows in file order (a key can repeat within a case)."""
    rows: dict[tuple, list[Row]] = defaultdict(list)
    lines = text.splitlines()
    case, label, tables, i = "", "", 0, 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("=== "):
            case, label, tables = line[4:], "", 0
        elif line.startswith("--- "):
            label = line[4:]
        elif line.startswith("param ") and i + 1 < len(lines) and DASHES.match(lines[i + 1]):
            table = label or f"table {tables}"
            tables, label, j = tables + 1, "", i + 2
            while j < len(lines) and lines[j] and not lines[j][0].isspace() and not lines[j].startswith(("=== ", "--- ")):
                j += 1
            for key, row in _table_rows(line, lines[i + 1], lines[i + 2:j]):
                rows[case, table, key].append(row)
            i = j
            continue
        elif line.strip():
            key, row = _line_row(line.strip())
            rows[case, label, key].append(row)
        i += 1
    return rows


def _pair(old: list[Row], new: list[Row]) -> tuple[list[tuple[Row, Row]], list[Row], list[Row]]:
    """Match old and new rows of one key: identical, then equal fields, then by position."""
    old, new, pairs = list(old), list(new), []
    for same in (lambda a, b: a == b, lambda a, b: a.fields == b.fields):
        for a in list(old):
            b = next((b for b in new if same(a, b)), None)
            if b is not None:
                old.remove(a)
                new.remove(b)
                pairs.append((a, b))
    while old and new:
        pairs.append((old.pop(0), new.pop(0)))
    return pairs, old, new


def _classify(key: tuple, a: Row, b: Row, out: ShardDiff) -> None:
    if key[2] == "footnote":
        if a != b:
            out.annotations["footnote"] += 1
        return
    if a.fields != b.fields:
        changed = tuple((c, x, y) for (c, x), (_, y) in zip(a.fields, b.fields) if x != y) or (
            ("columns", str([c for c, _ in a.fields]), str([c for c, _ in b.fields])),)
        out.values.append((key, changed))
    if (a.stated is None) != (b.stated is None):
        out.values.append((key, (("stated", str(a.stated), str(b.stated)),)))
    elif a.stated is not None and a.stated != b.stated:
        added, removed = Counter(b.stated) - Counter(a.stated), Counter(a.stated) - Counter(b.stated)
        if added or removed:
            out.stated.append((key, sorted(added.elements()), sorted(removed.elements())))
        else:
            out.annotations["stated reordered"] += 1
    if a.star != b.star:
        out.annotations["star marker"] += 1


def _stated_row(row: Row) -> Row:
    """A `stated=[...]` line: the list is the row's stated set, not its value."""
    text = row.fields[0][1]
    return Row((("", ""),), tuple(ast.literal_eval(text)), row.star)


def diff_shard(old_text: str, new_text: str) -> ShardDiff:
    out = ShardDiff()
    old, new = parse_shard(old_text), parse_shard(new_text)
    for key in sorted(old.keys() | new.keys()):
        before, after = old.get(key, []), new.get(key, [])
        if key[2] == "stated":
            before, after = [_stated_row(r) for r in before], [_stated_row(r) for r in after]
        pairs, gone, new_rows = _pair(before, after)
        for a, b in pairs:
            _classify(key, a, b, out)
        if key[2] == "footnote":
            if gone or new_rows:
                out.annotations["footnote"] += len(gone) + len(new_rows)
            continue
        out.removed += [key] * len(gone)
        out.added += [key] * len(new_rows)
    return out


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout


def read_shards(rev: str | None) -> dict[str, str]:
    """Shard name -> text at a git revision, or in the working tree for None."""
    if rev is None:
        return {p.stem: p.read_text(encoding="utf-8") for p in sorted((REPO / SHARDS).glob("*.txt"))}
    names = _git("ls-tree", "--name-only", rev, f"{SHARDS.as_posix()}/").split()
    return {Path(n).stem: _git("show", f"{rev}:{n}") for n in names}


def diff_revisions(base: str | None, head: str | None) -> dict[str, ShardDiff]:
    old, new = read_shards(base), read_shards(head)
    return {name: diff_shard(old.get(name, ""), new.get(name, "")) for name in sorted(old.keys() | new.keys())}


def _where(key: tuple) -> str:
    case, table, name = key
    return " / ".join(part for part in (case, table, name) if part)


def _clip(text: str, width: int = 100) -> str:
    return text if len(text) <= width else text[:width] + "..."


def format_report(diffs: dict[str, ShardDiff], limit: int = 12) -> str:
    out = []
    for shard, d in diffs.items():
        if not (d.values or d.stated or d.annotations or d.added or d.removed):
            continue
        out.append(f"== {shard}")
        if d.values:
            out.append(f"  (a) {len(d.values)} value changes")
            for key, changes in d.values[:limit]:
                out += [f"      {_where(key)}{f' [{c}]' if c else ''}: {_clip(x)} -> {_clip(y)}" for c, x, y in changes]
            if len(d.values) > limit:
                out.append(f"      ... {len(d.values) - limit} more")
        if d.stated:
            groups = Counter((tuple(a), tuple(r)) for _, a, r in d.stated)
            out.append(f"  (b) {len(d.stated)} stated-set changes")
            out += [f"      {', '.join([f'+{n}' for n in a] + [f'-{n}' for n in r])}  (x{n} rows)"
                    for (a, r), n in groups.most_common(limit)]
        if d.annotations:
            out.append("  (c) annotation-only: " + ", ".join(f"{k} x{n}" for k, n in sorted(d.annotations.items())))
        for label, keys in (("added", d.added), ("removed", d.removed)):
            if keys:
                places = sorted({_where(k) for k in keys})
                out.append(f"  (d) {len(keys)} {label}: " + "; ".join(places[:3]) + (" ..." * (len(places) > 3)))
    totals = ShardDiff()
    for d in diffs.values():
        totals.merge(d)
    out.append(f"GOLDEN DIFF: {len(totals.values)} value changes, {len(totals.stated)} stated-set changes, "
               f"{sum(totals.annotations.values())} annotation-only, {len(totals.added)} added, "
               f"{len(totals.removed)} removed")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="origin/master", help="revision of the old golden (default origin/master)")
    ap.add_argument("--head", help="revision of the new golden (default the working tree)")
    ap.add_argument("--fail-on-values", action="store_true", help="exit 1 if any value changed (not stated sets, rows)")
    args = ap.parse_args(argv)
    diffs = diff_revisions(args.base, args.head)
    print(format_report(diffs))
    return int(args.fail_on_values and any(d.values for d in diffs.values()))


if __name__ == "__main__":
    sys.exit(main())
