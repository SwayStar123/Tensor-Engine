"""Prototype: a structured form of the derivation golden shards (`tests/golden/derivation/*.txt`).

    python tools/golden_store.py stats                    # every shard: text vs structured size, round trip checked
    python tools/golden_store.py merge-driver %O %A %B    # git merge driver: a three-way merge of one shard's text

`parse` reads a shard's text into cases (their lines, with a `key=[names]` line as a list, and their rule tables as
cells); `render` writes that text back byte for byte. `encode` is the stored form: a table holds only the columns and
footers that differ from an earlier table of its case (``like``), the settings' labels are stated once per shard.
`merge3` merges two changes of one shard by case, line key, name-list member and table cell; it raises `Conflict` only
where both sides changed one of those differently. The merged text is a proposal: the golden test still compares it
with the combined tree's dump.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SHARDS = REPO / "tests" / "golden" / "derivation"
DASHES = re.compile(r"^-+(  -+)*$")
LIST_LINE = re.compile(r"^(\s*\w+)=(\[.*\])$")
TAIL = ("verified:", "uncredited:")      # a table's own lines after its footers
ABSENT = object()


class Conflict(Exception):
    """Both sides changed the same place differently; ``args[0]`` is its path."""


# ----- text <-> cases --------------------------------------------------------------------------------------

def _names(line: str):
    """A `key=[...]` line of plain strings whose repr is the line: (key, names), else None."""
    if match := LIST_LINE.match(line):
        try:
            names = ast.literal_eval(match.group(2))
        except (ValueError, SyntaxError):
            return None
        if all(isinstance(name, str) for name in names) and repr(names) == match.group(2):
            return match.group(1), names
    return None


def _spans(dashes: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for dash in dashes.split("  "):
        spans.append((start, start + len(dash)))
        start += len(dash) + 2
    return spans


def _is_row(line: str, spans) -> bool:
    """A table row: unindented, with the two blanks before each column it reaches."""
    if not line or line[0].isspace() or line.startswith(("=== ", "--- ")):
        return False
    return all(line[a - 2:a] == "  " for a, _ in spans[1:] if a < len(line))


def _cells(line: str, spans) -> list[str]:
    return [line[a:b].strip() if i < len(spans) - 1 else line[a:].strip() for i, (a, b) in enumerate(spans)]


def parse(text: str) -> list[dict]:
    """The shard's cases, in order: ``label`` (None before the first `===`), ``lines`` (text, or ``{key: names}``),
    ``tables`` (``label``, ``header``, ``rows``, ``notes``: its footers, ``tail``: the lines after them)."""
    assert text.endswith("\n") and "\r" not in text
    lines = text[:-1].split("\n")
    cases, case, label, i = [], None, None, 0

    def here():
        nonlocal case
        if case is None:
            case = {"label": None, "lines": [], "tables": []}
            cases.append(case)
        return case

    while i < len(lines):
        line = lines[i]
        if line.startswith("=== "):
            assert label is None
            case = {"label": line[4:], "lines": [], "tables": []}
            cases.append(case)
        elif line.startswith("--- "):
            assert label is None
            label = line[4:]
        elif line.startswith("param ") and i + 1 < len(lines) and DASHES.match(lines[i + 1]):
            spans = _spans(lines[i + 1])
            table = {"label": label, "header": _cells(line, spans), "rows": [], "notes": [], "tail": []}
            label, i = None, i + 2
            while i < len(lines) and _is_row(lines[i], spans) and not lines[i].startswith(TAIL):
                table["rows"].append(_cells(lines[i], spans))
                i += 1
            here()["tables"].append(table)
            continue
        else:
            assert label is None, f"a label without its table: {label}"
            tables = here()["tables"]
            if not tables:
                found = _names(line)
                case["lines"].append(line if found is None else {found[0]: found[1]})
            elif tables[-1]["tail"] or line.startswith(TAIL):
                tables[-1]["tail"].append(line)
            else:
                tables[-1]["notes"].append(line)
        i += 1
    return cases


def _table_text(table: dict) -> list[str]:
    rows = [table["header"], *table["rows"]]
    widths = [max(len(row[i]) for row in rows) for i in range(len(table["header"]))]
    out = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    out.insert(1, "  ".join("-" * w for w in widths))
    return out


def render(cases: list[dict]) -> str:
    out = []
    for case in cases:
        if case["label"] is not None:
            out.append(f"=== {case['label']}")
        for line in case["lines"]:
            out.append(line if isinstance(line, str) else "".join(f"{key}={names!r}" for key, names in line.items()))
        for table in case["tables"]:
            if table["label"] is not None:
                out.append(f"--- {table['label']}")
            out += [*_table_text(table), *table["notes"], *table["tail"]]
    return "\n".join(out) + "\n"


# ----- stored form -------------------------------------------------------------------------------------------

def encode(cases: list[dict]) -> dict:
    """The stored form: the tables' labels once (``settings``); a table as its difference from the earlier table of
    its case sharing the most columns (``like``): the columns that differ, and its footers only if they do."""
    settings: dict[str | None, int] = {}
    out = []
    for case in cases:
        tables = []
        for k, table in enumerate(case["tables"]):
            stored = {"setting": settings.setdefault(table["label"], len(settings))}
            columns = list(zip(*table["rows"])) if table["rows"] else [() for _ in table["header"]]
            best = None
            for j, other in enumerate(case["tables"][:k]):
                if other["header"] == table["header"] and len(other["rows"]) == len(table["rows"]):
                    theirs = list(zip(*other["rows"])) if other["rows"] else columns
                    differing = [i for i, column in enumerate(columns) if column != theirs[i]]
                    if best is None or len(differing) < len(best[1]):
                        best = (j, differing)
            if best is None:
                stored |= {"header": table["header"], "rows": table["rows"], "notes": table["notes"]}
            else:
                stored |= {"like": best[0], "columns": {table["header"][i]: list(columns[i]) for i in best[1]}}
                if table["notes"] != case["tables"][best[0]]["notes"]:
                    stored["notes"] = table["notes"]
            tables.append(stored | {"tail": table["tail"]})
        out.append({"label": case["label"], "lines": case["lines"], "tables": tables})
    return {"settings": list(settings), "cases": out}


def decode(stored: dict) -> list[dict]:
    cases = []
    for case in stored["cases"]:
        tables = []
        for entry in case["tables"]:
            if "like" in entry:
                base = tables[entry["like"]]
                columns = [entry["columns"].get(name, [row[i] for row in base["rows"]])
                           for i, name in enumerate(base["header"])]
                rows = [list(row) for row in zip(*columns)]
                header, notes = base["header"], entry.get("notes", base["notes"])
            else:
                header, rows, notes = entry["header"], entry["rows"], entry["notes"]
            tables.append({"label": stored["settings"][entry["setting"]], "header": header, "rows": rows,
                           "notes": notes, "tail": entry["tail"]})
        cases.append({"label": case["label"], "lines": case["lines"], "tables": tables})
    return cases


def dumps(stored) -> str:
    """JSON with one line per case line, list member, table row, column and footer (what git diffs and merges)."""
    def flat(value):
        return json.dumps(value, ensure_ascii=False)

    def block(value, depth, inline):
        pad = " " * depth
        if isinstance(value, dict) and not inline:
            body = ",\n".join(f"{pad} {flat(k)}: {block(v, depth + 1, isinstance(v, list) and k == 'rows')}"
                              for k, v in value.items())
            return "{\n" + body + f"\n{pad}}}" if value else "{}"
        if isinstance(value, list) and value and (inline or any(isinstance(v, (dict, list)) for v in value)
                                                    or len(flat(value)) > 100):
            return "[\n" + ",\n".join(f"{pad} {flat(v) if inline else block(v, depth + 1, False)}"
                                      for v in value) + f"\n{pad}]"
        return flat(value)
    return block(stored, 0, False) + "\n"


# ----- three-way merge ---------------------------------------------------------------------------------------

def _line_key(line) -> str:
    if not isinstance(line, str):
        return next(iter(line))
    head = line.split("=", 1)[0] if "=" in line and ": " not in line.split("=", 1)[0] else line.split(": ", 1)[0]
    return head


def _keyed(items, key):
    keys = [key(item) for item in items]
    return dict(zip(keys, items)) if len(set(keys)) == len(keys) else None


def _merge_bag(base: list, ours: list, theirs: list) -> list:
    """Lists read as bags: ours, less what theirs removed (last occurrences), plus what theirs added, each after
    its predecessor in theirs; sorted again when all three were."""
    spell = [[json.dumps(item, sort_keys=True) for item in items] for items in (base, ours, theirs)]
    b, o, t = spell
    merged = list(o)
    for item, count in (Counter(b) - Counter(t)).items():
        for _ in range(min(count, merged.count(item))):
            del merged[len(merged) - 1 - merged[::-1].index(item)]
    missing = Counter(t) - Counter(b)
    for position, item in enumerate(t):
        if missing[item] > 0 and t[:position + 1].count(item) > Counter(b)[item]:
            missing[item] -= 1
            before = next((p for p in reversed(t[:position]) if p in merged), None)
            merged.insert(len(merged) - merged[::-1].index(before) if before is not None else 0, item)
    if all(items == sorted(items) for items in spell):
        merged.sort()
    return [json.loads(item) for item in merged]


def _merge_keyed(base, ours, theirs, key, merge, path):
    """Lists of keyed items: each key merged on its own; ours' order, theirs' new keys after their predecessors.
    With a repeated key the lists merge as bags of whole items."""
    tables = [_keyed(items, key) for items in (base, ours, theirs)]
    if None in tables:
        return _merge_bag(base, ours, theirs)
    b, o, t = tables
    order = [k for k in o if k in t or k not in b]       # theirs' removals drop here
    for position, k in enumerate(t):
        if k not in o and k not in b:
            before = next((p for p in reversed(list(t)[:position]) if p in order), None)
            order.insert(order.index(before) + 1 if before is not None else 0, k)
    merged = []
    for k in order:
        item = merge(b.get(k, ABSENT), o.get(k, ABSENT), t.get(k, ABSENT), f"{path}/{k}")
        if item is not ABSENT:
            merged.append(item)
    return merged


def _merge_value(base, ours, theirs, path):
    if ours == theirs or theirs == base:
        return ours
    if ours == base:
        return theirs
    values = (base, ours, theirs)
    if all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in values):
        return _merge_bag(base, ours, theirs)
    if all(isinstance(v, dict) for v in values) and len(base) == len(ours) == len(theirs) == 1:
        (bk, bv), (ok, ov), (tk, tv) = (next(iter(v.items())) for v in values)
        if bk == ok == tk:
            return {bk: _merge_value(bv, ov, tv, f"{path}/{bk}")}
    raise Conflict(path)


def _merge_table(base, ours, theirs, path):
    if ABSENT in (base, ours, theirs):
        return _merge_value(base, ours, theirs, path)
    header = _merge_value(base["header"], ours["header"], theirs["header"], f"{path}/header")
    rows = _merge_keyed(base["rows"], ours["rows"], theirs["rows"], lambda row: row[0], _merge_value, f"{path}/rows")
    return {"label": ours["label"], "header": header, "rows": rows,
            "notes": _merge_keyed(base["notes"], ours["notes"], theirs["notes"], str, _merge_value, f"{path}/notes"),
            "tail": _merge_keyed(base["tail"], ours["tail"], theirs["tail"], _line_key, _merge_value, f"{path}/tail")}


def _merge_case(base, ours, theirs, path):
    if ABSENT in (base, ours, theirs):
        return _merge_value(base, ours, theirs, path)
    return {"label": ours["label"],
            "lines": _merge_keyed(base["lines"], ours["lines"], theirs["lines"], _line_key, _merge_value,
                                  f"{path}/lines"),
            "tables": _merge_keyed(base["tables"], ours["tables"], theirs["tables"], lambda t: t["label"],
                                   _merge_table, f"{path}/tables")}


def merge3(base: str, ours: str, theirs: str) -> str:
    """The shard text holding both sides' changes of ``base``; raises `Conflict`."""
    cases = _merge_keyed(parse(base), parse(ours), parse(theirs), lambda case: case["label"], _merge_case, "")
    return render(cases)


# ----- commands ------------------------------------------------------------------------------------------------

def stats() -> int:
    total_text = total_stored = zip_text = zip_stored = 0
    for path in sorted(SHARDS.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        cases = parse(text)
        stored = dumps(encode(cases))
        if render(cases) != text or render(decode(json.loads(stored))) != text:
            sys.exit(f"golden_store: {path.name} does not round-trip")
        sizes = len(text.encode()), len(stored.encode())
        print(f"{path.stem:45} {sizes[0]:>10,} -> {sizes[1]:>9,} bytes   {text.count(chr(10)):>6,} -> "
              f"{stored.count(chr(10)):>6,} lines")
        total_text += sizes[0]
        total_stored += sizes[1]
        zip_text += len(gzip.compress(text.encode()))
        zip_stored += len(gzip.compress(stored.encode()))
    print(f"{'all shards':45} {total_text:>10,} -> {total_stored:>9,} bytes (gzipped {zip_text:,} -> {zip_stored:,})")
    return 0


def merge_driver(base: Path, ours: Path, theirs: Path) -> int:
    """Git's merge driver protocol: the result replaces ``ours``; a conflict leaves it and exits 1."""
    try:
        merged = merge3(*(path.read_text(encoding="utf-8") for path in (base, ours, theirs)))
    except (Conflict, AssertionError) as conflict:
        print(f"golden_store: conflict at {conflict}", file=sys.stderr)
        return 1
    ours.write_text(merged, encoding="utf-8", newline="\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("stats")
    driver = sub.add_parser("merge-driver")
    driver.add_argument("paths", nargs=3, type=Path, metavar="FILE")
    args = ap.parse_args(argv)
    return stats() if args.command == "stats" else merge_driver(*args.paths)


if __name__ == "__main__":
    sys.exit(main())
