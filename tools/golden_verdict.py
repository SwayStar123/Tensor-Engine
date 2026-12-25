"""Prototype: what a change of the derivation golden is, for a merge train to accept or to show.

    python tools/golden_verdict.py classify [--base REV] [--head REV]     # one change, collapsed over shards
    python tools/golden_verdict.py history [--since DATE]                 # every master commit that moved the golden
    python tools/golden_verdict.py rename OLD NEW                         # rewrite the working tree's shards
    python tools/golden_verdict.py covers --base REV --head REV BRANCH... # head's moves are the branches' own

A change is read in two steps. Renames first: a premise name removed and another added on the same rows is a candidate,
and it is a rename only if rewriting the base's lists with it reproduces the head (so `rename` is proved by
reconstruction, never guessed). What remains is compared place by place (`flat`), each place by what it holds:

    coefficient   a rule-table cell or an exponent line (param, forward, delta, own, grad, exposure, factors)
    structure     a case, table, parameter row, band, crossover or refusal added, removed or reworded
    premises      a case's stated set
    report        anything else (issues, coupled, conventions, verified / uncredited counts, row markers)
    rename        nothing but proved renames

The verdict is the first of these present. `covers` is the train's question: every move between the base and the
combined tree's golden appears, with the same result, in some branch's own diff against its merge base.
"""
from __future__ import annotations

import argparse
import difflib
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools import golden_diff, golden_store  # noqa: E402

COEFFICIENT_LINES = ("param ", "forward ", "delta ", "own ", "grad ", "exposure ", "factors")
STRUCTURE_LINES = ("band ", "crossover ")
MARKS = "*~+^!"       # `format_table`'s row markers
ORDER = ("coefficient", "structure", "premises", "report", "rename", "none")


def renamed(text: str, renames: dict[str, str]) -> str:
    """``text`` with each name list's members renamed and sorted again where it was sorted."""
    cases = golden_store.parse(text)
    for case in cases:
        for i, line in enumerate(case["lines"]):
            if not isinstance(line, str):
                (key, names), = line.items()
                new = [renames.get(name, name) for name in names]
                case["lines"][i] = {key: sorted(new) if names == sorted(names) else new}
    return golden_store.render(cases)


def flat(shard: str, text: str) -> dict[tuple, object]:
    """Every place of a shard -> what it holds: ``(kind, shard, case, where..., name)``. A repeated key gets its
    occurrence number."""
    out, seen = {}, Counter()

    def put(kind, *where, value):
        seen[kind, where] += 1
        out[(kind, shard, *where) + ((seen[kind, where],) if seen[kind, where] > 1 else ())] = value

    for case in golden_store.parse(text):
        label = case["label"] or ""
        put("structure", label, "case", value=True)
        for line in case["lines"]:
            if not isinstance(line, str):
                (key, names), = line.items()
                key = key.strip()
                for name in names:
                    put("premises" if key == "stated" else "report", label, key, name, value=True)
                if names != sorted(names):
                    put("report", label, key, "order", value=tuple(names))
                continue
            key = golden_store._line_key(line).strip()
            kind = "coefficient" if key.startswith(COEFFICIENT_LINES) else \
                "structure" if key.startswith(STRUCTURE_LINES) else "report"
            put(kind, label, key, value=line.strip()[len(key):])
        for table in case["tables"]:
            setting = table["label"] or "table"
            put("structure", label, setting, "table", value=True)
            for row in table["rows"]:
                param = row[0].rstrip(MARKS)
                put("structure", label, setting, param, "row", value=True)
                put("report", label, setting, param, "marks", value=row[0][len(param):])
                for column, cell in zip(table["header"][1:], row[1:]):
                    put("coefficient", label, setting, param, column, value=cell)
            for note in table["notes"]:
                put("structure" if note[:2] in ("^ ", "! ", "~ ") else "report", label, setting, "note", note,
                    value=True)
            for line in table["tail"]:
                key = golden_store._line_key(line).strip()
                put("coefficient" if key.startswith(COEFFICIENT_LINES) else "report", label, setting, key,
                    value=line.strip()[len(key):])
    return out


def moves(old: dict[str, str], new: dict[str, str]) -> dict[tuple, tuple]:
    """Place -> (before, after) for every place that differs (None: absent). A place under an added or removed case,
    table or row is that one move."""
    before, after = ({key: value for name, text in side.items() for key, value in flat(name, text).items()}
                     for side in (old, new))
    changed = {key: (before.get(key), after.get(key)) for key in before.keys() | after.keys()
               if before.get(key) != after.get(key)}
    containers = ("case", "table", "row")
    whole = {key[1:-1] for key in changed if key[0] == "structure" and key[-1] in containers}
    return {key: pair for key, pair in changed.items()
            if not any(key[1:k] in whole for k in range(3, len(key) - (key[-1] in containers)))}


def leaf(key: tuple) -> str:
    """A place's own name (its last part, before an occurrence number)."""
    return key[-1] if isinstance(key[-1], str) else key[-2]


def candidates(found: dict[tuple, tuple]) -> dict[str, str]:
    """Removed name -> added name where both change on exactly the same stated lists (ties by spelling)."""
    gone, came = defaultdict(set), defaultdict(set)
    for key, (before, _) in found.items():
        if key[0] == "premises":
            (gone if before else came)[leaf(key)].add(key[1:key.index(leaf(key))])
    pairs = {}
    for old, rows in gone.items():
        same = [new for new, where in came.items() if where == rows and new not in pairs.values()]
        if same:
            pairs[old] = max(same, key=lambda new: difflib.SequenceMatcher(None, old, new).ratio())
    return pairs


class Change:
    """One golden change: its proved renames and the moves that remain after them."""

    def __init__(self, old: dict[str, str], new: dict[str, str]):
        self.renames = {}
        for before, after in candidates(moves(old, new)).items():
            trial = self.renames | {before: after}
            left = moves({name: renamed(text, trial) for name, text in old.items()}, new)
            if not any(key[0] == "premises" and leaf(key) in (before, after) for key in left):
                self.renames = trial
        old = {name: renamed(text, self.renames) for name, text in old.items()}
        self.moves = moves(old, new)
        self.shards = sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))

    def groups(self) -> dict[str, Counter]:
        """Kind -> each distinct move with the places it happens at, collapsed over shards, cases and settings."""
        out = {kind: Counter() for kind in ORDER[:4]}
        for key, (before, after) in self.moves.items():
            kind, what = key[0], leaf(key)
            if kind == "premises" or isinstance(after if before is None else before, bool):
                if what in ("case", "table", "row"):
                    what = f"{what} {key[-2] if what != 'table' else ''}".strip()
                elif key[-2 if isinstance(key[-1], str) else -3] == "note":
                    what = golden_diff._clip(what, 90)
                out[kind][("+" if before is None else "-") + what] += 1
            else:
                show = [golden_diff._clip(str(x), 50) for x in (before, after)]
                where = what if kind == "coefficient" and len(key) > 5 else what.split(" ")[0]
                out[kind][f"{where}: {show[0]} -> {show[1]}"] += 1
        return out

    def verdict(self) -> str:
        found = [kind for kind, group in self.groups().items() if group]
        return found[0] if found else "rename" if self.renames else "none" if not self.shards else "report"

    def report(self, limit: int = 8) -> str:
        out = [f"VERDICT: {self.verdict()} ({len(self.shards)} shard(s) differ after {len(self.renames)} rename(s))"]
        out += [f"  rename: {old!r} -> {new!r}" for old, new in self.renames.items()]
        for kind, group in self.groups().items():
            if group:
                out.append(f"  {kind}: {sum(group.values())} place(s), {len(group)} distinct")
                out += [f"    x{count:<5} {move}" for move, count in group.most_common(limit)]
                if len(group) > limit:
                    out.append(f"    ... {len(group) - limit} more")
        return "\n".join(out)


def between(base: str | None, head: str | None) -> Change:
    return Change(golden_diff.read_shards(base), golden_diff.read_shards(head))


def history(since: str) -> int:
    log = golden_diff._git("log", f"--since={since}", "--format=%h %ad %s", "--date=short", "--",
                           golden_diff.SHARDS.as_posix()).splitlines()
    tally, lines = Counter(), Counter()
    for entry in log:
        sha = entry.split(" ", 1)[0]
        change = between(f"{sha}~1", sha)
        stat = golden_diff._git("diff", "--numstat", f"{sha}~1", sha, "--", golden_diff.SHARDS.as_posix()).splitlines()
        moved = sum(int(n) for row in stat for n in row.split("\t")[:2] if n != "-")
        verdict = change.verdict()
        shown = len(change.report(limit=10**9).splitlines())
        tally[verdict] += 1
        lines[verdict, "diff"] += moved
        lines[verdict, "shown"] += shown
        print(f"{verdict:12} {len(stat):>3} shards {moved:>6} diff lines -> {shown:>5} report lines  {entry[:110]}")
    for verdict in ORDER:
        if tally[verdict]:
            print(f"TOTAL {verdict:12} {tally[verdict]:>3} commits, {lines[verdict, 'diff']:>7} diff lines -> "
                  f"{lines[verdict, 'shown']:>6} report lines")
    return 0


def rename(old: str, new: str) -> int:
    touched = 0
    for path in sorted((REPO / golden_diff.SHARDS).glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        if (rewritten := renamed(text, {old: new})) != text:
            path.write_text(rewritten, encoding="utf-8", newline="\n")
            touched += 1
    print(f"renamed {old!r} -> {new!r} in {touched} shard(s)")
    return 0 if touched else 1


def atoms(change: Change) -> set[tuple]:
    """The change's moves with what each place holds afterwards."""
    return {(key, after) for key, (_, after) in change.moves.items()}


def covers(base: str, head: str | None, branches: list[str]) -> int:
    observed = atoms(between(base, head))
    declared = set()
    for branch in branches:
        fork = golden_diff._git("merge-base", base, branch).strip()
        declared |= atoms(between(fork, branch))
    loose = sorted(observed - declared, key=str)
    print(f"{len(observed)} move(s) on the combined tree, {len(observed) - len(loose)} declared by a branch")
    for move in loose[:40]:
        print(f"  undeclared: {move}")
    return int(bool(loose))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    one = sub.add_parser("classify")
    one.add_argument("--base", default="origin/master")
    one.add_argument("--head")
    sub.add_parser("history").add_argument("--since", default="2026-12-01")
    name = sub.add_parser("rename")
    name.add_argument("old")
    name.add_argument("new")
    cover = sub.add_parser("covers")
    cover.add_argument("--base", default="origin/master")
    cover.add_argument("--head")
    cover.add_argument("branches", nargs="+")
    args = ap.parse_args(argv)
    try:
        if args.command == "classify":
            change = between(args.base, args.head)
            print(change.report())
            return ORDER.index(change.verdict()) < ORDER.index("rename")
        if args.command == "history":
            return history(args.since)
        if args.command == "rename":
            return rename(args.old, args.new)
        return covers(args.base, args.head, args.branches)
    except subprocess.CalledProcessError as failed:
        sys.exit(f"golden_verdict: {failed.stderr.strip()}")


if __name__ == "__main__":
    sys.exit(main())
