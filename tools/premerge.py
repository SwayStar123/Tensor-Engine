"""The pre-merge selection: the test units a change can affect, from the coverage map of a recent master. A change can
only break a test that executes code or reads data it changed (the tests are deterministic given the tree).

`select(map, changed)` = ALWAYS ∪ COVERED ∪ TOUCHED, or the whole suite with the reason:

- ALWAYS: the derivation golden (`tests/test_behaviour_dump.py`), the `generated` currency checks (run by the train's
  preflight), `tests/test_plants.py` and the core's smoke test.
- TOUCHED: a changed test file runs whole.
- COVERED: units whose recorded dependencies (files executed in any phase of their tests, and in map mode files and
  directories read by them or their Python children) contain a changed path. A Python change confined to function
  bodies (lines none of which ran at import or collection) reaches the units that executed the file; any other
  Python change (module level, a class body, a decorator) reaches the units that executed or read a module in its
  import closure (its importers, through from-imports transitively). A data file read outside any test counts as a
  module-level change of its reader. An added file reaches the units that listed its directory; a `formal/` path the
  units running the core's library or Lean; any change every unit with a forked node (`FORKED`).
- FULL: a path that decides how tests run or are recorded (`FULL`), a deleted module, a read outside any test that no
  repository module made, no map,
  a map that is not an ancestor of the base, more than `MAX_CHURN` commits old, or not recorded in map mode
  (`tests/map_mode.py`: without it engine memos, run-shared caches and children hide dependencies).

The map is relative to its own commit: the change is the diff from the map's commit to the train tree (master's own
drift included). Maps live outside the source tree, ``~/train/maps/<sha>.json.gz`` (``TRAIN_HOME``), written by the
post-merge full run: `python tools/premerge.py map COVERAGE_DB SHA --root R [--reads DIR]`. `replay` measures the
selection over merged commits."""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests import schedule      # noqa: E402

HOME = Path(os.environ.get("TRAIN_HOME", Path.home() / "train"))
MAPS = HOME / "maps"
MAX_CHURN = 30      # commits from the map's commit to the base before the map counts as stale
SOURCES = ("tensor_engine", "tests", "tools", "experiments")
ALWAYS_FILES = ("tests/test_behaviour_dump.py", "tests/test_plants.py")
ALWAYS_NODES = ("tests/test_core.py",)       # the core's smoke test is the whole file (one unit)
# paths deciding how every test runs or is recorded: a change to one runs the whole suite
FULL = re.compile(r"(^|/)conftest\.py$|^pyproject\.toml$|^setup\.cfg$|^pytest\.ini$|(^|/)requirements[^/]*\.txt$"
                  r"|(^|/)sitecustomize\.py$|^tests/(schedule|map_mode|verdicts|read_stamp|disk_cache|derive_cache"
                  r"|cached|child_process)\.py$|^tools/(premerge|train|verdict|build_core)\.py$|^setup\.py$"
                  r"|^formal/lean-toolchain$")
FORKED = "*"        # a unit's dependency marking a node that forked: its children's lines are not recorded
SPAWNS = re.compile(r"\bsubprocess\b|child_process|Popen|sys\.executable|os\.system|multiprocessing|ProcessPool")


@dataclass
class Selection:
    full: str | None = None                 # why the whole suite runs
    files: set[str] = field(default_factory=set)        # test files run whole
    units: set[str] = field(default_factory=set)        # units of `PER_TEST` / `BY_FIRST_PARAMETER` files
    why: dict[str, str] = field(default_factory=dict)   # selected file or unit: the path that selected it

    def add(self, unit: str, why: str) -> None:
        if schedule.file_of(unit) not in schedule.PER_TEST:
            unit = schedule.file_of(unit)       # (a `BY_FIRST_PARAMETER` unit is no node id: its file runs)
        target = self.files if "::" not in unit else self.units
        if unit not in target:
            target.add(unit)
            self.why[unit] = why

    def args(self) -> list[str]:
        """The pytest selection: whole files, then the units of the files not run whole."""
        return sorted(self.files) + sorted(u for u in self.units if schedule.file_of(u) not in self.files)


# the map

def build(coverage_db: Path, sha: str, root: Path, reads: Path | None = None) -> dict:
    """The map from a pytest-cov ``--cov-context=test`` database (contexts ``node|phase``) and, in map mode, the
    `tests.map_mode` records: per unit its dependencies, per file the lines run outside any test, and the data files
    read outside any test with their readers."""
    from coverage.numbits import numbits_to_nums
    prefix = str(root.resolve()) + os.sep
    db = sqlite3.connect(coverage_db)
    paths = {fid: path[len(prefix):].replace(os.sep, "/") for fid, path in db.execute("select id, path from file")
             if path.startswith(prefix)}
    contexts = dict(db.execute("select id, context from context"))
    units: dict[str, set[str]] = defaultdict(set)
    setup: dict[str, set[str]] = defaultdict(set)       # node: files executed in its setup or teardown
    import_lines: dict[str, set[int]] = defaultdict(set)
    for fid, cid, bits in db.execute("select file_id, context_id, numbits from line_bits"):
        if fid not in paths:
            continue
        context = contexts[cid]
        if not context:
            import_lines[paths[fid]].update(numbits_to_nums(bits))
            continue
        node, _, phase = context.rpartition("|")
        units[schedule.unit_of(node)].add(paths[fid])
        if phase != "run":
            setup[node].add(paths[fid])
    import_reads: dict[str, set[str]] = defaultdict(set)
    if reads is not None:
        users: dict[str, set[str]] = defaultdict(set)
        data_forked: dict[str, bool] = {}
        for record in sorted(reads.glob("*.json")):
            data = json.loads(record.read_text(encoding="utf-8"))
            for node, row in data["nodes"].items():
                units[schedule.unit_of(node)].update(row["run"], row["setup"])
                setup[node].update(row["setup"])
                if row["forked"]:
                    units[schedule.unit_of(node)].add(FORKED)
                    data_forked[node] = True
                for fixture in row["fixtures"]:
                    users[fixture].add(node)
            for module, files in data["imports"].items():
                for path in files:
                    import_reads[path].add(module)
        for nodes in users.values():        # a shared fixture's setup ran in one user's context: each user gets it
            shared = set().union(*(setup[node] for node in nodes))
            if any(data_forked.get(node) for node in nodes):
                shared.add(FORKED)
            for node in nodes:
                units[schedule.unit_of(node)] |= shared
    return {"sha": sha, "mode": "map" if reads is not None else "plain",
            "units": {unit: sorted(files) for unit, files in units.items()},
            "import_lines": {path: sorted(lines) for path, lines in import_lines.items()},
            "import_reads": {path: sorted(modules) for path, modules in import_reads.items()}}


def store(data: dict) -> Path:
    MAPS.mkdir(parents=True, exist_ok=True)
    path = MAPS / f"{data['sha']}.json.gz"
    temp = path.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(json.dumps(data).encode()))
    os.replace(temp, path)
    return path


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def latest(repo: Path, base: str) -> tuple[dict | None, str]:
    """The newest stored map on ``base``'s first-parent line within `MAX_CHURN` commits, or why there is none."""
    line = git(repo, "rev-list", "--first-parent", f"--max-count={MAX_CHURN + 1}", base).split()
    for sha in line:
        if (path := MAPS / f"{sha}.json.gz").exists():
            return json.loads(gzip.decompress(path.read_bytes())), ""
    return None, f"no coverage map within {MAX_CHURN} commits of {base[:10]} in {MAPS}"


# the import graph

def module_file(tree: Path, dotted: str) -> str | None:
    base = dotted.replace(".", "/")
    for name in (f"{base}.py", f"{base}/__init__.py"):
        if (tree / name).is_file():
            return name
    return None


def imports(tree: Path) -> dict[str, dict[str, bool]]:
    """Per repository module, the modules importing it: {importer: by a from-import}."""
    importers: dict[str, dict[str, bool]] = defaultdict(dict)
    for top in SOURCES:
        for path in (tree / top).rglob("*.py"):
            name = path.relative_to(tree).as_posix()
            try:
                parsed = ast.parse(path.read_bytes())
            except (SyntaxError, ValueError):
                continue
            package = name.rsplit("/", 1)[0].replace("/", ".")
            if name.endswith("/__init__.py") and any(isinstance(n, ast.FunctionDef) and n.name == "__getattr__"
                                                     for n in parsed.body):     # lazy exports: any submodule
                for sub in path.parent.rglob("*.py"):
                    if sub != path:
                        importers[sub.relative_to(tree).as_posix()][name] = True
            for node in ast.walk(parsed):
                if isinstance(node, ast.Import):
                    targets = [(alias.name, False) for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    stem = node.module or ""
                    if node.level:
                        parts = package.split(".")
                        stem = ".".join(parts[:len(parts) - node.level + 1] + ([stem] if stem else []))
                    targets = [(f"{stem}.{alias.name}", True) for alias in node.names] + [(stem, True)]
                else:
                    continue
                for dotted, binding in targets:
                    parts = dotted.split(".")
                    found = [module_file(tree, ".".join(parts[:k])) for k in range(1, len(parts) + 1)]
                    if len(parts) == 1 and found == [None]:     # a script's sibling (tools/*.py)
                        found = [module_file(tree, f"{package}.{dotted}")]
                    for imported in filter(None, found):
                        if imported != name:
                            importers[imported][name] = importers[imported].get(name, False) or binding
    return importers


def closure(importers: dict[str, dict[str, bool]], start: set[str]) -> set[str]:
    """``start`` and the modules whose module-level values can derive from its own: its importers, transitively
    (``import m; X = m.K`` copies as a from-import does). Imports by `importlib` strings are not seen."""
    seen, queue = set(start), list(start)
    while queue:
        for importer in importers.get(queue.pop(), {}):
            if importer not in seen:
                seen.add(importer)
                queue.append(importer)
    return seen


# classifying a Python change

def hunks(repo: Path, old: str, new: str, path: str) -> list[tuple[int, int, int, int]]:
    out = git(repo, "diff", "-U0", "--no-renames", old, new, "--", path)
    return [(int(a), int(b or 1), int(c), int(d or 1))
            for a, b, c, d in re.findall(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", out, re.M)]


def scopes(source: str) -> tuple[list[tuple[str, int, int, int, bool]], set[str]] | None:
    """Every function: (qualified name, first line, first body line, last line, decorated); the top-level names. None
    when it does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    found = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                if not isinstance(child, ast.ClassDef):
                    start = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                    found.append((name, start, child.body[0].lineno, child.end_lineno, bool(child.decorator_list)))
                visit(child, f"{name}.")
    visit(tree, "")
    tops = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    return found, tops


def body_only(repo: Path, old: str, new: str, path: str, ran_at_import: set[int]) -> bool:
    """Whether every changed line of ``path`` is inside the body of a function both sides define (or the signature of
    an undecorated one), none of whose old lines ran outside a test, or adds or drops a whole undecorated top-level
    function of a new name (a dropped one can leave from-importers that never ran it). Blank and comment lines are
    ignored."""
    sides = []
    for commit in (old, new):
        shown = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo, text=True, capture_output=True)
        source = shown.stdout if shown.returncode == 0 else ""
        parsed = scopes(source)
        if parsed is None:
            return False
        sides.append((source.splitlines(), *parsed))
    (old_lines, old_scopes, old_tops), (new_lines, new_scopes, new_tops) = sides
    old_names, new_names = {s[0] for s in old_scopes}, {s[0] for s in new_scopes}

    def inside(line, lines, found, other, tops_other, added):
        text = lines[line - 1].strip() if 0 < line <= len(lines) else ""
        if not text or text.startswith("#"):
            return True
        holders = [s for s in found if s[1] <= line <= s[3]]
        if not holders:
            return False
        name, start, body, end, decorated = max(holders, key=lambda s: s[1])
        if name in other:
            old_body = next(s for s in old_scopes if s[0] == name)
            if ran_at_import & set(range(old_body[2], old_body[3] + 1)):
                return False        # the function ran at import or collection: its values are module-level
            return line >= body or not decorated
        whole = holders[0]      # a whole new function: top-level, undecorated, a name the old side lacks
        return added and "." not in whole[0] and not whole[4] and whole[0] not in tops_other

    for a, b, c, d in hunks(repo, old, new, path):
        removed = range(a, a + b) if b else range(0)
        added = range(c, c + d) if d else range(0)
        if any(line in ran_at_import for line in removed):
            return False
        if not all(inside(line, old_lines, old_scopes, new_names, new_tops, False) for line in removed):
            return False
        if not all(inside(line, new_lines, new_scopes, old_names, old_tops, True) for line in added):
            return False
    return True


# selection

def readers(tree: Path, path: str) -> set[str]:
    """Plain mode (measurement): the repository modules naming ``path`` in their source."""
    names = {path}
    found = set()
    for top in SOURCES:
        for module in (tree / top).rglob("*.py"):
            text = module.read_text(encoding="utf-8", errors="replace")
            if any(name in text for name in names):
                found.add(module.relative_to(tree).as_posix())
    return found


def lean_runners(tree: Path) -> set[str]:
    """The repository modules that start `lake` or `lean` (their units build or run Lean)."""
    return {module.relative_to(tree).as_posix() for top in SOURCES for module in (tree / top).rglob("*.py")
            if re.search(r"[\"'/](lake|lean)[\"']", module.read_text(encoding="utf-8", errors="replace"))}


def select(repo: Path, data: dict | None, head: str, why_none: str = "", gate: bool = True) -> Selection:
    """The units to run on ``head`` (a commit of ``repo``) from the map ``data``; ``gate``: a plain map runs the whole
    suite (measurement passes False)."""
    chosen = Selection()
    if data is None:
        chosen.full = why_none or "no coverage map"
        return chosen
    if gate and data["mode"] != "map":
        chosen.full = f"the map of {data['sha'][:10]} was not recorded in map mode (tests/map_mode.py)"
        return chosen
    old = data["sha"]
    status = [line.split("\t") for line in git(repo, "diff", "--name-status", "--no-renames", old, head).splitlines()]
    tree = Path(git(repo, "rev-parse", "--show-toplevel").strip())
    if git(repo, "rev-parse", "HEAD").strip() != git(repo, "rev-parse", head).strip():
        raise RuntimeError(f"select reads the import graph from the checkout: check {head[:10]} out first")
    for unit in (*ALWAYS_FILES, *ALWAYS_NODES):
        chosen.add(unit, "always")
    units = data["units"]
    by_path: dict[str, set[str]] = defaultdict(set)
    for unit, deps in units.items():
        for dep in deps:
            by_path[dep].add(unit)
    mapped_files = {schedule.file_of(unit) for unit in units}
    suite = sorted(path.relative_to(tree).as_posix() for path in (tree / "tests").glob("test_*.py"))
    graph = None
    for kind, path in status:
        reached: set[str] = set()
        if FULL.search(path):
            chosen.full = f"{path} decides how every test runs or is recorded"
            return chosen
        is_test = re.fullmatch(r"tests/test_\w+\.py", path)
        if path.endswith(".py") and kind == "D" and not is_test:
            chosen.full = f"{path} is deleted: its importers are read from the new tree, which lacks it"
            return chosen
        if is_test and kind != "D":
            chosen.add(path, "changed test file")
        modules = set(data["import_reads"].get(path, ()))       # read outside any test: a change of its readers
        if "<none>" in modules:
            chosen.full = f"{path} was read outside any test by no repository module"
            return chosen
        if path.endswith(".py") and (kind != "M" or modules or
                                     not body_only(repo, old, head, path, set(data["import_lines"].get(path, ())))):
            modules.add(path)
        elif path.endswith(".py"):
            reached = set(by_path.get(path, ()))
        elif data["mode"] != "map":
            modules |= readers(tree, path)
            if not modules:
                chosen.full = f"{path}: nothing is known to read it"
                return chosen
        if path.startswith("formal/"):     # Lean: what runs the core's library or a Lean build
            modules |= {"tensor_engine/core.py", *lean_runners(tree)}
        if modules:
            graph = graph if graph is not None else imports(tree)
            modules = closure(graph, modules) if path.endswith(".py") or data["mode"] == "map" else modules
            reached |= set().union(*(by_path.get(m, set()) for m in modules))
            reached |= {f for f in modules if re.fullmatch(r"tests/test_\w+\.py", f) and (tree / f).exists()}
        reached |= by_path.get(path, set()) | by_path.get(FORKED, set())     # (a forked child's reads die with it)
        if kind == "A" and "/" in path:     # an added file: whoever listed its directory
            reached |= by_path.get(path.rsplit("/", 1)[0], set())
        for unit in reached:
            if (tree / schedule.file_of(unit)).exists():     # (a deleted test file runs nothing)
                chosen.add(unit, path)
    for test in sorted(set(suite) - mapped_files):     # a test file the map never saw runs whole
        chosen.add(test, "not in the map")
    if data["mode"] != "map":       # measurement only: children's code is unrecorded, so their static reach counts
        graph = graph if graph is not None else imports(tree)
        changed = {path for _, path in status}
        for test in suite:
            text = (tree / test).read_text(encoding="utf-8", errors="replace")
            if SPAWNS.search(text) and changed & closure_down(graph, tree, test, text):
                chosen.add(test, "spawns children reaching the change (plain map)")
    return chosen


def closure_down(importers, tree: Path, test: str, text: str) -> set[str]:
    """What a test file and the repository modules it names (dotted or by path) import, transitively."""
    imported = defaultdict(set)
    for module, users in importers.items():
        for user in users:
            imported[user].add(module)
    named = {f for f in re.findall(r"\b((?:tools|tests|tensor_engine|experiments)/[\w/]+\.py)", text)}
    named |= {f for d in re.findall(r"\b((?:tools|tests|tensor_engine|experiments)(?:\.\w+)+)", text)
              if (f := module_file(tree, d))}
    seen, queue = {test, *named}, [test, *named]
    while queue:
        for module in imported.get(queue.pop(), ()):
            if module not in seen:
                seen.add(module)
                queue.append(module)
    return seen


def seconds(chosen: Selection, times: dict) -> tuple[float, float]:
    """Reference worker-seconds of the selection and its largest unit (`schedule.weights`)."""
    if chosen.full:
        rows = [row[0] for row in times["seconds"].values()]
        return sum(rows), max(rows)
    picked = [u for u in times["seconds"] if schedule.file_of(u) in chosen.files or u in chosen.units]
    extra = chosen.units - set(times["seconds"]) - {u for u in chosen.units if schedule.file_of(u) in chosen.files}
    weight = schedule.weights(times, picked + sorted(extra))
    return sum(weight.values()), max(weight.values(), default=0.0)


def minutes(total: float, largest: float) -> float:
    """A lower bound of the -n 14 wall: the work spread evenly, or the largest unit."""
    return max(total / schedule.WORKERS, largest) / 60


def replay(repo: Path, data: dict, count: int) -> list[dict]:
    """The selection for each of the last ``count`` first-parent commits of master against ``data``, taken as the map
    of each commit's parent (the map's units and lines, re-keyed)."""
    times = schedule.read(schedule.FILE_TIMES)
    rows = []
    commits = git(repo, "rev-list", "--first-parent", f"--max-count={count}", "origin/master").split()
    start = git(repo, "rev-parse", "HEAD").strip()
    try:
        for commit in commits:
            git(repo, "checkout", "-q", "--detach", commit)
            chosen = select(repo, {**data, "sha": f"{commit}~1"}, commit, gate=False)
            total, largest = seconds(chosen, times)
            subject = git(repo, "log", "-1", "--format=%s", commit).strip()
            rows.append({"commit": commit[:10], "subject": subject[:60], "full": chosen.full,
                         "worker_seconds": round(total), "minutes": round(minutes(total, largest), 1)})
    finally:
        git(repo, "checkout", "-q", start)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("map", help="build and store a map from a coverage database")
    make.add_argument("coverage_db", type=Path)
    make.add_argument("sha")
    make.add_argument("--root", type=Path, required=True, help="the checkout the coverage ran in")
    make.add_argument("--reads", type=Path, help="the tests.map_mode records (map mode)")
    pick = commands.add_parser("select", help="print the selection of the checkout's HEAD as JSON")
    pick.add_argument("base")
    again = commands.add_parser("replay", help="replay the selection over master's last commits")
    again.add_argument("map", type=Path)
    again.add_argument("--count", type=int, default=30)
    again.add_argument("--repo", type=Path, default=ROOT, help="a clean checkout to replay in")
    args = parser.parse_args()
    if args.command == "map":
        print(store(build(args.coverage_db, args.sha, args.root, args.reads)))
    elif args.command == "select":
        data, why = latest(ROOT, args.base)
        chosen = select(ROOT, data, "HEAD", why)
        print(json.dumps({"full": chosen.full, "args": chosen.args(), "why": chosen.why}, indent=1))
    else:
        data = json.loads(gzip.decompress(args.map.read_bytes()) if args.map.suffix == ".gz" else args.map.read_text())
        for row in replay(args.repo, data, args.count):
            print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
