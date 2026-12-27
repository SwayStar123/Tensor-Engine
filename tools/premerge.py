"""The pre-merge selection: the test units a change can affect, from the coverage map of a recent master. A change can
only break a test that executes code or reads data it changed (the tests are deterministic given the tree).

`select(map, change)` = ALWAYS ∪ COVERED ∪ TOUCHED, or the whole suite with the reason:

- ALWAYS: the core's smoke test (the `generated` currency checks run in the train's preflight), and the units that
  failed only under map mode (``unmapped``).
- TOUCHED: a changed test file runs whole.
- COVERED: units whose recorded dependencies (`tests/map_mode.py`: files executed by the unit or by a wider fixture it
  uses, files and directories read by it or its Python children) reach the change:
  - a Python change: the units that executed a module reading a name it rebinds (`changed_names`, `Index.readers`);
  - a data file: the units that read it; one read outside any unit counts as a change of its reader's whole module;
  - an added file: also the units that listed its directory; a `formal/` path: the units running the core's library
    or Lean; any change: every unit with a forked process (``*``: its child's reads and lines are lost).
- FULL: a path deciding how tests run or are recorded (`FULL`), a deleted module, a read outside any unit by no
  repository module, no map within `MAX_CHURN` commits of the base.

Soundness of the name rule. A changed line inside a function body that did not run at import changes behaviour only
when the function runs, so only units that executed the file can see it. Any other changed top-level statement is
classified (`Index.binds`): if all it does at import is bind names in its module (pure decorators, defaults, bases and
values, `PURE_CALLS` only; no base whose subclassing runs code; an import only of modules already loaded or that only
bind names), the change reaches the rest of the program only through those names' values. Code reads them by
executing the module itself, or from another module through a static reference (a from-import, an attribute ``.name``,
an identifier string) or a computed read of a module namespace (``getattr(module, x)``, ``vars``, ``sys.modules``:
such a module reads every name). A module copying one into its own top-level binding rebinds that name too (followed
transitively); an instance of a changed class reaches code only through something that referenced the class. So a unit
that executed none of those modules cannot see the change. Anything else falls back to the units executing a module in
the importer closure. Assumed: callees named in `PURE_CALLS` and decorators in `PURE_DECORATORS` have no other effect;
names reached only through strings built at run time (not identifier literals) on module objects are not used;
third-party imports do not change repository state.

The map is relative to its own commit: the change is the diff from the map's commit to the train tree (master's own
drift included). Maps live outside the source tree, ``~/train/maps/<sha>.json.gz`` (``TRAIN_HOME``), written by the
post-merge full run (`python tools/premerge.py map RECORDS SHA`); `replay` measures the selection over master's
commits."""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import re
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
ALWAYS = ("tests/test_core.py",)       # the core's smoke test is the whole file (one unit)
# paths deciding how every test runs or is recorded: a change to one runs the whole suite
FULL = re.compile(r"(^|/)conftest\.py$|^pyproject\.toml$|^setup\.cfg$|^pytest\.ini$|(^|/)requirements[^/]*\.txt$"
                  r"|(^|/)sitecustomize\.py$|^tests/(schedule|map_mode|verdicts|read_stamp|disk_cache|derive_cache"
                  r"|cached|child_process)\.py$|^tools/(premerge|train|verdict|build_core)\.py$|^setup\.py$"
                  r"|^formal/lean-toolchain$")
FORKED = "*"        # a unit's dependency marking a node that forked: its children's lines are not recorded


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

def build(records: Path, sha: str, unmapped: set[str] = frozenset()) -> dict:
    """The map from the `tests.map_mode` records of a run: per unit its dependencies (with those of the wider fixtures
    it uses), per file the lines run outside any unit, per data file the modules that read it outside any unit;
    ``unmapped``: units that failed under map mode alone (their record is not their normal run's), always selected."""
    units: dict[str, set[str]] = defaultdict(set)
    fixtures: dict[str, set[str]] = defaultdict(set)
    users: dict[str, set[str]] = defaultdict(set)
    import_lines: dict[str, set[int]] = defaultdict(set)
    import_reads: dict[str, set[str]] = defaultdict(set)
    for record in sorted(records.glob("*.json")):
        data = json.loads(record.read_text(encoding="utf-8"))
        for table, rows in ((units, data["units"]), (fixtures, data["fixtures"]), (users, data["users"]),
                            (import_lines, data["import_lines"])):
            for key, values in rows.items():
                table[key].update(values)
        for module, files in data["import_reads"].items():
            for path in files:
                import_reads[path].add(module)
    for fixture, using in users.items():
        for unit in using:
            units[unit] |= fixtures[fixture]
    return {"sha": sha, "unmapped": sorted(unmapped),
            "units": {unit: sorted(files) for unit, files in units.items() if unit not in unmapped},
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


# the static index: imports, name references, bindings

# calls taken to have no effect beyond their value (builtins, constructors, reads; matched by the callee's last name)
PURE_CALLS = frozenset("""
    frozenset set tuple list dict str int float bool bytes complex range len sorted reversed enumerate zip map filter
    min max sum abs round any all isinstance issubclass hasattr getattr type object repr hash iter super Fraction Path
    PurePosixPath compile namedtuple NamedTuple TypedDict TypeVar ParamSpec cast field defaultdict OrderedDict Counter
    deque partial StashKey get keys values items copy format join split rsplit replace strip lower upper startswith
    endswith read_text read_bytes loads resolve with_name with_suffix relative_to escape Enum IntEnum frozen
    """.split())
# decorators taken to bind what they decorate and nothing else
PURE_DECORATORS = frozenset("""
    cache lru_cache cached_property property staticmethod classmethod dataclass wraps total_ordering contextmanager
    abstractmethod overload final unique setter getter deleter runtime_checkable singledispatch
    """.split())
PURE_METACLASSES = frozenset({"ABCMeta", "EnumMeta", "type"})
DYNAMIC = frozenset({"getattr", "hasattr", "setattr", "delattr", "vars"})


def callee(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    return target.attr if isinstance(target, ast.Attribute) else target.id if isinstance(target, ast.Name) else ""


def evaluated(node: ast.AST):
    """The nodes of ``node`` evaluated where it stands (not inside a function body or a lambda)."""
    yield node
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        parts = [*node.decorator_list, *node.args.defaults, *filter(None, node.args.kw_defaults),
                 *(a.annotation for a in (*node.args.args, *node.args.kwonlyargs, *node.args.posonlyargs)
                   if a.annotation), *filter(None, [node.returns])]
    elif isinstance(node, ast.Lambda):
        parts = [*node.args.defaults, *filter(None, node.args.kw_defaults)]
    else:
        parts = list(ast.iter_child_nodes(node))
    for part in parts:
        yield from evaluated(part)


def pure(node: ast.AST) -> bool:
    """Whether evaluating ``node`` where it stands calls only `PURE_CALLS` (a decorator's own call aside)."""
    return all(callee(n) in PURE_CALLS | PURE_DECORATORS for n in evaluated(node) if isinstance(n, ast.Call))


def computed(node: ast.AST) -> bool:
    """Whether ``node`` reads a namespace by a computed name where it stands."""
    return any(isinstance(n, ast.Call) and callee(n) in DYNAMIC | {"globals", "import_module", "__import__"} and
               not (len(n.args) > 1 and isinstance(n.args[1], ast.Constant)) or
               isinstance(n, ast.Attribute) and (n.attr == "__dict__" or sys_modules(n)) for n in evaluated(node))


def sys_modules(node: ast.Attribute) -> bool:
    return node.attr == "modules" and isinstance(node.value, ast.Name) and node.value.id == "sys"


def referenced(node: ast.AST) -> set[str]:
    """The identifiers ``node`` reads where it stands: names, attributes, identifier strings (``getattr(m, "x")``)."""
    found = set()
    for n in evaluated(node):
        if isinstance(n, ast.Name):
            found.add(n.id)
        elif isinstance(n, ast.Attribute):
            found.add(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier():
            found.add(n.value)
        elif isinstance(n, ast.alias):
            found.add(n.name.rsplit(".", 1)[-1])
    return found


@dataclass
class Module:
    importers: dict[str, bool] = field(default_factory=dict)    # who imports it: {importer: by a from-import}
    imports: set[str] = field(default_factory=set)              # the repository modules it imports
    refs: set[str] = field(default_factory=set)                 # identifiers its source references anywhere
    stars: set[str] = field(default_factory=set)                # the modules it star-imports
    dynamic: bool = False       # reads a module's namespace by a computed name (`sys.modules`, getattr on a module...)
    tops: list = field(default_factory=list)                    # its top-level statements
    top_refs: list = field(default_factory=list)                # what each reads where it stands (`referenced`)
    owned: set[str] = field(default_factory=set)                # the names its top-level statements bind
    at_import: set[str] = field(default_factory=set)            # the modules its top-level imports load


class Index:
    """The repository's modules, parsed once."""

    def __init__(self, tree: Path):
        self.tree = tree
        self.files = {p.relative_to(tree).as_posix() for top in SOURCES for p in (tree / top).rglob("*.py")}
        self.modules: dict[str, Module] = defaultdict(Module)
        parsed = {}
        for top in SOURCES:
            for path in (tree / top).rglob("*.py"):
                try:
                    parsed[path.relative_to(tree).as_posix()] = ast.parse(path.read_bytes())
                except (SyntaxError, ValueError):
                    continue
        for name, module in parsed.items():
            self.read(name, module)
        self.registering = self.registries(parsed.values())
        self.quiet_memo: dict[str, bool] = {}

    def module_file(self, dotted: str) -> str | None:
        base = dotted.replace(".", "/")
        return next((name for name in (f"{base}.py", f"{base}/__init__.py") if name in self.files), None)

    def resolve(self, dotted: str, package: str) -> list[str]:
        parts = dotted.split(".")
        found = [self.module_file(".".join(parts[:k])) for k in range(1, len(parts) + 1)]
        if len(parts) == 1 and found == [None]:     # a script's sibling (tools/*.py)
            found = [self.module_file(f"{package}.{dotted}")]
        return list(filter(None, found))

    def read(self, name: str, parsed: ast.Module) -> None:
        me = self.modules[name]
        me.tops = parsed.body
        me.top_refs = [referenced(top) | ({"*"} if computed(top) else set()) for top in parsed.body]
        me.owned = {bound for top in parsed.body for bound in self.bound(top)}
        package = name.rsplit("/", 1)[0].replace("/", ".")
        me.at_import = {m for top in parsed.body if isinstance(top, (ast.Import, ast.ImportFrom))
                        for m in self.imported(top, package)}
        aliases = set()     # names this module binds to modules
        if name.endswith("/__init__.py") and any(isinstance(n, ast.FunctionDef) and n.name == "__getattr__"
                                                 for n in parsed.body):     # lazy exports: any submodule
            for sub in (self.tree / name).parent.rglob("*.py"):
                if (other := sub.relative_to(self.tree).as_posix()) != name:
                    self.modules[other].importers[name] = True
                    me.imports.add(other)
        for node in ast.walk(parsed):
            if isinstance(node, ast.Import):
                targets = [(alias.name, False) for alias in node.names]
                aliases |= {alias.asname or alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                stem = node.module or ""
                if node.level:
                    parts = package.split(".")
                    stem = ".".join(parts[:len(parts) - node.level + 1] + ([stem] if stem else []))
                targets = [(f"{stem}.{alias.name}", True) for alias in node.names if alias.name != "*"]
                targets.append((stem, True))
                if any(alias.name == "*" for alias in node.names):
                    me.stars |= set(self.resolve(stem, package))
                aliases |= {alias.asname or alias.name for alias in node.names
                            if self.module_file(f"{stem}.{alias.name}")}
            else:
                if isinstance(node, ast.Attribute):
                    me.refs.add(node.attr)
                    me.dynamic |= node.attr == "import_module" or sys_modules(node)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.isidentifier():
                    me.refs.add(node.value)
                elif isinstance(node, ast.Name) and node.id in ("__import__", "import_module"):
                    me.dynamic = True
                continue
            me.refs |= {alias.name.rsplit(".", 1)[-1] for alias in node.names}
            for dotted, binding in targets:
                for imported in self.resolve(dotted, package):
                    if imported != name:
                        importer = self.modules[imported].importers
                        importer[name] = importer.get(name, False) or binding
                        me.imports.add(imported)
        for node in ast.walk(parsed):       # computed-name access to a module bound here
            if isinstance(node, ast.Call) and callee(node) in DYNAMIC and node.args and \
                    isinstance(node.args[0], ast.Name) and node.args[0].id in aliases and \
                    not (len(node.args) > 1 and isinstance(node.args[1], ast.Constant)) or \
                    isinstance(node, ast.Attribute) and node.attr == "__dict__" and \
                    isinstance(node.value, ast.Name) and node.value.id in aliases:
                me.dynamic = True

    @staticmethod
    def registries(trees) -> set[str]:
        """The classes whose subclassing runs code (``__init_subclass__``, a metaclass), and their subclasses, by
        name."""
        classes = [n for tree in trees for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        found = {c.name for c in classes
                 if any(isinstance(b, ast.FunctionDef) and b.name == "__init_subclass__" for b in c.body)
                 or any(k.arg == "metaclass" and callee(k.value) not in PURE_METACLASSES for k in c.keywords)}
        grown = True
        while grown:
            more = {c.name for c in classes if any(callee(b) in found for b in c.bases)} - found
            found |= more
            grown = bool(more)
        return found

    def closure(self, start: set[str]) -> set[str]:
        """``start`` and its importers, transitively (any import can copy a module-level value)."""
        seen, queue = set(start), list(start)
        while queue:
            for importer in self.modules[queue.pop()].importers:
                if importer not in seen:
                    seen.add(importer)
                    queue.append(importer)
        return seen

    def loaded(self, start: set[str]) -> set[str]:
        """What importing ``start`` imports, transitively."""
        seen, queue = set(start), list(start)
        while queue:
            for imported in self.modules[queue.pop()].imports:
                if imported not in seen:
                    seen.add(imported)
                    queue.append(imported)
        return seen

    def imported(self, node: ast.Import | ast.ImportFrom, package: str) -> set[str]:
        """The repository modules an import statement loads."""
        if isinstance(node, ast.Import):
            return {m for alias in node.names for m in self.resolve(alias.name, package)}
        stem = node.module or ""
        if node.level:
            parts = package.split(".")
            stem = ".".join(parts[:len(parts) - node.level + 1] + ([stem] if stem else []))
        found = set(self.resolve(stem, package))
        for alias in node.names:
            if submodule := self.module_file(f"{stem}.{alias.name}"):
                found.add(submodule)
        return found

    def quiet(self, name: str) -> bool:
        """Whether importing ``name`` only binds its own names (each top-level statement `binds`), so loading it, or
        not, changes nothing else."""
        if name not in self.quiet_memo:
            self.quiet_memo[name] = True        # (an import cycle adds nothing of its own)
            module = self.modules[name]
            kept = self.loaded(module.at_import)
            self.quiet_memo[name] = all(self.binds(top, name, module.owned, kept) is not None for top in module.tops)
        return self.quiet_memo[name]

    def binds(self, node: ast.stmt, name: str, owned: set[str], kept: set[str]) -> set[str] | None:
        """The names a top-level statement of ``name`` binds, when binding them is all it does at import (``owned``:
        the module's top-level names; ``kept``: what its unchanged imports load); else None."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not all(callee(d) in PURE_DECORATORS and pure(d) for d in node.decorator_list):
                return None
            if isinstance(node, ast.ClassDef):
                if any(callee(b) in self.registering for b in node.bases) or not all(map(pure, node.bases)) or \
                        any(k.arg == "metaclass" and callee(k.value) not in PURE_METACLASSES for k in node.keywords):
                    return None
                for part in node.body:
                    if self.binds(part, name, owned | {node.name}, kept) is None:
                        return None
            elif not pure(node):
                return None
            return {node.name}
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if node.value is not None and not pure(node.value):
                return None
            found = set()
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if (names := self.targets(target, owned)) is None:
                    return None
                found |= names
            return found
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
                return None
            package = name.rsplit("/", 1)[0].replace("/", ".")
            if not all(m in kept or self.quiet(m) for m in self.imported(node, package)):
                return None     # it changes what is loaded, and so what runs at import
            return {alias.asname or alias.name.split(".")[0] for alias in node.names}
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return {"__doc__"}
        if isinstance(node, ast.Pass):
            return set()
        if isinstance(node, ast.Delete):
            return self.targets(ast.Tuple(elts=node.targets), owned)
        if isinstance(node, ast.If) and (callee(node.test) == "TYPE_CHECKING" or (
                isinstance(node.test, ast.Compare) and "__main__" in referenced(node.test))):
            return set()        # runs never at import
        return None

    def targets(self, target: ast.expr, owned: set[str]) -> set[str] | None:
        if isinstance(target, ast.Name):
            return {target.id}
        if isinstance(target, (ast.Tuple, ast.List)):
            found = set()
            for element in target.elts:
                if (names := self.targets(element, owned)) is None:
                    return None
                found |= names
            return found
        if isinstance(target, ast.Starred):
            return self.targets(target.value, owned)
        root = target
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        if isinstance(root, ast.Name) and root.id in owned:
            return {root.id}        # mutates a value this module binds
        return None

    def readers(self, path: str, names: set[str]) -> set[str] | None:
        """The modules whose behaviour can read ``names`` bound in ``path``: ``path``, the modules referencing one (or
        star-importing a reader, or reading module namespaces by computed names), and those deriving their own
        module-level values from one, transitively; None when a derivation does more than bind."""
        if not names:
            return {path}
        names, reached, grown = set(names), {path}, True
        while grown:
            grown = False
            for name, module in self.modules.items():
                star = bool(module.stars & reached)
                if name != path and not (module.refs & names or module.dynamic or star):
                    continue
                if name not in reached:
                    reached.add(name)
                    grown = True
                kept = None
                for top, refs in zip(module.tops, module.top_refs):
                    if refs & names or star or module.dynamic and "*" in refs:
                        kept = kept if kept is not None else self.loaded(module.at_import)
                        derived = self.binds(top, name, module.owned, kept)
                        if derived is None:
                            return None
                        if derived - names:
                            names |= derived
                            grown = True
        return reached

    @staticmethod
    def bound(node: ast.stmt) -> set[str]:
        """The names a top-level statement can bind."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return {node.name}
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return {alias.asname or alias.name.split(".")[0] for alias in node.names}
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def module_file(tree: Path, dotted: str) -> str | None:
    base = dotted.replace(".", "/")
    for name in (f"{base}.py", f"{base}/__init__.py"):
        if (tree / name).is_file():
            return name
    return None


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


def changed_names(repo: Path, old: str, new: str, path: str, ran_at_import: set[int], index: Index) -> set[str] | None:
    """The names whose values a change of ``path`` can alter at import: those bound by each changed top-level
    statement (old or new side) outside a function body that did not run at import; None when one of them does more
    than bind (`Index.binds`)."""
    sides = []
    for commit in (old, new):
        shown = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo, text=True, capture_output=True)
        source = shown.stdout if shown.returncode == 0 else ""
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            return None
        sides.append((source.splitlines(), tree, scopes(source)[0]))
    package = path.rsplit("/", 1)[0].replace("/", ".")
    names: set[str] = set()
    changed: list[tuple[int, set[int]]] = []
    for a, b, c, d in hunks(repo, old, new, path):
        changed += [(0, set(range(a, a + b)) if b else set()), (1, set(range(c, c + d)) if d else set())]
    touched: dict[int, set[ast.stmt]] = {0: set(), 1: set()}
    for side, lines in changed:
        source, tree, functions = sides[side]
        for line in lines:
            text = source[line - 1].strip() if 0 < line <= len(source) else ""
            if not text or text.startswith("#"):
                continue
            inner = [f for f in functions if f[2] <= line <= f[3]]      # inside a function body
            ran = [f for f in sides[0][2] if f[0] in {g[0] for g in inner}
                   and ran_at_import & set(range(f[2], f[3] + 1))]
            if ran:
                return None     # a function that ran at import: whatever it computed there may change
            if inner:
                continue        # runs when called: the units that executed the file
            holder = next((top for top in tree.body if top_start(top) <= line <= top.end_lineno), None)
            if holder is None:
                return None
            touched[side].add(holder)
    for side, statements in touched.items():
        tree = sides[side][1]
        kept = index.loaded({m for top in sides[1][1].body if isinstance(top, (ast.Import, ast.ImportFrom))
                             and top not in touched[1] for m in index.imported(top, package)})
        owned = {bound for top in tree.body for bound in index.bound(top)}
        for statement in statements:
            if (bound := index.binds(statement, path, owned, kept)) is None:
                return None
            names |= bound
    return names


def top_start(node: ast.stmt) -> int:
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])


# selection

def lean_runners(tree: Path) -> set[str]:
    """The repository modules that start `lake` or `lean` (their units build or run Lean)."""
    return {module.relative_to(tree).as_posix() for top in SOURCES for module in (tree / top).rglob("*.py")
            if re.search(r"[\"'/](lake|lean)[\"']", module.read_text(encoding="utf-8", errors="replace"))}


def select(repo: Path, data: dict | None, head: str, why_none: str = "") -> Selection:
    """The units to run on ``head`` (a commit of ``repo``, checked out) from the map ``data``."""
    chosen = Selection()
    if data is None:
        chosen.full = why_none or "no coverage map"
        return chosen
    old = data["sha"]
    status = [line.split("\t") for line in git(repo, "diff", "--name-status", "--no-renames", old, head).splitlines()]
    tree = Path(git(repo, "rev-parse", "--show-toplevel").strip())
    if git(repo, "rev-parse", "HEAD").strip() != git(repo, "rev-parse", head).strip():
        raise RuntimeError(f"select reads the import graph from the checkout: check {head[:10]} out first")
    for unit in ALWAYS:
        chosen.add(unit, "always")
    for unit in data.get("unmapped", ()):
        if (tree / schedule.file_of(unit)).exists():
            chosen.add(unit, "failed only under map mode: no record of its normal run")
    units = data["units"]
    by_path: dict[str, set[str]] = defaultdict(set)
    for unit, deps in units.items():
        for dep in deps:
            by_path[dep].add(unit)
    mapped_files = {schedule.file_of(unit) for unit in units}
    suite = sorted(path.relative_to(tree).as_posix() for path in (tree / "tests").glob("test_*.py"))
    index = None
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
        if path.endswith(".py") and kind == "M" and not modules:
            index = index if index is not None else Index(tree)
            names = changed_names(repo, old, head, path, set(data["import_lines"].get(path, ())), index)
            readers = index.readers(path, names) if names is not None else None
            if readers is None:
                modules.add(path)
            else:
                reached = set().union(*(by_path.get(m, set()) for m in readers))
                reached |= {f for f in readers if re.fullmatch(r"tests/test_\w+\.py", f) and (tree / f).exists()}
        elif path.endswith(".py"):
            modules.add(path)
        if path.startswith("formal/"):     # Lean: what runs the core's library or a Lean build
            modules |= {"tensor_engine/core.py", *lean_runners(tree)}
        if modules:
            index = index if index is not None else Index(tree)
            modules = index.closure(modules)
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
    return chosen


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
            chosen = select(repo, {**data, "sha": f"{commit}~1"}, commit)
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
    make = commands.add_parser("map", help="build and store a map from a map-mode run's records")
    make.add_argument("records", type=Path)
    make.add_argument("sha")
    pick = commands.add_parser("select", help="print the selection of the checkout's HEAD as JSON")
    pick.add_argument("base")
    again = commands.add_parser("replay", help="replay the selection over master's last commits")
    again.add_argument("map", type=Path)
    again.add_argument("--count", type=int, default=30)
    again.add_argument("--repo", type=Path, default=ROOT, help="a clean checkout to replay in")
    args = parser.parse_args()
    if args.command == "map":
        print(store(build(args.records, args.sha)))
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
