"""The pre-merge selection: the test units a change can affect, from the coverage map of a recent master. A change can
only break a test that executes code or reads data it changed (the tests are deterministic given the tree).

`select(map, change)` = ALWAYS ∪ COVERED ∪ TOUCHED, or the whole suite with the reason:

- ALWAYS: the core's smoke test (the `generated` currency checks run in the train's preflight), and the units that
  failed only under map mode or have no record (``unmapped``).
- TOUCHED: a changed test file runs whole.
- COVERED: units whose recorded dependencies (`tests/map_mode.py`: the code objects executed by the unit or by a wider
  fixture it uses, keyed ``file::co_qualname``; files read by it or its Python children, or holding an executed code
  object the map cannot key, as whole files) reach the change:
  - a changed function body (`changed_code`): the units that executed that function or code nested in it, or depend
    on its whole file;
  - any other Python change: the units that executed a module reading a name it rebinds (`changed_code`,
    `Index.readers`);
  - a data file: the units that read it; one read outside any unit counts as a change of its reader's whole module;
  - an added file: also the units that listed its directory; a `formal/` path: the units running Lean, and those
    running the core's library if the path is one it is built from (`core_inputs`); any change: every unit with a
    forked process (``*``: its child's reads and code are lost).
- FULL: a path deciding how tests run or are recorded (`FULL`), a deleted module, a read outside any unit by no
  repository module, no map of this `FORMAT` within `MAX_CHURN` commits of the base.

Soundness of the function rule. A line strictly inside a function body (after its decorators, signature and
docstring, which run where the def runs) belongs to that function's code object, which acts only when executed: a
unit that executed neither it nor code nested in it (keyed by ``co_qualname``, stable across line shifts) cannot see
the change. A code object on one side only is created by its changed def line (a change of the enclosing scope), else
the importer closure; one that ran at import may have computed module values: the importer closure. Assumed: a unit
reads code it did not execute only within its process or through a recorded read of the source: line numbers
(``warnings.warn_explicit`` locations, `observed` call sites, traceback text) and ``__code__`` (`frontend`'s
fingerprints) are compared within a run, never against stored data; code `torch.export` / Dynamo traces without
executing (`frontend`'s export fallback) is also executed by the unit's eager runs of the same model.

Soundness of the name rule. Any other changed top-level statement is classified (`Index.binds`): if all it does at
import is bind names in its module or mutate values it created (pure calls and decorators: `BUILTINS`, `CONSTRUCTORS`,
`METHODS`, `PURE_DECORATORS`; no base whose subclassing runs code; imports only of quiet modules), the change reaches
other code only through those names, read by executing the module or by a static or computed reference elsewhere
(`Index.readers`, transitively through copies); a function that ran at import and reads one falls back. Anything else
falls back to the units executing a module in the importer closure. Assumed: the pure callees have no other effect (a
method name is trusted on any receiver); module names are read only through import aliases, names assigned from them
or loops over them; third-party imports do not change repository state; map mode's per-unit reset leaves a unit
executing what it would run first on a worker (`tests/map_mode.py`).

The map is relative to its own commit: the change is the diff from the map's commit to the train tree (master's own
drift included). Maps live outside the source tree, ``~/train/maps/<sha>.json.gz`` (``TRAIN_HOME``), written by the
post-merge full run (`python tools/premerge.py map RECORDS SHA`); `replay` measures the selection over master's
commits."""
from __future__ import annotations

import argparse
import ast
import bisect
import functools
import gzip
import importlib.util
import itertools
import json
import operator
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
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
FORKED = "*"        # a unit's dependency marking a node that forked: its children's code is not recorded
FORMAT = 2          # the map's layout: dependencies ``file`` (whole) or ``file::co_qualname`` (a code object)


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

def build(records: Path, sha: str, unmapped: set[str] = frozenset(), finished: set[str] = frozenset()) -> dict:
    """The map from the `tests.map_mode` records of a run (`shared` within each worker process): per unit its
    dependencies, the code run outside any unit, per data file the modules that read it outside any unit; ``unmapped``,
    always selected: units that failed under map mode alone (their record is not their normal run's) and those of
    ``finished`` (the run's units) without a record (their worker died; a record's last line may be cut short)."""
    units: dict[str, set[str]] = defaultdict(set)
    import_code: set[str] = set()
    import_reads: dict[str, set[str]] = defaultdict(set)
    for record in sorted(records.glob("*.jsonl")):
        buckets = []
        for text in record.read_text(encoding="utf-8").splitlines():
            try:
                line = json.loads(text)
            except json.JSONDecodeError:
                continue
            import_code.update(line.get("import_code", ()))
            for module, path in line.get("import_reads", ()):
                import_reads[path].add(module)
            if "unit" in line or "fixture" in line or "fill" in line:
                buckets.append(line)
        for unit, deps in shared(buckets).items():
            units[unit] |= deps
    unmapped = set(unmapped) | set(finished) - units.keys()
    return {"format": FORMAT, "sha": sha, "unmapped": sorted(unmapped),
            "units": {unit: sorted(files) for unit, files in units.items() if unit not in unmapped},
            "import_code": sorted(import_code),
            "import_reads": {path: sorted(modules) for path, modules in import_reads.items()}}


def shared(buckets: list[dict]) -> dict[str, set[str]]:
    """Each unit's dependencies from one worker process's records (units, fixtures and fills, in closing order), with
    those of: each setup of a wider fixture it used, the other users of a fixture holding state (one may compute lazily
    what another reads), and, for each cache it (or one of those) hit, that cache's fills and, if a fill's value can
    hold state (a memo on it), every unit or fixture that touched the cache; only those that opened before it closed
    (what it read was there earlier), transitively."""
    keys: dict[str, int] = {}
    deps = [functools.reduce(operator.or_, (1 << keys.setdefault(k, len(keys)) for k in b["deps"]), 0) for b in buckets]
    sources: list[list[int]] = [[] for _ in buckets]
    setups: dict[str, list[int]] = defaultdict(list)
    for n, b in enumerate(buckets):
        if "fixture" in b:
            setups[b["fixture"]].append(n)
    for n, b in enumerate(buckets):
        for setup in (m for f in b.get("fixtures", ()) for m in setups[f] if buckets[m]["span"][0] < b["span"][1]):
            sources[n].append(setup)
            if buckets[setup]["carrier"]:
                sources[setup].append(n)        # its users' own, to each user through the fixture
    stateful = {b["fill"] for b in buckets if "fill" in b and not b["inert"]}
    shares: dict[int, list[int]] = defaultdict(list)    # a cache: its fills, and its touchers if stateful (by opening)
    for n in sorted(range(len(buckets)), key=lambda n: buckets[n]["span"][0]):
        b = buckets[n]
        for cache in [b["fill"]] if "fill" in b else stateful & set(b["hits"]):
            shares[cache].append(n)
    opened = {cache: [buckets[n]["span"][0] for n in found] for cache, found in shares.items()}
    grown = True
    while grown:
        grown = False
        before = {cache: list(itertools.accumulate((deps[n] for n in found), operator.or_))
                  for cache, found in shares.items()}     # a cache: what its first k sharers depend on
        for n, b in enumerate(buckets):
            reached = [before[cache][k - 1] for cache in b["hits"] if cache in shares
                       and (k := bisect.bisect_left(opened[cache], b["span"][1]))]
            merged = functools.reduce(operator.or_, [deps[m] for m in sources[n]] + reached, deps[n])
            if merged != deps[n]:
                deps[n], grown = merged, True
    names = list(keys)
    return {b["unit"]: {names[k] for k, bit in enumerate(reversed(bin(deps[n]))) if bit == "1"}
            for n, b in enumerate(buckets) if "unit" in b}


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
    """The newest stored map of this `FORMAT` on ``base``'s first-parent line within `MAX_CHURN` commits, or why there
    is none."""
    line = git(repo, "rev-list", "--first-parent", f"--max-count={MAX_CHURN + 1}", base).split()
    for sha in line:
        if (path := MAPS / f"{sha}.json.gz").exists() and \
                (data := json.loads(gzip.decompress(path.read_bytes()))).get("format") == FORMAT:
            return data, ""
    return None, f"no coverage map of format {FORMAT} within {MAX_CHURN} commits of {base[:10]} in {MAPS}"


def dependency(entry: str) -> tuple[str, str | None]:
    """A recorded dependency: (its file, the ``co_qualname`` of a code object it executed there, or None: the whole
    file)."""
    path, _, qualname = entry.partition("::")
    return path, qualname or None


# the static index: imports, name references, bindings

# calls taken to have no effect beyond their value: builtins (called by their bare name), constructors (by name or
# attribute) and methods (as attributes)
BUILTINS = frozenset("""
    frozenset set tuple list dict str int float bool bytes complex range len sorted reversed enumerate zip map filter
    min max sum abs round any all isinstance issubclass hasattr getattr vars callable type object repr hash iter super
    """.split())
CONSTRUCTORS = frozenset("""
    Fraction Path PurePosixPath compile namedtuple NamedTuple TypedDict TypeVar ParamSpec cast field defaultdict
    OrderedDict Counter deque partial StashKey Enum IntEnum escape ContextVar
    """.split())
METHODS = frozenset("""
    get keys values items copy format join split rsplit replace strip lower upper startswith endswith read_text
    read_bytes loads resolve with_name with_suffix relative_to
    """.split())
# the pure calls that call a function they are given: it must be a lambda or a pure callee (``field`` only stores
# its ``default_factory`` for the constructor, an impure call)
HIGHER_ORDER = {"map": [0], "filter": [0], "partial": [0], "defaultdict": [0], "sorted": [], "min": [], "max": []}
# decorators taken to bind what they decorate and nothing else
PURE_DECORATORS = frozenset("""
    cache lru_cache cached_property property staticmethod classmethod dataclass wraps total_ordering contextmanager
    abstractmethod overload final unique setter getter deleter runtime_checkable singledispatch
    """.split())
PURE_METACLASSES = frozenset({"ABCMeta", "EnumMeta", "type"})


def callee(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    return target.attr if isinstance(target, ast.Attribute) else target.id if isinstance(target, ast.Name) else ""


def evaluated(node: ast.AST, lazy: bool = False):
    """The nodes of ``node`` evaluated where it stands: not inside a function body (a lambda's body counts: a lambda
    in a top-level expression may run there), nor an annotation when ``lazy`` (``from __future__ import
    annotations``)."""
    yield node
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        arguments = [*node.args.posonlyargs, *node.args.args, *filter(None, [node.args.vararg]), *node.args.kwonlyargs,
                     *filter(None, [node.args.kwarg])]
        parts = [*node.decorator_list, *node.args.defaults, *filter(None, node.args.kw_defaults)]
        parts += [] if lazy else [*(a.annotation for a in arguments if a.annotation), *filter(None, [node.returns])]
    else:
        parts = [part for part in ast.iter_child_nodes(node)
                 if not (lazy and isinstance(node, ast.AnnAssign) and part is node.annotation)]
    for part in parts:
        yield from evaluated(part, lazy)


def pure_callee(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id in BUILTINS | CONSTRUCTORS | PURE_DECORATORS
    return isinstance(node, ast.Attribute) and node.attr in CONSTRUCTORS | METHODS | PURE_DECORATORS


def pure(node: ast.AST) -> bool:
    """Whether evaluating ``node`` where it stands makes only pure calls, handing a higher-order one only lambdas and
    pure callees."""
    for n in evaluated(node):
        if isinstance(n, ast.Call):
            if not pure_callee(n.func):
                return False
            given = [n.args[k] for k in HIGHER_ORDER.get(callee(n), ()) if k < len(n.args)]
            given += [k.value for k in n.keywords
                      if k.arg == "key" or k.arg == "default_factory" and callee(n) != "field"]
            if not all(isinstance(g, ast.Lambda) or pure_callee(g) for g in given):
                return False
    return True


def computed(node: ast.AST, modules: set[str]) -> bool:
    """Whether ``node`` reads the namespace of one of ``modules`` (or ``sys.modules``) by a computed name where it
    stands."""
    return any(dynamic_call(n, modules) or isinstance(n, ast.Attribute) and (
        n.attr == "__dict__" and root_name(n.value) in modules or sys_modules(n)) for n in evaluated(node))


def dynamic_call(node: ast.AST, modules: set[str] | None = None) -> bool:
    """A call reading attributes by computed names: ``getattr``/``hasattr``/... with a computed name or
    ``vars``/``dir``/``getmembers`` (on one of ``modules`` when given), ``attrgetter`` of a computed name, a module
    import by name."""
    if not isinstance(node, ast.Call):
        return False
    name = callee(node)
    constant = len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
    on_module = modules is None or bool(node.args) and root_name(node.args[0]) in modules
    if name in ("getattr", "hasattr", "setattr", "delattr"):
        return not constant and on_module
    if name in ("vars", "dir", "getmembers"):
        return on_module
    if name == "attrgetter":
        return not all(isinstance(a, ast.Constant) for a in node.args)
    return name in ("import_module", "__import__")       # (``globals()`` reads its own module: always reached)


def root_name(node: ast.expr) -> str | None:
    """The name an attribute chain starts from (``package.module`` → ``package``)."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def sys_modules(node: ast.Attribute) -> bool:
    return node.attr == "modules" and isinstance(node.value, ast.Name) and node.value.id == "sys"


def identifiers(n: ast.AST) -> set[str]:
    """What one node reads by name: a name, an attribute, an identifier string (``getattr(m, "x")``), an import."""
    if isinstance(n, ast.Name):
        return {n.id}
    if isinstance(n, ast.Attribute):
        return {n.attr}
    if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier():
        return {n.value}
    if isinstance(n, ast.alias):
        return {n.name.rsplit(".", 1)[-1]}
    return set()


def referenced(node: ast.AST, lazy: bool = False) -> set[str]:
    """The identifiers ``node`` reads where it stands (``lazy``: as in `evaluated`)."""
    return {i for n in evaluated(node, lazy) for i in identifiers(n)}


@dataclass
class Module:
    importers: dict[str, bool] = field(default_factory=dict)    # who imports it: {importer: by a from-import}
    imports: set[str] = field(default_factory=set)              # the repository modules it imports
    refs: set[str] = field(default_factory=set)                 # identifiers its source references anywhere
    stars: set[str] = field(default_factory=set)                # the modules it star-imports
    dynamic: bool = False       # reads a module's namespace by a computed name (`sys.modules`, getattr on a module...)
    tops: list = field(default_factory=list)                    # its top-level statements
    top_refs: list = field(default_factory=list)                # what each reads where it stands (`referenced`)
    fresh: set[str] = field(default_factory=set)    # the names bound only to values it creates (`fresh`)
    at_import: set[str] = field(default_factory=set)            # the modules its top-level imports load
    origins: dict = field(default_factory=dict)     # an imported top-level name: (its module, its name there or None)
    copies: dict = field(default_factory=dict)      # a name bound once, to another name or attribute: that expression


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
        self.patched = self.patches(parsed.values())
        for name, module in parsed.items():
            self.read(name, module)
        self.registering = self.registries(parsed.values())
        self.quiet_memo: dict[str, bool] = {}
        self.visiting: set[str] = set()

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
        me.fresh = fresh(parsed.body)
        once = Counter(bound for top in parsed.body for bound in self.bound(top))
        me.copies = {top.targets[0].id: top.value for top in parsed.body if isinstance(top, ast.Assign)
                     and len(top.targets) == 1 and isinstance(top.targets[0], ast.Name)
                     and once[top.targets[0].id] == 1 and root_name(top.value) is not None}
        package = name.rsplit("/", 1)[0].replace("/", ".")
        me.at_import = {m for top in parsed.body if isinstance(top, (ast.Import, ast.ImportFrom))
                        for m in self.imported(top, package)}
        for top in parsed.body:
            if isinstance(top, ast.Import):
                for alias in top.names:
                    if found := self.resolve(alias.name, package):
                        me.origins[alias.asname or alias.name.split(".")[0]] = (
                            found[-1] if alias.asname else found[0], None)
            elif isinstance(top, ast.ImportFrom):
                stem = self.stem(top, package)
                for alias in top.names:
                    if submodule := self.module_file(f"{stem}.{alias.name}"):
                        me.origins[alias.asname or alias.name] = (submodule, None)
                    elif found := self.resolve(stem, package):
                        me.origins[alias.asname or alias.name] = (found[-1], alias.name)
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
                aliases |= {alias.asname or alias.name.split(".")[0] for alias in node.names
                            if self.resolve(alias.name, package) or alias.name.split(".")[0] in self.patched}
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
                elif isinstance(node, (ast.Assign, ast.For, ast.comprehension)):     # a name holding a module
                    value = node.value if isinstance(node, ast.Assign) else node.iter
                    if {n.id for n in ast.walk(value) if isinstance(n, ast.Name)} & aliases:
                        aliases |= {n.id for t in ([node.target] if not isinstance(node, ast.Assign) else node.targets)
                                    for n in ast.walk(t) if isinstance(n, ast.Name)}
                continue
            me.refs |= {alias.name.rsplit(".", 1)[-1] for alias in node.names}
            for dotted, binding in targets:
                for imported in self.resolve(dotted, package):
                    if imported != name:
                        importer = self.modules[imported].importers
                        importer[name] = importer.get(name, False) or binding
                        me.imports.add(imported)
        lazy = any(isinstance(top, ast.ImportFrom) and top.module == "__future__" and
                   any(alias.name == "annotations" for alias in top.names) for top in parsed.body)
        me.top_refs = [referenced(top, lazy) | ({"*"} if computed(top, aliases) else set()) for top in parsed.body]
        for node in ast.walk(parsed):       # computed-name access to a module bound here
            if dynamic_call(node, aliases) or isinstance(node, ast.Attribute) and node.attr == "__dict__" and \
                    root_name(node.value) in aliases:
                me.dynamic = True

    @staticmethod
    def patches(trees) -> set[str]:
        """The top-level packages some module sets an attribute of (``setattr``, or a store rooted at a name it
        imports); only their namespaces can hold a repository value, so only theirs are read by computed names."""
        found = set()
        for tree in trees:
            imported = {alias.asname or alias.name.split(".")[0]: getattr(n, "module", alias.name).split(".")[0]
                        for n in ast.walk(tree) if isinstance(n, ast.Import) or isinstance(n, ast.ImportFrom)
                        and n.level == 0 for alias in n.names}
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and callee(n) in ("setattr", "delattr") and n.args:
                    target = n.args[0]
                elif isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    target = n.value
                else:
                    continue
                if (root := root_name(target)) in imported:
                    found.add(imported[root])
        return found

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

    @staticmethod
    def stem(node: ast.ImportFrom, package: str) -> str:
        stem = node.module or ""
        if node.level:
            parts = package.split(".")
            stem = ".".join(parts[:len(parts) - node.level + 1] + ([stem] if stem else []))
        return stem

    def imported(self, node: ast.Import | ast.ImportFrom, package: str) -> set[str]:
        """The repository modules an import statement loads."""
        if isinstance(node, ast.Import):
            return {m for alias in node.names for m in self.resolve(alias.name, package)}
        stem = self.stem(node, package)
        found = set(self.resolve(stem, package))
        for alias in node.names:
            if submodule := self.module_file(f"{stem}.{alias.name}"):
                found.add(submodule)
        return found

    def quiet(self, name: str) -> bool:
        """Whether importing ``name`` only binds its own names (each top-level statement `binds`), so loading it, or
        not, changes nothing else."""
        if name in self.quiet_memo:
            return self.quiet_memo[name]
        if name in self.visiting:
            return True         # an import cycle adds nothing of its own; judged at its root
        outermost = not self.visiting
        self.visiting.add(name)
        module = self.modules[name]
        kept = self.loaded(module.at_import)
        try:
            quiet = all((bound := self.binds(top, name, module.fresh, kept)) is not None
                        and not any("::" in b for b in bound) for top in module.tops)
        except Opaque:
            quiet = False
        self.visiting.discard(name)
        if outermost or not quiet:
            self.quiet_memo[name] = quiet
        return quiet

    def binds(self, node: ast.stmt, name: str, created: set[str], kept: set[str]) -> set[str] | None:
        """The names a top-level statement of ``name`` binds, when binding them is all it does at import (``created``:
        its `fresh` names; ``kept``: what its unchanged imports load); else None."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not all(callee(d) in PURE_DECORATORS and pure(d) for d in node.decorator_list):
                return None
            found = {node.name}
            if isinstance(node, ast.ClassDef):
                if any(callee(b) in self.registering for b in node.bases) or not all(map(pure, node.bases)) or \
                        any(k.arg == "metaclass" and callee(k.value) not in PURE_METACLASSES for k in node.keywords):
                    return None
                local = fresh(node.body)        # the class's own attributes, which its body may mutate
                for part in node.body:
                    if (names := self.binds(part, name, created - self.bound(part) | local, kept)) is None:
                        return None
                    found |= names - local      # (a mutated module value among them)
            elif not pure(node):
                return None
            return found
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if node.value is not None and not pure(node.value):
                return None
            found = set()
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                in_place = isinstance(node, ast.AugAssign) and isinstance(target, ast.Name)    # (``X += [1]``)
                if (names := self.targets(name, target, created, in_place)) is None:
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
            return self.targets(name, ast.Tuple(elts=node.targets), created)
        if isinstance(node, ast.If) and not node.orelse and never_at_import(node.test):
            return set()
        return None

    def targets(self, name: str, target: ast.expr, created: set[str], in_place: bool = False) -> set[str] | None:
        """The names an assignment target binds in module ``name``. A mutation (``in_place``, or of an attribute or
        item) binds: a value the module created, by its name, when it mutates its own attribute or item; a value
        another module binds, as ``module::name`` (a change of that binding's value); else None."""
        if isinstance(target, ast.Name) and not in_place:
            return {target.id}
        if isinstance(target, (ast.Tuple, ast.List)):
            found = set()
            for element in target.elts:
                if (names := self.targets(name, element, created)) is None:
                    return None
                found |= names
            return found
        if isinstance(target, ast.Starred):
            return self.targets(name, target.value, created)
        chain = [target]
        while isinstance(chain[-1], (ast.Attribute, ast.Subscript)):
            chain.append(chain[-1].value)
        root = chain[-1]
        if not isinstance(root, ast.Name):
            return None
        if root.id in created and (len(chain) == 2 or in_place):
            return {root.id}
        mutated = target if in_place else chain[1]
        module, imported = self.points_to(name, mutated) or (None, None)
        if imported is None:
            raise Opaque(f"{name} mutates {ast.unparse(mutated)}, a value it neither created nor imported by name")
        return {f"{module}::{imported}"} | ({root.id} if in_place else set())

    def points_to(self, name: str, node: ast.expr, depth: int = 0) -> tuple[str, str | None] | None:
        """The binding of another module whose value (or a part of it) ``node`` names in module ``name``:
        (that module, its name there; None for the module itself)."""
        module = self.modules[name]
        if isinstance(node, ast.Name):
            if node.id in module.origins:
                return module.origins[node.id]
            copied = module.copies.get(node.id)
            return self.points_to(name, copied, depth + 1) if copied is not None and depth < 8 else None
        if not isinstance(node, (ast.Attribute, ast.Subscript)) or \
                (found := self.points_to(name, node.value, depth)) is None:
            return None
        owner, bound = found
        if bound is not None:
            return found        # a part of that value
        if not isinstance(node, ast.Attribute):
            return None
        submodule = self.module_file(f"{dotted(owner)}.{node.attr}")
        return (submodule, None) if submodule else (owner, node.attr)

    def readers(self, path: str, names: set[str], import_bodies: Callable[[str], list[set[str] | None]],
                seen: frozenset[str] = frozenset()) -> set[str] | None:
        """The modules whose behaviour can read ``names`` bound in ``path``: ``path``, the modules referencing one (or
        star-importing a reached module, or reading module namespaces by computed names), and those deriving their own
        module-level values from one, transitively; None when a derivation does more than bind, or a function whose
        body ran at import reads one (what it computed there escapes the name analysis). ``module::name``: a value of
        another module this one mutates, whose readers are added. ``import_bodies``: per module, what each function
        whose body ran at import (in the map's run) reads."""
        foreign = {n for n in names if "::" in n}
        names = set(names) - foreign
        reached, grown = {path}, bool(names)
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
                    if isinstance(top, ast.ImportFrom) and any(alias.name == "*" for alias in top.names):
                        if star and "__all__" in names:
                            return None     # which names it binds changes
                        continue    # (it rebinds the names of ``names`` it copies, which its readers match by name)
                    if refs & names or module.dynamic and "*" in refs:
                        kept = kept if kept is not None else self.loaded(module.at_import)
                        derived = self.binds(top, name, module.fresh, kept)
                        if derived is None:
                            return None
                        foreign |= {n for n in derived if "::" in n}
                        if (derived := derived - foreign) - names:
                            names |= derived
                            grown = True
        if any(body is None or body & names for name in reached for body in import_bodies(name)):   # (a reader's)
            return None
        for entry in sorted(foreign - seen):
            owner, bound = entry.split("::")
            if (more := self.readers(owner, {bound}, import_bodies, seen | foreign)) is None:
                return None
            reached |= more
        return reached

    @staticmethod
    def bound(node: ast.stmt) -> set[str]:
        """The names a top-level statement can bind."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return {node.name}
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return {alias.asname or alias.name.split(".")[0] for alias in node.names}
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


class Opaque(Exception):
    """A module-level mutation of a value whose owner the index cannot name: the whole suite."""


def fresh(statements: list[ast.stmt]) -> set[str]:
    """The names every binding of which binds a value created there: a def or class, or a single-name assignment of a
    display, a comprehension or a builtin or constructor call (never an alias of another module's value)."""
    created, other = set(), set()
    for node in statements:
        value = getattr(node, "value", None)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) \
            else []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            created.add(node.name)
        elif targets and value is not None and all(isinstance(t, ast.Name) for t in targets) and (
                isinstance(value, (ast.Constant, ast.Dict, ast.List, ast.Set, ast.Tuple, ast.DictComp, ast.ListComp,
                                   ast.SetComp))
                or isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id in BUILTINS | CONSTRUCTORS):
            created |= {t.id for t in targets}
        else:
            other |= Index.bound(node)
    return created - other


def dotted(module: str) -> str:
    return module.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def at_import(entries: list[str]) -> dict[str, set[str] | None]:
    """Per file, the ``co_qualname`` of each code object run outside any unit (None: one the map could not key)."""
    found: dict[str, set[str] | None] = {}
    for path, qualname in map(dependency, entries):
        if qualname is None:
            found[path] = None
        elif found.setdefault(path, set()) is not None:
            found[path].add(qualname)
    return found


def nests(qualname: str, keys) -> bool:
    """Whether a recorded ``co_qualname`` among ``keys`` is the code of ``qualname`` or code nested in it."""
    return any(key == qualname or key.startswith(f"{qualname}.") for key in keys)


def import_bodies(repo: Path, sha: str, keys: dict[str, set[str] | None]) -> Callable[[str], list[set[str] | None]]:
    """Per module, what each function whose body ran at import in the map's run (`at_import`) reads, at ``sha``
    (None: unknown)."""
    found: dict[str, list[set[str] | None]] = {}

    def bodies(path: str) -> list[set[str] | None]:
        if path not in found:
            qualnames = keys.get(path, set())
            if qualnames is None:
                found[path] = [None]        # unknown: it may read anything
                return found[path]
            shown = subprocess.run(["git", "show", f"{sha}:{path}"], cwd=repo, text=True, capture_output=True) \
                if qualnames else None
            try:
                tree = ast.parse(shown.stdout) if shown and shown.returncode == 0 else ast.Module(body=[])
            except (SyntaxError, ValueError):
                found[path] = [None]
                return found[path]
            found[path] = [{i for n in ast.walk(f) for i in identifiers(n)} for qualname, f in scopes(tree)
                           if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and nests(qualname, qualnames)]
        return found[path]
    return bodies


def never_at_import(test: ast.expr) -> bool:
    """``TYPE_CHECKING`` or ``__name__ == "__main__"``: a branch import never runs."""
    if callee(test) == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "__name__" and \
        len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq) and \
        isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value == "__main__"


# classifying a Python change

def hunks(repo: Path, old: str, new: str, path: str) -> list[tuple[int, int, int, int]]:
    out = git(repo, "diff", "-U0", "--no-renames", old, new, "--", path)
    return [(int(a), int(b or 1), int(c), int(d or 1))
            for a, b, c, d in re.findall(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", out, re.M)]


CODE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.GeneratorExp)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def outside(node: ast.AST) -> list[ast.AST]:
    """The parts of a code-object node evaluated in its enclosing scope, where it is defined."""
    if isinstance(node, (*FUNCTIONS, ast.Lambda)):
        arguments = node.args
        parts = [*arguments.defaults, *filter(None, arguments.kw_defaults)]
        if not isinstance(node, ast.Lambda):
            every = [*arguments.posonlyargs, *arguments.args, *filter(None, [arguments.vararg]), *arguments.kwonlyargs,
                     *filter(None, [arguments.kwarg])]
            parts += [*node.decorator_list, *(a.annotation for a in every if a.annotation),
                      *filter(None, [node.returns])]
        return parts
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *node.keywords]
    return [node.generators[0].iter] if isinstance(node, ast.GeneratorExp) else []


def scopes(tree: ast.Module) -> list[tuple[str, ast.AST]]:
    """Each node compiling to a code object of its own, with its ``co_qualname``: the module, classes, functions,
    lambdas and generator expressions (Python 3.12 inlines comprehensions)."""
    found: list[tuple[str, ast.AST]] = [("<module>", tree)]

    def visit(node: ast.AST, prefix: str, skip: frozenset[int]) -> None:
        if id(node) in skip:
            return
        if not isinstance(node, CODE_NODES):
            for child in ast.iter_child_nodes(node):
                visit(child, prefix, skip)
            return
        name = prefix + getattr(node, "name", "<lambda>" if isinstance(node, ast.Lambda) else "<genexpr>")
        found.append((name, node))
        enclosing = outside(node)
        for part in enclosing:
            visit(part, prefix, skip)
        inner = f"{name}.<locals>." if isinstance(node, (*FUNCTIONS, ast.Lambda)) else f"{name}."
        for child in ast.iter_child_nodes(node):
            visit(child, inner, skip | {id(part) for part in enclosing})
    for top in tree.body:
        visit(top, "", frozenset())
    return found


def span(node: ast.AST) -> tuple[int, float]:
    """The lines a code-object node spans, its decorators included (``co_firstlineno`` lies within)."""
    if isinstance(node, ast.Module):
        return 0, float("inf")
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))]), node.end_lineno


def body(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int] | None:
    """The lines strictly inside a function's body: after its header (decorators, signature, docstring), which runs
    where the def runs."""
    header = max([node.lineno, *(n.end_lineno for part in outside(node) for n in ast.walk(part)
                                 if getattr(n, "end_lineno", None))])
    statements = node.body
    if isinstance(statements[0], ast.Expr) and isinstance(statements[0].value, ast.Constant) and \
            isinstance(statements[0].value.value, str):
        header = max(header, statements[0].end_lineno)
        statements = statements[1:]
    return (max(statements[0].lineno, header + 1), node.end_lineno) if statements else None


def deferred(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether calling the function runs none of its body (a coroutine or generator function: no code object starts)."""
    def own(part):
        yield part
        for child in ast.iter_child_nodes(part):
            if not isinstance(child, (*CODE_NODES[:3], ast.Lambda)):
                yield from own(child)
    return isinstance(node, ast.AsyncFunctionDef) or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in own(node))


def in_strings(tree: ast.Module) -> set[int]:
    """The lines inside a multi-line string, where a blank or ``#`` line is still content."""
    return {line for n in ast.walk(tree) if isinstance(n, (ast.Constant, ast.JoinedStr))
            and n.end_lineno > n.lineno for line in range(n.lineno, n.end_lineno + 1)}


def changed_code(repo: Path, old: str, new: str, path: str, imported: set[str] | None,
                 index: Index) -> tuple[set[str], set[str]] | None:
    """What a change of ``path`` can alter: the names whose values it can alter at import (bound by each changed
    top-level statement outside every function body, old or new side), and the functions (``co_qualname``) whose
    bodies it changes. None when a statement does more than bind (`Index.binds`), a changed function ran at import
    (``imported``: what did, None: unknown), is on one side only though its def line is unchanged, or turns from or into
    a generator or coroutine function (`deferred`: a unit that only called it ran none of its code)."""
    sides = []
    for commit in (old, new):
        shown = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo, text=True, capture_output=True)
        source = shown.stdout if shown.returncode == 0 else ""
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            return None
        defined = [(qualname, node, region) for qualname, node in scopes(tree) if isinstance(node, FUNCTIONS)
                   for region in [body(node)]]
        sides.append((source.splitlines(), tree, defined, in_strings(tree)))
    package = path.rsplit("/", 1)[0].replace("/", ".")
    changed: dict[int, set[int]] = {0: set(), 1: set()}
    for a, b, c, d in hunks(repo, old, new, path):
        changed[0] |= set(range(a, a + b)) if b else set()
        changed[1] |= set(range(c, c + d)) if d else set()
    touched: dict[int, set[ast.stmt]] = {0: set(), 1: set()}
    code: set[str] = set()
    for side, lines in changed.items():
        source, tree, defined, strings = sides[side]
        others = {qualname: deferred(node) for qualname, node, _ in sides[1 - side][2]}
        for line in lines:
            text = source[line - 1].strip() if 0 < line <= len(source) else ""
            if (not text or text.startswith("#")) and line not in strings:
                continue
            inner = [(qualname, node, region) for qualname, node, region in defined
                     if region and region[0] <= line <= region[1]]
            if inner:       # the innermost function whose body holds the line
                qualname, node, _ = max(inner, key=lambda found: found[2][0])
                if imported is None or nests(qualname, imported) or \
                        qualname not in others and node.lineno not in lines \
                        or others.get(qualname, deferred(node)) != deferred(node):
                    return None
                code.add(qualname)
                continue
            holder = next((top for top in tree.body if top_start(top) <= line <= top.end_lineno), None)
            if holder is None:
                return None
            touched[side].add(holder)
    kept = index.loaded({m for top in sides[1][1].body if isinstance(top, (ast.Import, ast.ImportFrom))
                         and top not in touched[1] for m in index.imported(top, package)})
    names: set[str] = set()
    for side, statements in touched.items():
        created = fresh(sides[side][1].body)
        for statement in statements:
            if (bound := index.binds(statement, path, created, kept)) is None:
                return None
            names |= bound
    return names, code


def top_start(node: ast.stmt) -> int:
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])


# selection

def lean_runners(tree: Path) -> set[str]:
    """The repository modules that start `lake` or `lean` (their units build or run Lean)."""
    return {module.relative_to(tree).as_posix() for top in SOURCES for module in (tree / top).rglob("*.py")
            if re.search(r"[\"'/](lake|lean)[\"']", module.read_text(encoding="utf-8", errors="replace"))}


def core_inputs(tree: Path) -> set[str]:
    """The paths the core's library is built from (`tensor_engine/core_sources.py`, loaded by path as the build does:
    its entry's import closure, the C shim, the toolchain pin) and its package's build files."""
    spec = importlib.util.spec_from_file_location("core_sources", tree / "tensor_engine" / "core_sources.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    formal = tree / "formal"
    names = module.sources(module.ENTRY, formal)
    paths = {f"formal/{name.replace('.', '/')}.lean" for name in names} | {"formal/lean-toolchain"}
    paths.add(module.SHIM.relative_to(module.FORMAL.parent).as_posix())
    return paths | {path.relative_to(tree).as_posix() for path in (formal / "core").rglob("*") if path.is_file()}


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
    by_path: dict[str, set[str]] = defaultdict(set)     # a file: the units running code in it or depending on it whole
    whole: dict[str, set[str]] = defaultdict(set)       # a file: the units depending on it whole
    by_code: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))    # file: co_qualname: units
    for unit, deps in units.items():
        for path, qualname in map(dependency, deps):
            by_path[path].add(unit)
            (by_code[path][qualname] if qualname else whole[path]).add(unit)
    import_keys = at_import(data["import_code"])
    mapped_files = {schedule.file_of(unit) for unit in units}
    suite = sorted(path.relative_to(tree).as_posix() for path in (tree / "tests").glob("test_*.py"))
    index = bodies = core = None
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
            bodies = bodies if bodies is not None else import_bodies(repo, old, import_keys)
            try:
                names, code = changed_code(repo, old, head, path, import_keys.get(path, set()), index) or (None, ())
                readers = None if names is None else index.readers(path, names, bodies) if names else set()
            except Opaque as opaque:
                chosen.full = str(opaque)
                return chosen
            if readers is None:
                modules.add(path)
            else:
                reached = set().union(*(by_path.get(m, set()) for m in readers))
                reached |= {f for f in readers if re.fullmatch(r"tests/test_\w+\.py", f) and (tree / f).exists()}
                reached |= {unit for key, executed in by_code[path].items() if any(nests(q, [key]) for q in code)
                            for unit in executed}
        elif path.endswith(".py"):
            modules.add(path)
        if path.startswith("formal/"):     # a Lean build; the core's library where it is of the path
            core = core if core is not None else core_inputs(tree)
            modules |= lean_runners(tree) | ({"tensor_engine/core.py"} if path in core else set())
        if modules:
            index = index if index is not None else Index(tree)
            modules = index.closure(modules)
            reached |= set().union(*(by_path.get(m, set()) for m in modules))
            reached |= {f for f in modules if re.fullmatch(r"tests/test_\w+\.py", f) and (tree / f).exists()}
        reached |= whole.get(path, set()) | whole.get(FORKED, set())     # (a forked child's reads die with it)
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
