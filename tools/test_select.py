"""The test files a change can affect: those whose static import closure holds a changed file.

A dev-loop convenience and a merge train's preflight (`--train`, `train_preflight`), never a replacement for the fast
tier or the full suite (cross-file state is not an edge).
Conservative: a changed file that is not a module of the graph (Lean, JSON, goldens, pyproject, a deleted module)
selects every test file, and a test reaching an opaque file is selected by any change: a non-literal import, a module
loader, exec / eval, a nested pytest run, a python subprocess whose `-m` module (in the repository), `-c` code or script
is not a literal, a shell or `git ls-files` subprocess, a directory listing or glob that may see source files, an
f-string `.py` path. Imports under `if TYPE_CHECKING:` are not edges. A `# test-select: <reason>` comment on a
statement's first line states why it loads nothing beyond its imports and the modules the reason names: every dotted
name in it must be a module of the graph (it becomes an edge), else the graph raises (so no "e.g." in a reason). A
package `__init__` with a PEP 562 `__getattr__` lists its lazy names in literal `_EXPORTS` (submodule -> names) and
`_MODULES`. Not seen: files read through a path built at run time from non-literal parts (other than by the calls
above).
"""
import argparse
import ast
import collections
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("tensor_engine", "tests", "experiments", "tools")
CONFTEST = "tests/conftest.py"
IMPORTS = {"import_module", "__import__", "run_module"}     # the first argument names a module
LOADERS = {"run_path", "spec_from_file_location", "exec_module", "walk_packages", "iter_modules", "iterdir",
           "listdir", "scandir"}
BUILTINS = {"exec", "eval"}
GLOBS = {"glob", "rglob"}
SHELLS = {"bash", "sh", "zsh"}
LS_FILES = ("git", "ls-files")  # test-select: the pattern of a command, not one
CALLS = {("os", "walk"), ("pytest", "main")}      # a source tree walk; a nested pytest run collects any test file
# every node type a branch of `_scan` reads
RELEVANT = {ast.Import, ast.ImportFrom, ast.Constant, ast.JoinedStr, ast.List, ast.Tuple, ast.Attribute, ast.Call}
UNREAD = {ast.Name, ast.Load, ast.Store, ast.Del}
MARKER = "# test-select:"
DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
# a change to these selects every test file under the map rule: the map's recorder and reader, and the pins and
# pytest configuration the environment digest does not cover
EVERYTHING = frozenset({  # test-select: paths compared, not run
    "tests/dep_map.py", "tools/test_select.py", "pyproject.toml", "tests/requirements-corpus.txt"})


def module_name(rel: str) -> str:
    parts = Path(rel).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _exports(tree: ast.Module) -> tuple[dict[str, str], tuple[str, ...]] | None:
    """A lazy package's (name -> submodule, public submodules), when it defines `__getattr__`."""
    if not any(isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__" for stmt in tree.body):
        return None
    body = {target.id: stmt.value for stmt in tree.body if isinstance(stmt, ast.Assign)
            for target in stmt.targets if isinstance(target, ast.Name)}
    exports = ast.literal_eval(body["_EXPORTS"])
    return {name: module for module, names in exports.items() for name in names}, ast.literal_eval(body["_MODULES"])


def marker_names(line: str) -> list[str]:
    """The dotted names in a line's marker reason: the modules it names (each must be one)."""
    return DOTTED.findall(line.partition(MARKER)[2])


class Graph:
    """The static import graph of the repository's Python files under PACKAGES."""

    def __init__(self, root: Path = ROOT):
        files = [path.relative_to(root).as_posix()  # test-select: parsed, not run
                 for package in PACKAGES for path in (root / package).rglob("*.py")]
        self.modules = {module_name(rel): rel for rel in files}
        self.files = set(files)
        trees = {rel: ast.parse((root / rel).read_text(encoding="utf-8"), rel)
                 for rel in files if Path(rel).stem == "__init__"}
        self.lazy = {module_name(rel): found for rel, tree in trees.items() if (found := _exports(tree))}
        self.edges, self.top, self.opaque = {}, {}, set()
        for rel in files:     # only the `__init__` trees are kept: keeping every tree makes the garbage collector the cost
            source = (root / rel).read_text(encoding="utf-8")
            tree = trees.get(rel) or ast.parse(source, rel)
            self.edges[rel], opaque = self._scan(rel, tree, source.splitlines())
            self.top[rel] = self._resolve(module_name(rel), rel).union(
                *(self._imported(node, rel) for node in _module_level_imports(tree))) - {rel}
            if opaque:
                self.opaque.add(rel)

    def _package(self, rel: str) -> str:
        return module_name(rel) if Path(rel).stem == "__init__" else module_name(rel).rpartition(".")[0]

    def _resolve(self, name: str, rel: str) -> set[str]:
        """The files importing ``name`` runs: the module and its packages' `__init__`s (also tried next to ``rel``,
        as a script or a `sys.path` entry sees it); none for a module outside the graph."""
        for candidate in (name, f"{self._package(rel)}.{name}".lstrip(".")):
            if candidate in self.modules:
                prefixes = (".".join(candidate.split(".")[:i]) for i in range(1, candidate.count(".") + 2))
                return {self.modules[prefix] for prefix in prefixes if prefix in self.modules}
        return set()

    def _absolute(self, node: ast.ImportFrom, rel: str) -> str:
        if not node.level:
            return node.module
        package = self._package(rel).split(".")
        base = package[:len(package) - node.level + 1]
        return ".".join([*base, node.module] if node.module else base)

    def _lazy_all(self, package: str, rel: str) -> set[str]:
        names, whole = self.lazy[package]
        return set().union(*(self._resolve(f"{package}.{module}", rel) for module in {*names.values(), *whole}))

    def _imported(self, node: ast.Import | ast.ImportFrom, rel: str) -> set[str]:
        if isinstance(node, ast.Import):
            edges = set()
            for alias in node.names:
                edges |= self._resolve(alias.name, rel)
                top = alias.name.partition(".")[0]
                if top in self.lazy and (alias.asname is None or alias.name == top):    # binds the lazy package
                    edges |= self._lazy_all(top, rel)
            return edges
        module = self._absolute(node, rel)
        edges = self._resolve(module, rel)
        names = self.lazy[module][0] if module in self.lazy else {}
        for alias in node.names:
            edges |= self._resolve(f"{module}.{alias.name}", rel)
            if alias.name == "*" and module in self.lazy:
                edges |= self._lazy_all(module, rel)
            elif alias.name in names:
                edges |= self._resolve(f"{module}.{names[alias.name]}", rel)
        return edges

    def _scan(self, rel: str, tree: ast.Module, lines: list[str]) -> tuple[set[str], bool]:
        """This file's direct dependencies (its own packages' `__init__`s included), and whether it is opaque."""
        edges, opaque = self._resolve(module_name(rel), rel), False
        nodes = _walk(tree)
        marked = [stmt for stmt in nodes if isinstance(stmt, ast.stmt) and MARKER in lines[stmt.lineno - 1]]
        exempt = {line for stmt in marked for line in range(stmt.lineno, stmt.end_lineno + 1)}
        for stmt in marked:
            for name in marker_names(lines[stmt.lineno - 1]):
                if name not in self.modules:
                    raise ValueError(f"{rel}:{stmt.lineno}: the marker names {name}, not a module of the graph")
                edges |= self._resolve(name, rel)
        strings, resolved = {}, set()     # module-level string constants; the interpreters of resolved commands
        typing_only = {id(sub) for node in nodes
                       if isinstance(node, ast.If) and _attr_or_name(node.test) == "TYPE_CHECKING"
                       for stmt in node.body for sub in ast.walk(stmt)}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and (value := _string(stmt.value, strings)) is not None:
                strings |= {target.id: value for target in stmt.targets if isinstance(target, ast.Name)}
        for node in nodes:      # breadth first: a command list comes before its interpreter
            if type(node) not in RELEVANT:
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                edges |= set() if id(node) in typing_only else self._imported(node, rel)
            elif getattr(node, "lineno", None) in exempt:
                continue
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".py"):
                edges |= {f for f in self.files if f == node.value or f.endswith("/" + node.value)}
            elif isinstance(node, ast.JoinedStr) and (_literal(node.values[-1]) or "").endswith(".py"):
                opaque = True    # a source path built at run time
            elif isinstance(node, (ast.List, ast.Tuple)) and _launches_other(node.elts, strings):
                opaque = True    # a shell may start python; `git ls-files` lists sources
            elif isinstance(node, (ast.List, ast.Tuple)) and (python := next(filter(_python, node.elts), None)):
                found = self._command(node.elts[node.elts.index(python) + 1:], rel, strings)
                edges |= found or set()
                opaque |= found is None
                resolved.add(id(python))
            elif _python(node):
                opaque |= id(node) not in resolved     # an interpreter started some other way may import anything
            elif isinstance(node, ast.Call):
                func = _attr_or_name(node.func)
                owner = _name(node.func.value) if isinstance(node.func, ast.Attribute) else None
                if func in IMPORTS and node.args:
                    found = self._dynamic_import(node.args[0], rel)
                    edges |= found or set()
                    opaque |= found is None
                elif func in GLOBS:
                    pattern = _literal(node.args[0]) if node.args else None
                    opaque |= pattern is None or pattern.endswith((".py", "*"))
                else:
                    opaque |= func in LOADERS or (owner, func) in CALLS or _name(node.func) in BUILTINS
        return edges - {rel}, opaque

    def _command(self, args: list[ast.expr], rel: str, strings: dict[str, str]) -> set[str] | None:
        """The files a python command line (``args`` after the interpreter) may run; None when they are unknown."""
        flag, value = (_string(arg, strings) for arg in [*args, None, None][:2])
        if flag == "-m" and value is not None:     # a package runs its `__main__`; one outside the repository: unknown
            return self._resolve(value, rel) | self._resolve(f"{value}.__main__", rel) or None
        if flag == "-c" and value is not None:
            edges, opaque = self._scan(rel, ast.parse(value), value.splitlines())
            return None if opaque else edges
        return set() if flag is not None and flag.endswith(".py") else None     # a script: its path is an edge

    def _dynamic_import(self, arg: ast.expr, rel: str) -> set[str] | None:
        """The files a dynamic import of the module ``arg`` names may run; None when they are unknown."""
        if (name := _literal(arg)) is not None:
            return None if name.startswith(".") else self._resolve(name, rel)
        if _name(arg) == "__name__" or isinstance(arg, ast.Attribute) and arg.attr == "__module__":
            return set()    # a module already imported
        if isinstance(arg, ast.JoinedStr) and (prefix := _literal(arg.values[0])) and prefix.endswith("."):
            return set().union(*(self._resolve(m, rel) for m in self.modules if m.startswith(prefix)))
        return None

    def resolve(self, name: str) -> set[str]:
        """The files of the absolute dotted ``name``'s prefixes that are modules of the graph."""
        parts = name.split(".")
        prefixes = (".".join(parts[:i]) for i in range(1, len(parts) + 1))
        return {self.modules[prefix] for prefix in prefixes if prefix in self.modules}

    def closure(self, rel: str) -> set[str]:
        seen, stack = {rel}, [rel]
        while stack:
            for dep in self.edges[stack.pop()] - seen:
                seen.add(dep)
                stack.append(dep)
        return seen

    def tests(self) -> list[str]:
        return sorted(f for f in self.files if f.startswith("tests/test_") and "/" not in f[len("tests/"):])

    def select(self, changed: set[str]) -> list[str]:
        """The test files ``changed`` (repo-relative paths) can affect; all of them if one is not in the graph."""
        if changed - self.files:
            return self.tests()
        hit = changed | self.opaque if changed else set()
        always = self.closure(CONFTEST)
        return [test for test in self.tests() if (self.closure(test) | always) & hit]


def _walk(tree: ast.AST) -> list[ast.AST]:
    """``ast.walk``'s breadth-first order without the childless nodes no rule reads (names, expression contexts)."""
    nodes = [tree]
    for node in nodes:
        for name in node._fields:
            child = getattr(node, name, None)
            if isinstance(child, list):
                nodes.extend(item for item in child if isinstance(item, ast.AST) and type(item) not in UNREAD)
            elif isinstance(child, ast.AST) and type(child) not in UNREAD:
                nodes.append(child)
    return nodes


def _module_level_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """The import statements importing the module runs: outside functions and `if TYPE_CHECKING:`."""
    found, stack = [], list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append(node)
        elif not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                  or isinstance(node, ast.If) and _attr_or_name(node.test) == "TYPE_CHECKING"):
            stack.extend(ast.iter_child_nodes(node))
    return found


def _name(node) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


def _attr_or_name(node) -> str | None:
    return node.attr if isinstance(node, ast.Attribute) else _name(node)


def _launches_other(elts: list[ast.expr], strings: dict[str, str]) -> bool:
    """Whether a command line starts a shell (by name or `shutil.which`) or is `git ls-files`."""
    first = elts[0] if elts else None
    if isinstance(first, ast.Call) and _attr_or_name(first.func) == "which" and first.args:
        first = first.args[0]
    words = [_string(elt, strings) for elt in elts[:2]]
    return _string(first, strings) in SHELLS or tuple(words) == LS_FILES


def _python(node) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "executable" and _name(node.value) == "sys"


def _string(node, strings: dict[str, str]) -> str | None:
    """A string expression's value, when it is made of literals and the module's string constants."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _string(node.left, strings), _string(node.right, strings)
        return None if left is None or right is None else left + right
    return _literal(node) if not isinstance(node, ast.Name) else strings.get(node.id)


def _git(root: Path, *args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.splitlines()


def changed_since(ref: str, root: Path = ROOT) -> set[str]:
    """Files differing from ``ref`` in the working tree (both sides of a rename), untracked ones included."""
    diff = _git(root, "diff", "--name-only", "--no-renames", ref)
    return {*diff, *_git(root, "ls-files", "--others", "--exclude-standard")}


def train_preflight(graph: Graph, base: str, root: Path = ROOT) -> list[str]:
    """The test files to run before committing an incoming squash onto a merge train (the working tree's changes since
    HEAD, staged or not): among those the incoming change can affect, the ones it or the train's net diff since
    ``base`` touched. On the combined tree they catch an earlier PR's tests broken by the incoming change, and the
    reverse. An incoming file outside the graph (a doc, a golden) reaches every test, so then every touched one runs."""
    incoming = changed_since("HEAD", root)
    touched = incoming | set(_git(root, "diff", "--name-only", "--no-renames", base, "HEAD"))
    return [test for test in graph.select(incoming) if test in touched]


def environment() -> str:
    """The digest of what a dependency map cannot see: the interpreter and platform, the distributions installed outside
    the repository, whether `lake` is on PATH, and the variables steering the suite (PYTHONHASHSEED, TE_*)."""
    paths = [path for path in sys.path if path and not Path(path).resolve().is_relative_to(ROOT)]
    distributions = sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions(path=paths)})
    variables = sorted((k, v) for k, v in os.environ.items() if k == "PYTHONHASHSEED" or k.startswith("TE_"))
    facts = [sys.version, sys.platform, platform.machine(), shutil.which("lake") is not None, distributions, variables]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def read_map(path) -> dict:
    """A dependency map (gzip-compressed when its name ends in .gz)."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def write_map(path, found: dict):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "wt", encoding="utf-8") as file:
        json.dump(found, file)


def merge(maps: list[dict]) -> dict:
    """The union of dependency maps (or a run's parts) measured at one commit, in one environment and replica tier."""
    heads = {(m["commit"], m["environment"], m["replicas"]) for m in maps}
    if len(heads) != 1:
        raise ValueError(f"the maps differ in commit, environment or --replicas: {sorted(heads)}")
    merged = dict(zip(("commit", "environment", "replicas"), heads.pop()))
    for section in ("contexts", "windows"):
        found = collections.defaultdict(lambda: collections.defaultdict(set))
        for m in maps:
            for name, record in m[section].items():
                fields = found[name]        # an empty record is still a measured one
                for field, values in record.items():
                    fields[field].update(values)
        merged[section] = {name: {field: sorted(values) for field, values in record.items()}
                           for name, record in sorted(found.items())}
    taint = collections.defaultdict(set)
    for m in maps:
        for holder, writers in m["taint"].items():
            taint[holder].update(writers)
    merged["taint"] = {holder: sorted(writers) for holder, writers in sorted(taint.items())}
    for field in ("preloaded", "complete"):
        merged[field] = sorted(set().union(*(m[field] for m in maps)))
    return merged


def code_changes(old: str, new: str) -> set[str] | None:
    """The qualified names (CPython's) of the functions whose bodies alone differ between two versions of a module, or
    None when anything else differs: module-level code, a class body, a signature, a decorator, a docstring."""
    try:
        (old_skeleton, old_bodies), (new_skeleton, new_bodies) = _split(ast.parse(old)), _split(ast.parse(new))
    except SyntaxError:
        return None
    if old_skeleton != new_skeleton:
        return None
    return {name for name in old_bodies.keys() | new_bodies.keys() if old_bodies.get(name) != new_bodies.get(name)}


def _split(tree: ast.Module) -> tuple[str, dict[str, list[str]]]:
    """A module's dump without its function bodies (docstrings kept), and each function's body dump by qualified name
    (a function's dump holds the functions it defines)."""
    bodies = collections.defaultdict(list)

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = child.body
                kept = body[:1] if isinstance(body[0], ast.Expr) and isinstance(_literal(body[0].value), str) else []
                bodies[prefix + child.name].append(ast.dump(ast.Module(body[len(kept):], [])))
                visit(child, f"{prefix}{child.name}.<locals>.")
                child.body = kept
            else:
                visit(child, f"{prefix}{child.name}." if isinstance(child, ast.ClassDef) else prefix)
    visit(tree, "")
    return ast.dump(tree), bodies


def _ancestors(path: str) -> list[str]:
    return [str(parent) if str(parent) != "." else "" for parent in PurePosixPath(path).parents]


class Change:
    """What changed from a commit to the working tree, as the map rule reads it."""

    def __init__(self, commit: str, root: Path):
        self.paths = changed_since(commit, root)
        before = set(_git(root, "ls-tree", "-r", "--name-only", commit))
        moved = {path for path in self.paths if path not in before or not (root / path).exists()}
        folders = {folder for path in before for folder in _ancestors(path)}
        self.existence = moved | {folder for path in moved for folder in _ancestors(path)
                                  if (folder in folders) != (root / folder).is_dir()}
        self.listings = {_ancestors(path)[0] for path in self.existence}
        self.modules = {module_name(path) for path in moved if path.endswith(".py")}
        self.module_level = {path: f"{path} was added or removed" for path in moved if path.endswith(".py")}
        self.functions = {}
        for path in sorted(self.paths - moved):
            if path.endswith(".py"):
                old = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=root, check=True, capture_output=True,
                                     text=True, encoding="utf-8").stdout
                found = code_changes(old, (root / path).read_text(encoding="utf-8"))
                if found is None:
                    self.module_level[path] = f"{path} changed outside function bodies"
                else:
                    self.functions[path] = found
        hit = sorted(self.paths & EVERYTHING)
        self.everything = f"{hit[0]} changed" if hit else None

    def hit(self, record: dict) -> str | None:
        """Why a context's (or a module import's) own record meets the change, or None."""
        if record.get("everything"):
            return record["everything"][0]
        checks = [(f"depends on {tree}", any(path.startswith(tree) for path in self.paths))
                  for tree in record.get("trees", ())]
        checks += [(f"reads {path}", path in self.paths)
                   for path in record.get("opened", []) + record.get("written", [])]
        checks += [(f"checks {path}", path in self.existence) for path in record.get("probed", ())]
        checks += [(f"lists {path or '.'}", path in self.listings) for path in record.get("listed", ())]
        checks += [(f"imports {name}", any(name == m or name.startswith(m + ".") for m in self.modules))
                   for name in record.get("imports", ())]
        reason = next((reason for reason, met in checks if met), None)
        if reason is not None:
            return reason
        for entry in record.get("functions", ()):
            file, _, name = entry.partition(":")
            if any(name == changed or name.startswith(changed + ".") for changed in self.functions.get(file, ())):
                return f"runs {entry}"
        return None


def _reach(edges: dict[str, set[str]], start: dict[str, str]) -> dict[str, str]:
    """Every file whose ``edges`` (module-level imports) lead to a ``start`` file, with that file's reason."""
    importers = collections.defaultdict(set)
    for file, targets in edges.items():
        for target in targets:
            importers[target].add(file)
    found, stack = dict(start), list(start)
    while stack:
        file = stack.pop()
        for importer in importers[file] - found.keys():
            found[importer] = found[file]
            stack.append(importer)
    return found


def map_select(dep_map: dict, root: Path = ROOT) -> dict[str, str]:
    """The test files to run on the working tree, each with its reason, by a dependency map measured at its commit
    (`tests/dep_map.py`). A test file runs when it changed or is not completely in the map, or when one of its contexts
    (its own, the session, its broad fixtures, a context that wrote state it reaches or a file it reads) ran a changed
    function, read, checked or listed what changed, imported an added or removed module, or reaches through
    module-level imports a module whose module-level state changed (its code outside function bodies, or what its
    import ran or read). Every test file runs when an `EVERYTHING` input or the environment changed."""
    graph = Graph(root)
    tests = graph.tests()
    if dep_map["environment"] != environment():
        return dict.fromkeys(tests, "the environment differs from the map's")
    change = Change(dep_map["commit"], root)
    if not change.paths:
        return {}
    if change.everything:
        return dict.fromkeys(tests, change.everything)
    contexts, windows, taint = dep_map["contexts"], dep_map["windows"], dep_map["taint"]
    module_level = dict(change.module_level)
    for file, window in windows.items():
        if file not in module_level and (reason := change.hit(window)):
            module_level[file] = f"the import of {file} {reason}"
    preloaded = set(dep_map["preloaded"])     # imported before recording: their imports ran only each other's code
    if hit := sorted(preloaded & change.paths):
        module_level |= dict.fromkeys(preloaded - module_level.keys(), f"{hit[0]} changed (imported before recording)")
    edges = collections.defaultdict(set, {file: set(targets) for file, targets in graph.top.items()})
    for file, window in windows.items():
        edges[file].update(*map(graph.resolve, window.get("imports", ())))
    for holder, writers in taint.items():
        edges[holder].update(*(graph.resolve(w.removeprefix("import ")) for w in writers if w.startswith("import ")))
    affected = _reach(edges, module_level)

    def roots(record):
        run = {entry.partition(":")[0] for entry in record.get("functions", ())}
        return run.union(*(graph.edges.get(file, ()) for file in run), *map(graph.resolve, record.get("imports", ())))
    found = {name: roots(record) for name, record in contexts.items()}
    why = {}
    for name, record in contexts.items():
        reason = change.hit(record) or next((f"{root} reaches: {affected[root]}" for root in sorted(found[name])
                                             if root in affected), None)
        if reason is not None:
            why[name] = reason
    uses = {name: set(record.get("uses", ())) for name, record in contexts.items()}
    writers = collections.defaultdict(set)
    for name, record in contexts.items():
        for path in record.get("written", ()):
            writers[path].add(name)
    for holder, holder_writers in taint.items():
        readers = _reach(edges, {holder: ""}).keys()
        for name in contexts:
            if found[name] & readers:
                uses[name].update(w for w in holder_writers if not w.startswith("import "))
    for name, record in contexts.items():
        for path in record.get("opened", []) + record.get("probed", []):
            uses[name].update(writers.get(path, set()) - {name})
    while True:
        new = {}
        for name in contexts.keys() - why.keys():
            used = next((u for u in sorted(uses[name]) if u in why or u not in contexts), None)
            if used is not None:
                root = why[used].partition(" [via ")[0] if used in why else "unmeasured"
                new[name] = f"{root} [via {used}]"
        if not new:
            break
        why |= new
    complete = set(dep_map["complete"])
    selected = {}
    for test in tests:
        if test in change.paths:
            selected[test] = "changed since the map's commit"
        elif test not in complete:
            selected[test] = "not measured completely in the map"
        elif test in why:
            selected[test] = why[test]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ref", nargs="?", help="git ref to diff against (e.g. master); with --train, the train's base")
    parser.add_argument("--train", action="store_true", help="select `train_preflight`'s files")
    parser.add_argument("--map", metavar="MAP", help="select by the dependency map MAP (`map_select`), with reasons; "
                                                     "a MAP or OUT named *.gz is gzip-compressed")
    parser.add_argument("--merge", nargs="+", metavar="FILE", help="OUT MAP...: write the MAPs' union to OUT")
    args = parser.parse_args()
    if args.merge:
        out, *maps = args.merge
        write_map(out, merge([read_map(m) for m in maps]))
        return
    if args.map:
        selected = map_select(read_map(args.map))
        for test, reason in selected.items():
            print(f"{test}  {reason}")
        print(f"{len(selected)} of {len(Graph().tests())} test files")
        return
    if args.ref is None:
        parser.error("give a ref, --map or --merge")
    graph = Graph()
    selected = train_preflight(graph, args.ref) if args.train else graph.select(changed_since(args.ref))
    print("\n".join(selected))
    print(f"{len(selected)} of {len(graph.tests())} test files")


if __name__ == "__main__":
    main()
