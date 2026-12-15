"""Change-based test selection: the test files whose static import closure reaches a changed module, plus
`tests/test_behaviour_dump.py`.

    python tools/affected.py [BASE [HEAD]] [--seconds] [--pytest]

BASE defaults to the merge-base of HEAD with origin/master, HEAD to the working tree. Stdout is the selected test files,
one per line, or the single line `tests` when every test file is selected. Import it as `from tools import affected`:
`selected(base, head)` returns that list (`head` None is the working tree).

A changed `.py` file under `tensor_engine/`, `tools/` or `tests/` selects the test files importing it, directly or
through other modules (function-local imports count; a directory without `__init__.py` is a package). A dynamic import
(`importlib.import_module`, `__import__`, `runpy`, `pkgutil` walks, `importlib.util.spec_from_*`) reaches the package
its literal prefix names, and every repo `.py` file when its target is computed. A `from pkg import *` reaches the
submodules in a literal `__all__`, else all of them. A string constant naming a repo `.py` file (its path, a path ending
with it, or its basename) or a repo module (dotted) is an edge too: that covers code run in a child process. The graphs
of the base and the head tree are united, so a deleted or renamed module still selects its old importers; an added
module nobody imports selects only the dump. A change reaching a `conftest.py` or `tests/__init__.py` (loaded by every
test process) selects every test, as does any other change (data, Lean, generated or build files, a `.py` outside those
directories). File reads are not tracked: source read as data under a computed path is covered only by the full-suite
backstop (once per train and at release).
"""
import argparse
import ast
import functools
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALWAYS = "tests/test_behaviour_dump.py"
SOURCE_DIRS = ("tensor_engine/", "tools/", "tests/")
NAMED_IMPORTS = {"import_module", "__import__", "run_module"}      # callables taking a module name
COMPUTED_IMPORTS = {"iter_modules", "walk_packages", "run_path", "spec_from_file_location", "spec_from_loader"}
SUITE = re.compile(r"tests/(?:.*/)?test_[^/]*\.py")
STRING = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*|.*\.py")      # a string that can name a module or a `.py` file


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def names(output):
    return {name for name in output.decode().split("\0") if name}


class Tree:
    """The files of a revision (`rev`) or of the working tree (None), and the contents of its Python files."""

    def __init__(self, root, rev):
        self.root, self.rev = root, rev
        if rev is None:
            listed = names(git(root, "ls-files", "-co", "--exclude-standard", "-z"))
            self.files = {name for name in listed if (root / name).is_file()}
        else:
            self.files = names(git(root, "ls-tree", "-r", "-z", "--name-only", rev))
        self.dirs = {parent for name in self.files for parent in ancestors(name)}
        self.python = sorted(name for name in self.files if name.endswith(".py"))

    @functools.cache
    def sources(self):
        """{Python file: contents}."""
        if self.rev is None:
            return {name: (self.root / name).read_bytes() for name in self.python}
        request = "".join(f"{self.rev}:{name}\n" for name in self.python).encode()
        out = subprocess.run(["git", "cat-file", "--batch"], cwd=self.root, input=request, check=True,
                             capture_output=True).stdout
        sources, at = {}, 0
        for name in self.python:
            end = out.index(b"\n", at)
            size = int(out[at:end].split()[2])
            sources[name], at = out[end + 1:end + 1 + size], end + size + 2
        return sources


def ancestors(path):
    parts = path.split("/")
    return ["/".join(parts[:end]) for end in range(len(parts) - 1, 0, -1)]


def dotted_of(path):
    """The module name of a repo `.py` file."""
    return path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def literal_prefix(node):
    """(the string `node` starts with, whether that is all of it); (None, False) when it starts with a computed
    part."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, True
    if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
        return node.values[0].value, False
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, exact = literal_prefix(node.left)
        if left is None or not exact:
            return left, False
        right, exact = literal_prefix(node.right)
        return left + (right or ""), exact
    return None, False


def exports(tree):
    """The names of a literal `__all__` (a list or tuple of strings) assigned once at module level, else None."""
    found = [node for node in tree.body if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign))
             and any(isinstance(target, ast.Name) and target.id == "__all__"
                     for target in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
    if len(found) != 1 or not isinstance(found[0], ast.Assign) or not isinstance(found[0].value, (ast.List, ast.Tuple)):
        return None
    items = found[0].value.elts
    if not all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in items):
        return None
    return tuple(item.value for item in items)


class Facts:
    """What one file's source says about its dependencies, independent of the tree."""

    def __init__(self, path, source):
        self.path = path
        self.imports, self.dynamic, self.strings = [], [], set()      # imports: (level, module, names)
        self.exports = None
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            self.dynamic = [None]       # unparsable: depends on every file
            return
        bound, calls = {}, []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.imports += [(0, alias.name, ()) for alias in node.names]
                bound.update({alias.asname or alias.name.split(".")[0]: alias.name if alias.asname
                              else alias.name.split(".")[0] for alias in node.names})
            elif isinstance(node, ast.ImportFrom):
                self.imports.append((node.level, node.module, tuple(alias.name for alias in node.names)))
                if not node.level:
                    bound.update({alias.asname or alias.name: f"{node.module}.{alias.name}" for alias in node.names})
            elif isinstance(node, ast.Call):
                calls.append(node)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and STRING.fullmatch(node.value):
                self.strings.add(node.value)
        for call in calls:
            self._call(call, bound)
        self.exports = exports(tree)

    def _call(self, call, bound):
        func, chain = call.func, []
        while isinstance(func, ast.Attribute):
            chain.append(func.attr)
            func = func.value
        if chain:
            name = chain[0]
        elif isinstance(func, ast.Name):
            name = bound.get(func.id, func.id).rpartition(".")[2]
        else:
            return

        def argument(index, keyword):
            found = [kw.value for kw in call.keywords if kw.arg == keyword]
            return call.args[index] if len(call.args) > index else found[0] if found else None

        if name == "import_module":
            self._named(argument(0, "name"), argument(1, "package"))
        elif name == "run_module":
            self._named(argument(0, "mod_name"))
        elif name == "__import__":
            level = argument(4, "level")
            if level is not None and not (isinstance(level, ast.Constant) and level.value == 0):
                self.dynamic.append(None)
            else:
                self._named(argument(0, "name"), None, argument(3, "fromlist"))
        elif name in COMPUTED_IMPORTS:
            self.dynamic.append(None)

    def _package(self, node):
        """The package name a relative dynamic import is relative to, when `node` states it."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        own = dotted_of(self.path)
        if isinstance(node, ast.Name) and node.id == "__name__":
            return own
        if isinstance(node, ast.Name) and node.id == "__package__":
            return own if self.path.endswith("__init__.py") else own.rpartition(".")[0]
        return None

    def _named(self, name, package=None, fromlist=None):
        """Record a dynamic import of module `name`: an import when it is a literal, else the prefix it can reach."""
        prefix, exact = literal_prefix(name)
        if prefix is not None and prefix.startswith("."):
            base = self._package(package)
            level = len(prefix) - len(prefix.lstrip("."))
            parts = base.split(".") if base else []
            prefix = None if level > len(parts) else ".".join(parts[:len(parts) - level + 1] + [prefix.lstrip(".")])
        if not prefix:
            self.dynamic.append(None)
        elif not exact:
            self.dynamic.append(prefix)
        elif fromlist is None or isinstance(fromlist, ast.Constant) and fromlist.value is None:
            self.imports.append((0, prefix, ()))
        elif isinstance(fromlist, (ast.List, ast.Tuple)) and all(
                isinstance(item, ast.Constant) and isinstance(item.value, str) for item in fromlist.elts):
            self.imports.append((0, prefix, tuple(item.value for item in fromlist.elts)))
        else:
            self.dynamic.append(prefix + ".")


class Graph:
    """The importers of each file of a tree: `readers[path]` are the Python files importing `path`."""

    def __init__(self, tree, parsed):
        self.tree = tree
        self.paths = set(tree.python)
        self.facts = {}
        for path, source in tree.sources().items():
            if (path, source) not in parsed:
                parsed[path, source] = Facts(path, source)
            self.facts[path] = parsed[path, source]
        self.modules = {dotted_of(path) for path in tree.python}
        self.basenames = defaultdict(set)
        for path in tree.python:
            self.basenames[path.rpartition("/")[2]].add(path)
        self.readers = defaultdict(set)
        for path, facts in self.facts.items():
            for dep in self._imports(path, facts):
                self.readers[dep].add(path)

    def _walk(self, dotted, near):
        """(the repo files a dotted module name reaches: each package's `__init__` on the way and the module itself,
        the directories it names). A directory is a package with or without an `__init__.py`."""
        found, packages = set(), set()
        parts = dotted.split(".")
        for base in {"", near}:
            prefix = base
            for position, part in enumerate(parts):
                prefix = f"{prefix}/{part}".lstrip("/")
                last = position == len(parts) - 1
                if f"{prefix}/__init__.py" in self.tree.files:
                    found.add(f"{prefix}/__init__.py")
                if last and f"{prefix}.py" in self.tree.files:
                    found.add(f"{prefix}.py")
                if prefix not in self.tree.dirs:
                    break
                if last:
                    packages.add(prefix)
        return found, packages

    def _under(self, packages):
        return {file for file in self.tree.python if file.startswith(tuple(f"{package}/" for package in packages))}

    def _dynamic(self, prefix, near):
        """The files a dynamic import with literal `prefix` may load: the package its longest resolvable part names,
        every file when the prefix is None or names nothing."""
        parts = (prefix or "").strip(".").split(".") if prefix else []
        for end in range(len(parts), 0, -1):
            found, packages = self._walk(".".join(parts[:end]), near)
            if found or packages:
                return found | self._under(packages)
        return set(self.tree.python)

    def _star(self, module, near):
        """The submodules `from module import *` can bind: those in the package's literal `__all__`, else all."""
        found, packages = self._walk(module, near)
        for package in packages:
            names = self.facts[f"{package}/__init__.py"].exports if f"{package}/__init__.py" in self.facts else None
            if names is None:
                found |= self._under([package])
            for name in names or ():
                found |= self._walk(f"{module}.{name}", near)[0]
        return found

    def _spawned(self, text):
        """The files a string constant names: a repo `.py` path (or one ending with it), a basename, a module."""
        found = set()
        if text.endswith(".py"):
            parts = text.split("/")
            found |= {tail for tail in ("/".join(parts[start:]) for start in range(len(parts))) if tail in self.paths}
            found |= self.basenames.get(text, set())
        if text in self.modules:
            found |= self._walk(text, "")[0]
        return found

    def _imports(self, path, facts):
        """The files `path` imports (anywhere in its source), can load dynamically or names in a string."""
        near, deps = path.rpartition("/")[0], set()
        for level, module, imported in facts.imports:
            if level:
                base = near.split("/")[:len(near.split("/")) - level + 1]
                module = ".".join(base + ([module] if module else []))
            where = "" if level else near
            targets = [module] if module else []
            targets += [f"{module}.{name}" if module else name for name in imported if name != "*"]
            for dotted in targets:
                deps |= self._walk(dotted, where)[0]
            if "*" in imported:
                deps |= self._star(module, where)
        for prefix in facts.dynamic:
            deps |= self._dynamic(prefix, near)
        for text in facts.strings:
            deps |= self._spawned(text)
        return deps

    def affected(self, changed):
        """The files `changed` reaches through importers, itself included."""
        seen, queue = set(), list(changed)
        while queue:
            path = queue.pop()
            if path not in seen:
                seen.add(path)
                queue += self.readers.get(path, ())
        return seen


def covered(path):
    """Whether the import graph decides what a change to `path` affects."""
    return path.endswith(".py") and path.startswith(SOURCE_DIRS)


def loaded(path):
    """Whether every test process runs `path`."""
    return path == "tests/__init__.py" or f"/{path}".endswith("/conftest.py")



    """Whether the import graph decides what a change to `path` affects."""
    name = path.rsplit("/", 1)[-1]
    return (path.endswith(".py") and path.startswith(SOURCE_DIRS) and name != "conftest.py"
            and not (path.startswith("tests/") and name == "__init__.py"))


def selected(base, head=None, root=ROOT):
    """The test files to run for the change from `base` to `head` (None: the working tree), or ["tests"]."""
    mergebase = git(root, "merge-base", base, head or "HEAD").decode().strip()
    changed = names(git(root, "diff", "--name-only", "--no-renames", "-z", mergebase, *([head] if head else [])))
    if head is None:
        changed |= names(git(root, "ls-files", "-o", "--exclude-standard", "-z"))
    if not all(map(covered, changed)):
        return ["tests"]
    trees = [Tree(root, mergebase), Tree(root, head)]
    parsed = {}
    reached = set().union(*(Graph(tree, parsed).affected(changed) for tree in trees))
    if any(map(loaded, reached)):
        return ["tests"]
    suite = {path for path in trees[1].files if SUITE.fullmatch(path)}
    tests = reached & suite
    return ["tests"] if suite <= tests else sorted(tests | {ALWAYS})


def seconds(files):
    """The selected units' projected `-n 14` makespan and the full suite's, as `tests/test_file_times.py` computes
    it."""
    sys.path.insert(0, str(ROOT))
    from tests.schedule import (FILE_MEMORY, FILE_TIMES, MARGIN_GIB, REFERENCE_GIB, WORKERS, file_of, projected_run,
                                read)
    times, memory = read(FILE_TIMES), read(FILE_MEMORY)

    def run(keep):
        part = {"seconds": {unit: row for unit, row in times["seconds"].items() if keep(unit)}}
        units = {unit: row for unit, row in memory["units"].items() if unit in part["seconds"]}
        return projected_run(part, {**memory, "units": units}, WORKERS, REFERENCE_GIB - MARGIN_GIB)[0]

    chosen = set(files)
    whole = files == ["tests"]
    return run(lambda unit: whole or file_of(unit) in chosen), run(lambda unit: True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("base", nargs="?")
    parser.add_argument("head", nargs="?")
    parser.add_argument("--seconds", action="store_true")
    parser.add_argument("--pytest", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    base = args.base or git(ROOT, "merge-base", "origin/master", args.head or "HEAD").decode().strip()
    files = selected(base, args.head)
    print("\n".join(files))
    if args.seconds:
        part, full = seconds(files)
        print(f"projected -n 14: {part:.0f} s of {full:.0f} s")
    if args.pytest:
        print("python -m pytest -n 14 --dist loadfile --basetemp=<dir> " + " ".join(files))


if __name__ == "__main__":
    main()
