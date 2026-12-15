"""Change-based test selection: the test files whose static import closure reaches a changed module, plus
`tests/test_behaviour_dump.py`.

    python tools/affected.py [BASE [HEAD]] [--seconds] [--pytest]

BASE defaults to the merge-base of HEAD with origin/master, HEAD to the working tree. Stdout is the selected test files,
one per line, or the single line `tests` when every test file is selected. Import it as `from tools import affected`:
`selected(base, head)` returns that list (`head` None is the working tree).

A changed `.py` file under `tensor_engine/`, `tools/` or `tests/` selects the test files importing it, directly or
through other modules (function-local imports count). A dynamic import (`importlib.import_module` and the like) selects
the whole package it can reach. The graphs of the base and the head tree are united, so a deleted or renamed module
still selects its old importers; an added module nobody imports selects only the dump. Any other change (data, Lean,
generated or build files, a `conftest.py`, `tests/__init__.py`, a `.py` outside those directories) selects every test.
Tests reading `.py` source as data, not importing it, are covered only by the full-suite backstop (once per train and at
release).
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
DYNAMIC_IMPORTS = {"import_module", "__import__", "run_module", "iter_modules", "walk_packages"}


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


def hint(argument, aliases):
    """The package a dynamic import's argument points at: its literal prefix (`"."` is the file's own package), the
    module its base name was imported as, else "" (the file's top-level package)."""
    if isinstance(argument, ast.JoinedStr) and argument.values and isinstance(argument.values[0], ast.Constant):
        return argument.values[0].value
    if isinstance(argument, ast.BinOp) and isinstance(argument.op, ast.Add) and isinstance(argument.left, ast.Constant):
        return argument.left.value
    while isinstance(argument, ast.Attribute):
        argument = argument.value
    return aliases.get(argument.id, "") if isinstance(argument, ast.Name) else ""


class Facts:
    """What one file's source says about its dependencies, independent of the tree."""

    def __init__(self, source):
        self.imports, self.dynamic = [], []      # imports: (level, module, names)
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            self.dynamic = [""]       # unparsable: depends on its whole package
            return
        aliases, calls = {}, []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.imports += [(0, alias.name, ()) for alias in node.names]
                aliases.update({alias.asname or alias.name.split(".")[0]: alias.name if alias.asname
                                else alias.name.split(".")[0] for alias in node.names})
            elif isinstance(node, ast.ImportFrom):
                self.imports.append((node.level, node.module, tuple(alias.name for alias in node.names)))
                if not node.level:
                    aliases.update({alias.asname or alias.name: f"{node.module}.{alias.name}" for alias in node.names})
            elif isinstance(node, ast.Call):
                func = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                if func in DYNAMIC_IMPORTS:
                    calls.append(node.args[0] if node.args else None)
        for call in calls:
            if isinstance(call, ast.Constant) and isinstance(call.value, str) and not call.value.startswith("."):
                self.imports.append((0, call.value, ()))
            else:
                self.dynamic.append(hint(call, aliases) if call is not None else "")


class Graph:
    """The importers of each file of a tree: `readers[path]` are the Python files importing `path`."""

    def __init__(self, tree, parsed):
        self.tree = tree
        self.readers = defaultdict(set)
        for path, source in tree.sources().items():
            if (path, source) not in parsed:
                parsed[path, source] = Facts(source)
            for dep in self._imports(path, parsed[path, source]):
                self.readers[dep].add(path)

    def _resolve(self, dotted, near):
        """The repo files a dotted module name reaches: each package's `__init__` on the way and the module itself."""
        found = set()
        for base in ("", near):
            prefix = base
            for position, part in enumerate(dotted.split(".")):
                prefix = f"{prefix}/{part}".lstrip("/")
                if f"{prefix}/__init__.py" in self.tree.files:
                    found.add(f"{prefix}/__init__.py")
                elif position == len(dotted.split(".")) - 1 and f"{prefix}.py" in self.tree.files:
                    found.add(f"{prefix}.py")
                elif prefix not in self.tree.dirs:
                    break
        return found

    def _package(self, target, path):
        """The Python files a dynamic import's `hint` may load: the package it names, else the file's own."""
        near = path.rpartition("/")[0]
        if target.startswith("."):
            package = near
        elif target:
            parts = target.strip(".").split(".")
            reached = (self._resolve(".".join(parts[:end]), near) for end in range(len(parts), 0, -1))
            found = next((files for files in reached if files), set())
            packages = [file.removesuffix("/__init__.py") for file in found if file.endswith("/__init__.py")]
            if not packages:
                return found
            package = max(packages, key=len)       # the innermost package the name reaches
        else:
            package = path.split("/")[0]
        return {file for file in self.tree.python if file.startswith(package + "/")}

    def _imports(self, path, facts):
        """The files `path` imports (anywhere in its source) or can load dynamically."""
        near, deps = path.rpartition("/")[0], set()
        for level, module, imported in facts.imports:
            if level:
                base = near.split("/")[:len(near.split("/")) - level + 1]
                module = ".".join(base + ([module] if module else []))
            targets = [module] if module else []
            targets += [f"{module}.{name}" if module else name for name in imported if name != "*"]
            for dotted in targets:
                deps |= self._resolve(dotted, "" if level else near)
        for target in facts.dynamic:
            deps |= self._package(target, path)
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
    reached = set().union(*(Graph(tree, parsed).affected(changed) for tree in trees)) & trees[1].files
    suite = {path for path in trees[1].files if re.fullmatch(r"tests/test_[^/]*\.py", path)}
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
