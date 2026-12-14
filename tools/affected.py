"""Change-based test selection: the test files whose dependencies intersect a diff, plus `tests/test_behaviour_dump.py`.

    python tools/affected.py [BASE [HEAD]] [--seconds] [--pytest]

BASE defaults to the merge-base of HEAD with origin/master, HEAD to the working tree. Stdout is the selected test files,
one per line, or the single line `tests` when every test file is selected. Import it as `from tools import affected`:
`selected(base, head)` returns that list (`head` None is the working tree).

Dependencies are the sources a test reads: module-level imports of the head tree, plus what a full run recorded
(`tests/file_reads.json`, `--record-reads` in `tests/read_stamp.py`, each test file in a process of its own): the
reads its process and their descendants made (executed imports, opens, listings; evidence for that file alone) and,
for every module it reaches, what that module's body read on import. A listing matters only to a file added or removed
in that directory. Files whose blob differs from the
record's, and test files with a skipped, failed, xfailed or deselected item in the recording run, also contribute their
full static edges (function-local imports, string constants naming a repo module or path, dynamic imports reaching a
package), and so does every file these reach, with the reads its code made in the recording (whichever test ran it). The graphs of the base and the head tree are united, so a deleted file still selects its old dependants.
With a complete record a changed file nothing reads is read by no test: it selects only the behaviour dump, except
`READ_BEFORE_RECORDING` (read before the hook installs), any `conftest.py` and the core's inputs (read through
`tensor_engine/core.py`).
Without a record an unread data file selects every test. The remaining limit: a stat-only probe of a path (`exists`,
`stat`) is no read, so a test whose only use of a file is its existence is not selected when it appears.
"""
import argparse
import ast
import functools
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALWAYS = "tests/test_behaviour_dump.py"
RECORD = "tests/file_reads.json"
# read before any hook installs
READ_BEFORE_RECORDING = ("pyproject.toml", "setup.py", "pytest.ini", "setup.cfg", "tox.ini")
CONFTEST = "conftest.py"        # one anywhere (added, say) changes what pytest collects
CORE_LIBRARY = "tensor_engine/core.py"
TEST_ROOTS = ("tests/conftest.py", "tests/__init__.py")
DYNAMIC_IMPORTS = {"import_module", "__import__", "run_module", "iter_modules", "walk_packages"}
# pytest modules: only an `import` statement depends on one, never a literal or a package
ENTRY_POINTS = "tests/test_"
DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
IMPORT_WORD = re.compile(r"\b(?:from|import)\s+([A-Za-z_]\w*)")
PATH_TOKEN = re.compile(r"[\w.\-]+(?:/[\w.\-]+)+/?")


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

    def read(self, name):
        """A file's contents, or None where it does not exist."""
        if self.rev is None:
            return (self.root / name).read_bytes() if name in self.files else None
        return git(self.root, "show", f"{self.rev}:{name}") if name in self.files else None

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
    """The package a dynamic import's argument points at: its literal prefix (`"." ` is the file's own package), the
    module its base name was imported as, else "" (the file's top-level package)."""
    if isinstance(argument, ast.JoinedStr) and argument.values and isinstance(argument.values[0], ast.Constant):
        return argument.values[0].value
    if isinstance(argument, ast.BinOp) and isinstance(argument.op, ast.Add) and isinstance(argument.left, ast.Constant):
        return argument.left.value
    while isinstance(argument, ast.Attribute):
        argument = argument.value
    return aliases.get(argument.id, "") if isinstance(argument, ast.Name) else ""


def module_level(tree):
    """The ids of the statements that run when a module is imported: everything but function and lambda bodies."""
    found, stack = set(), [tree]
    while stack:
        node = stack.pop()
        found.add(id(node))
        stack += [child for child in ast.iter_child_nodes(node)
                  if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))]
    return found


class Facts:
    """What one file's source says about its dependencies, independent of the tree."""

    def __init__(self, source):
        self.imports, self.strings, self.dynamic = [], set(), []      # imports: (module level, level, module, names)
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            self.dynamic = [""]       # unparsable: depends on its whole package
            return
        top = module_level(tree)
        docstrings, aliases, calls = set(), {}, []    # walk is breadth-first: a docstring is marked before it is seen
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.body and isinstance(node.body[0], ast.Expr):
                    docstrings.add(id(node.body[0].value))
            elif isinstance(node, ast.Import):
                self.imports += [(id(node) in top, 0, alias.name, ()) for alias in node.names]
                aliases.update({alias.asname or alias.name.split(".")[0]: alias.name if alias.asname
                                else alias.name.split(".")[0] for alias in node.names})
            elif isinstance(node, ast.ImportFrom):
                names = tuple(alias.name for alias in node.names)
                self.imports.append((id(node) in top, node.level, node.module, names))
                if not node.level:
                    aliases.update({alias.asname or alias.name: f"{node.module}.{alias.name}" for alias in node.names})
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                self.strings.add(node.value)
            elif isinstance(node, ast.Call):
                func = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                first = node.args[0] if node.args else None
                if func in DYNAMIC_IMPORTS and not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                    calls.append(first)
        self.dynamic = [hint(call, aliases) for call in calls]


class Graph:
    """Dependencies of a tree's Python files: exact paths (`deps`), directories read whole (`reads`) and directories
    listed (`listed`: only a file added or removed there matters). `recorded` is the record (`tests/read_stamp.py`; a
    directory read ends in "/", a whole tree in "/**"): a test file reads its run's and the session's reads, a module
    its body's. A file in `stale` (None: every file) is not covered by it, so it and every file it reaches also get
    their function-local imports, literal claims, dynamic imports and the reads their code made."""

    def __init__(self, tree, parsed, recorded, stale):
        self.tree = tree
        self.deps, self.reads, self.listed, self.strings = {}, {}, {}, {}
        facts = {}
        for path, source in tree.sources().items():
            if (path, source) not in parsed:
                parsed[path, source] = Facts(source)
            facts[path] = parsed[path, source]
        edges, runs, session, code = (recorded.get(name, {}) for name in ("edges", "runs", "session", "code"))
        full, static = ({*tree.sources()} if stale is None else set(stale)), {}
        pending = list(full)
        while pending:
            # a branch the record never ran may be live in a changed caller: what a stale file reaches is stale, with
            # what its code read when any test ran it
            path = pending.pop()
            if path in facts:
                deps, reads = self._static(path, facts[path])
                ran = code.get(path, ())
                static[path] = (deps | {read for read in ran if not read.endswith(("/", "**"))},
                                reads | {read.removesuffix("**").rstrip("/") for read in ran if read.endswith("**")})
                for reached in static[path][0] - full:
                    full.add(reached)
                    pending.append(reached)
        for path in facts:
            deps, reads = self._imports(path, facts[path], False)
            test = path.startswith("tests/test_")
            recorded = (*edges.get(path, ()), *runs.get(path, ()), *(session if test else ()))
            deps |= {read for read in recorded if not read.endswith(("/", "**"))}
            reads |= {read.removesuffix("**").rstrip("/") for read in recorded if read.endswith("**")}
            self.listed[path] = {read.rstrip("/") or "." for read in recorded if read.endswith("/")}
            if path in static:
                self.listed[path] |= {read.rstrip("/") or "." for read in code.get(path, ()) if read.endswith("/")}
            if path in static:
                self.strings[path] = facts[path].strings
                deps, reads = deps | static[path][0], reads | static[path][1]
            if test:
                deps |= set(TEST_ROOTS) & tree.files
            self.deps[path], self.reads[path] = deps, reads
        self.exact, self.dirs, self.lists = defaultdict(set), defaultdict(set), defaultdict(set)
        for path in self.deps:
            for index, targets in ((self.exact, self.deps), (self.dirs, self.reads), (self.lists, self.listed)):
                for target in targets[path]:
                    index[target].add(path)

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
            package = next((file.removesuffix("/__init__.py") for file in found if file.endswith("/__init__.py")), None)
            if package is None:
                return found
        else:
            package = path.split("/")[0]
        return {file for file in self.tree.python if file.startswith(package + "/")}

    def _static(self, path, facts):
        """All a file's source can reach: every import, literal claim and dynamic import."""
        deps, _ = self._imports(path, facts, True)
        more_deps, reads = self._literals(path, facts)
        return deps | more_deps, reads

    def _imports(self, path, facts, full):
        near, deps = path.rpartition("/")[0], set()
        for top, level, module, imported in facts.imports:
            if not (top or full):
                continue
            if level:
                base = near.split("/")[:len(near.split("/")) - level + 1]
                module = ".".join(base + ([module] if module else []))
            targets = [module] if module else []
            targets += [f"{module}.{name}" if module else name for name in imported if name != "*"]
            for dotted in targets:
                deps |= self._resolve(dotted, "" if level else near)
        return deps, set()

    def _literals(self, path, facts):
        """Edges from string constants naming a repo path or module, and from dynamic imports."""
        tree, near = self.tree, path.rpartition("/")[0]
        weak, reads = set(), set()
        for string in facts.strings:
            for token in [string.strip("/")] + [t.removeprefix("./").strip("/") for t in PATH_TOKEN.findall(string)]:
                if token in tree.files:
                    weak.add(token)
                elif token in tree.dirs and "/" in token:      # a bare directory name is no read of it
                    reads.add(token)
            for token in DOTTED.findall(string) + IMPORT_WORD.findall(string):
                parts = token.split(".")
                for end in range(len(parts), 0, -1):
                    if found := self._resolve(".".join(parts[:end]), near):
                        weak |= found
                        break
        for target in facts.dynamic:
            weak |= self._package(target, path)
        return {file for file in weak if not file.startswith(ENTRY_POINTS)}, reads


    def readers(self, path, listing):
        """The Python files depending on `path`; `listing`: it was added or removed, which a listing of any directory
        above it sees."""
        above = [*ancestors(path), "."]
        found = self.exact.get(path, set()) | set().union(*(self.dirs.get(parent, set()) for parent in ["", *above]))
        return found | set().union(*(self.lists.get(parent, set()) for parent in above)) if listing else found

    def claimed(self, path, listing):
        """The Python files reading `path` by an edge, or holding it (its repo-relative path or exact basename) as a
        string constant."""
        names = {path, path.rsplit("/", 1)[-1]}
        return {file for file, strings in self.strings.items() if names & strings} | self.readers(path, listing)

    def affected(self, changed, membership):
        """The files `changed` reaches, `membership` being the changed files added or removed."""
        seen, queue = set(), list(changed)
        for path in changed:
            queue += self.claimed(path, path in membership)
        while queue:
            path = queue.pop()
            if path not in seen:
                seen.add(path)
                queue += self.readers(path, path in membership)
        return seen


def selected(base, head=None, root=ROOT, record=None):
    """The test files to run for the change from `base` to `head` (None: the working tree), or ["tests"]; `record`
    names a record file to use in place of the head tree's."""
    mergebase = git(root, "merge-base", base, head or "HEAD").decode().strip()
    fields = git(root, "diff", "--name-status", "--no-renames", "-z", mergebase, *([head] if head else [])).decode()
    fields = fields.split("\0")
    changed = set(fields[1::2])
    membership = {name for code, name in zip(fields[0::2], fields[1::2]) if code in ("A", "D")}
    if head is None:
        untracked = names(git(root, "ls-files", "-o", "--exclude-standard", "-z"))
        changed, membership = changed | untracked, membership | untracked
    return select(changed, root, mergebase, head, record, membership)


def load_record(tree, record):
    """The recording `record` (a file) or else the tree's `RECORD` holds, or None."""
    text = Path(record).read_bytes() if record else tree.read(RECORD)
    return None if text is None else json.loads(text)


def blob(data):
    """The git blob hash of a file's contents."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def core_inputs(trees):
    """The paths the core library is built from in any of `trees` (a path ending in "/" is a directory prefix)."""
    from tools import build_core
    return set().union(
        *(build_core.inputs(lambda path, tree=tree: (tree.read(path) or b"").decode()) for tree in trees))


def select(changed, root, mergebase, head, record=None, membership=frozenset()):
    """`selected` for a given set of changed paths, those in `membership` added or removed."""
    trees = [Tree(root, mergebase), Tree(root, head)]
    inputs = core_inputs(trees)
    built = {path for path in changed if path in inputs or any(path.startswith(i) for i in inputs if i.endswith("/"))}
    changed = changed | ({CORE_LIBRARY} if built else set())
    recorded = load_record(trees[1], record)
    parsed, graphs = {}, []
    for tree in trees:
        stale = None if recorded is None else {path for path, source in tree.sources().items()
                                               if recorded["blobs"].get(path) != blob(source)}
        stale = None if stale is None else stale | set(recorded["unrun"]) | changed
        graphs.append(Graph(tree, parsed, recorded or {}, stale))
    if changed & set(READ_BEFORE_RECORDING) or any(path.rsplit("/", 1)[-1] == CONFTEST for path in changed):
        return ["tests"]
    if recorded is None and any(not path.endswith(".py") and path not in built
                                and not any(graph.claimed(path, path in membership) for graph in graphs)
                                for path in changed):
        return ["tests"]
    reached = set().union(*(graph.affected(changed, membership) for graph in graphs)) & trees[1].files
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
