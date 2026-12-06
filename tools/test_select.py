"""The test files a change can affect: those whose static import closure holds a changed file.

A merge runs the files it selects (pytest `--changed-since`), with each `on_change` test kept only when the change
`touches` its own file or key paths; the full suite runs at release (cross-file state is not an edge). Also a merge
train's preflight (`--train`, `train_preflight`).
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
import re
import subprocess
from pathlib import Path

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
        self.edges, self.opaque = {}, set()
        for rel in files:     # only the `__init__` trees are kept: keeping every tree makes the garbage collector the cost
            source = (root / rel).read_text(encoding="utf-8")
            self.edges[rel], opaque = self._scan(rel, trees.get(rel) or ast.parse(source, rel), source.splitlines())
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


def touches(paths, changed) -> bool:
    """Whether a changed file is one of ``paths`` or lies under one ending in '/' (an on-change test's key)."""
    return any(file == path or path.endswith("/") and file.startswith(path) for file in changed for path in paths)


def train_preflight(graph: Graph, base: str, root: Path = ROOT) -> list[str]:
    """The test files to run before committing an incoming squash onto a merge train (the working tree's changes since
    HEAD, staged or not): among those the incoming change can affect, the ones it or the train's net diff since
    ``base`` touched. On the combined tree they catch an earlier PR's tests broken by the incoming change, and the
    reverse. An incoming file outside the graph (a doc, a golden) reaches every test, so then every touched one runs."""
    incoming = changed_since("HEAD", root)
    touched = incoming | set(_git(root, "diff", "--name-only", "--no-renames", base, "HEAD"))
    return [test for test in graph.select(incoming) if test in touched]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ref", help="git ref to diff against (e.g. master); with --train, the train's base")
    parser.add_argument("--train", action="store_true", help="select `train_preflight`'s files")
    args = parser.parse_args()
    graph = Graph()
    selected = train_preflight(graph, args.ref) if args.train else graph.select(changed_since(args.ref))
    print("\n".join(selected))
    print(f"{len(selected)} of {len(graph.tests())} test files")


if __name__ == "__main__":
    main()
