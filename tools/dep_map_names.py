"""The map rule below a module's level: what a change to top-level code changes, by name, and what names a test file's
executed code reads (`tools/dep_map.py`).

A module's top-level statements are *units* (an import of several names is one per name; a docstring is one, binding
`__doc__`). A unit is *binding-only* when running it can do nothing but bind its names or raise: its expressions are
literals, names, attribute reads, operators, subscripts, displays, comprehensions, lambdas and calls of `PURE`
callables (their key functions too); its decorators are such calls or names; a class has no keywords, no base in
`Index.hooked`, and its body's units with effects are its own (`effects_of`). Comparing two versions (`compare`):
- a name whose binding units (skeletons: function bodies and docstrings left out) differ is changed; a class with an
  unchanged header compares its body's units as attributes, and a class that is not *plain* (`Index.plain`) changes
  its name too; a changed dunder or annotated attribute changes the class's name;
- a difference in the parts with effects, in the order of the common units or in the `__future__` features is a change
  *with effects* of the module;
- a change in what the module imports, or in what order, records the moved modules with effects (`Index.loud`, lazy
  packages' exports included) and the moved submodules (an attribute of their package) for the per-test load-order
  check.
A change flows through the top-level code of every module (`flow`): a unit reading a changed name (a class body's own
names are attributes) changes what it binds, and its module with effects when it is not binding-only.

A test file reads (`reads`) what its executed functions name: global names, module-qualified (`globals()`, `vars()`,
`dir()`, `locals()`, `eval` and `exec`: all of their module's; an attribute of a name bound to a repository module:
that module's), attribute names and identifier strings (`getdoc` / `cleandoc` read `__doc__`); `__globals__` reads
every module's names, `__dict__` every attribute. A module's and a module-level class body's code runs at import: its
reads are the flow's. The recorder adds the attributes read from repository modules, classes and instances at run time.
"""
import ast
import builtins
import collections
import copy
import sys
from pathlib import Path

PURE = frozenset({  # a call computes its value and does nothing else (its arguments are checked on their own)
    *(f"builtins.{name}" for name in (
        "bool", "int", "float", "complex", "str", "bytes", "tuple", "list", "dict", "set", "frozenset", "range", "len",
        "min", "max", "sum", "abs", "sorted", "reversed", "enumerate", "zip", "isinstance", "issubclass", "any", "all",
        "repr", "property", "staticmethod", "classmethod", "object", "slice", "round", "divmod", "pow", "chr", "ord")),
    "dataclasses.dataclass", "dataclasses.field", "functools.cache", "functools.lru_cache", "functools.partial",
    "functools.cached_property", "functools.total_ordering", "functools.wraps", "fractions.Fraction",
    "collections.namedtuple", "collections.OrderedDict", "collections.defaultdict", "collections.Counter",
    "contextlib.contextmanager", "abc.abstractmethod", "re.compile", "enum.auto", "types.MappingProxyType",
    "pathlib.Path", "pathlib.PurePosixPath", "typing.TypeVar", "typing.NewType", "typing.cast", "typing.overload",
    "pytest.fixture", "pytest.param", "torch.tensor", "torch.zeros", "torch.ones", "torch.eye", "torch.arange",
    "torch.finfo", "torch.iinfo", "torch.device", "numpy.array", "numpy.zeros", "numpy.ones", "numpy.arange",
    "numpy.finfo"})
PURE_MODULES = ("math.", "operator.", "itertools.", "pytest.mark.")     # every callable of these
KEYED = frozenset({"builtins.sorted", "builtins.min", "builtins.max"})  # call their `key`
HOOKS = frozenset({"__init_subclass__", "__set_name__", "__class_getitem__", "__prepare__"})
WHOLE = frozenset({"globals", "vars", "dir", "locals", "eval", "exec"})     # read all names of their module
ATTRS_WHOLE = frozenset({"__dict__"})       # reads every attribute (`vars` / `dir` at run time: the recorder's)
DOC_READERS = frozenset({"__doc__", "getdoc", "cleandoc"})
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)


def module_name(rel: str) -> str:
    parts = Path(rel).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def evaluated(node: ast.AST, class_bodies: bool):
    """The nodes evaluated when ``node`` runs in its scope: a definition contributes its decorators, defaults,
    annotations and bases, not its body (a class body too, unless ``class_bodies``: it runs at definition)."""
    stack = [node]
    while stack:
        child = stack.pop()
        yield child
        if isinstance(child, DEFS):
            args = child.args
            stack += [*child.decorator_list, *args.defaults, *filter(None, args.kw_defaults),
                      *(a.annotation for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg,
                                               args.kwarg] if a is not None and a.annotation is not None),
                      *filter(None, [child.returns])]
        elif isinstance(child, ast.ClassDef):
            stack += [*child.decorator_list, *child.bases, *child.keywords, *(child.body if class_bodies else ())]
        elif isinstance(child, ast.Lambda):
            stack += [*child.args.defaults, *filter(None, child.args.kw_defaults)]
        else:
            stack += ast.iter_child_nodes(child)


def docstring(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


class Module:
    """One source: its top-level units, what a name in it stands for, and which of its units are binding-only."""

    def __init__(self, rel: str, source: str, modules: dict[str, str]):
        self.rel, self.modules = rel, modules
        self.tree = ast.parse(source)
        self.package = module_name(rel) if Path(rel).stem == "__init__" else module_name(rel).rpartition(".")[0]
        self.bound = {}     # a top-level name bound by an import -> the dotted name it stands for
        for stmt in self.tree.body:
            for node in evaluated(stmt, class_bodies=False):
                if isinstance(node, ast.Import):
                    self.bound |= {alias.asname or alias.name.partition(".")[0]:
                                   alias.name if alias.asname else alias.name.partition(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    self.bound |= {alias.asname or alias.name: f"{self.absolute(node)}.{alias.name}"
                                   for alias in node.names if alias.name != "*"}
        self.local = set().union(*map(binds, self.tree.body)) - set(self.bound)

    def absolute(self, node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module
        package = self.package.split(".")
        return ".".join([*package[:len(package) - node.level + 1], *filter(None, [node.module])])

    def imported(self, node: ast.Import | ast.ImportFrom, alias: ast.alias) -> list[str]:
        """The dotted modules one alias of an import may load (a `from` import's name may be a submodule)."""
        if isinstance(node, ast.Import):
            return [alias.name]
        return [self.absolute(node), *([f"{self.absolute(node)}.{alias.name}"] if alias.name != "*" else [])]

    def target(self, node: ast.expr) -> str | None:
        """The dotted name a callee stands for (``builtins.X`` for an unbound builtin), or None."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or (node.id in self.local and node.id not in self.bound):
            return None
        if node.id in self.bound:
            head = self.bound[node.id]
        elif hasattr(builtins, node.id):
            head = f"builtins.{node.id}"
        else:
            return None
        return ".".join([head, *reversed(parts)])

    def pure_callee(self, node: ast.expr) -> bool:
        found = self.target(node) or ""
        return found in PURE or found.startswith(PURE_MODULES)

    def pure(self, node: ast.expr | None) -> bool:
        """Whether evaluating ``node`` here only computes its value (or raises)."""
        for sub in evaluated(node, class_bodies=False) if node is not None else ():
            if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)):
                return False
            if isinstance(sub, ast.Call):
                method = isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Constant)
                if not (method or self.pure_callee(sub.func)):
                    return False
                if self.target(sub.func) in KEYED and not all(
                        self.pure(key.value.body) if isinstance(key.value, ast.Lambda) else self.pure_callee(key.value)
                        for key in sub.keywords if key.arg == "key"):
                    return False
        return True

    def decorates(self, node: ast.expr) -> bool:
        """Whether applying the decorator ``node`` only computes a value: a `PURE` callee, a call of one, or a
        class body's own property's `setter` / `getter` / `deleter`."""
        return self.pure(node) and (self.pure_callee(node.func if isinstance(node, ast.Call) else node) or isinstance(
            node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id not in self.bound
            and node.attr in ("setter", "getter", "deleter"))

    def binding_only(self, stmt: ast.stmt, hooked: frozenset[str]) -> bool:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
            return True
        if isinstance(stmt, DEFS):
            return all(self.pure(node) for node in evaluated(stmt, False) if isinstance(node, ast.expr)) and all(
                map(self.decorates, stmt.decorator_list))
        if isinstance(stmt, ast.ClassDef):
            return (not stmt.keywords and not {base_name(b) for b in stmt.bases} & hooked
                    and all(map(self.decorates, stmt.decorator_list)) and all(map(self.pure, stmt.bases))
                    and all(self.binding_only(sub, hooked) for sub in stmt.body))
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            stored = all(isinstance(node, (ast.Name, ast.Tuple, ast.List, ast.Starred, ast.Store))
                         for target in targets for node in ast.walk(target))
            return stored and self.pure(stmt.value) and self.pure(getattr(stmt, "annotation", None))
        if isinstance(stmt, ast.Expr):
            return isinstance(stmt.value, ast.Constant)
        if isinstance(stmt, ast.If):
            return self.pure(stmt.test) and all(self.binding_only(s, hooked) for s in [*stmt.body, *stmt.orelse])
        if isinstance(stmt, ast.Try):
            return all(self.binding_only(s, hooked) for s in [*stmt.body, *stmt.orelse, *stmt.finalbody]) and all(
                self.pure(h.type) and all(self.binding_only(s, hooked) for s in h.body) for h in stmt.handlers)
        return False

    def loads(self, node: ast.AST, class_bodies: bool = True) -> tuple[set[str], set[str]]:
        """What running ``node`` here reads: globals ("file:name"; "file:*" all of a module's: a star import or a
        `WHOLE` call; an attribute of a name bound to a repository module is also that module's global: a local may
        shadow the name) and attribute names."""
        names, attrs = set(), set()
        for sub in evaluated(node, class_bodies):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Load, ast.Del)):
                names.add(f"{self.rel}:{'*' if sub.id in WHOLE else sub.id}")
            elif isinstance(sub, ast.Attribute):
                owner = self.target(sub.value)
                file = self.modules.get(owner) if owner and isinstance(sub.value, (ast.Name, ast.Attribute)) else None
                if file is not None:
                    names.add(f"{file}:{sub.attr}")
                attrs.add(sub.attr)
            elif isinstance(sub, ast.ImportFrom) and (rel := self.modules.get(self.absolute(sub))) is not None:
                names |= {f"{rel}:{alias.name}" for alias in sub.names}
        return names, attrs


def packages(rel: str) -> set[str]:
    """The `__init__` files of ``rel``'s packages (not ``rel``)."""
    return {(parent / "__init__.py").as_posix() for parent in Path(rel).parents if parent.parts} - {rel}


def base_name(node: ast.expr) -> str | None:
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)


def units(module: Module, body: list[ast.stmt], hooked: frozenset[str]):
    """``body``'s units: (statement, skeleton dump, names bound, binding-only). An import is one unit per alias."""
    for index, stmt in enumerate(body):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and not (index == 0 and docstring(stmt)):
            continue    # a bare constant does nothing
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                one = copy.copy(stmt)
                one.names = [alias]
                yield one, ast.dump(one), {alias.asname or alias.name.partition(".")[0]} - {"*"}, True
            continue
        skeleton = copy.deepcopy(stmt)
        for node in ast.walk(skeleton):
            if isinstance(node, DEFS):
                node.body = []
            elif isinstance(node, ast.ClassDef) and node.body and docstring(node.body[0]):
                node.body = node.body[1:]
        yield stmt, ast.dump(skeleton), binds(stmt), module.binding_only(stmt, hooked)


def binds(stmt: ast.stmt) -> set[str]:
    """The names ``stmt`` binds in its namespace."""
    if isinstance(stmt, (*DEFS, ast.ClassDef)):
        return {stmt.name}
    if isinstance(stmt, ast.Expr):
        return {"__doc__"} if docstring(stmt) else set()
    found = set()
    for node in evaluated(stmt, class_bodies=False):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            found.add(node.id)
        elif isinstance(node, (*DEFS, ast.ClassDef)) and node is not stmt:
            found.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            found |= {alias.asname or alias.name.partition(".")[0] for alias in node.names} - {"*"}
        elif isinstance(node, ast.ExceptHandler) and node.name:
            found.add(node.name)
        elif isinstance(node, ast.AnnAssign):
            found.add("__annotations__")
    return found


def docstrings(stmt: ast.stmt) -> list[str | None]:
    """The docstrings of a unit's classes and functions, in order (function bodies are not in a skeleton)."""
    return [ast.get_docstring(node, clean=False) for node in ast.walk(stmt) if isinstance(node, (*DEFS, ast.ClassDef))]


class Delta:
    """What a change of top-level code changes: global names ("file:name"), plain classes' attribute names, the
    qualified names of changed definitions, the modules whose code with effects changed, and per module whose imports
    changed, the modules with effects whose load moved (files, or top packages outside the repository)."""

    def __init__(self):
        self.names, self.attrs, self.defs, self.effects, self.loads = set(), set(), set(), set(), {}


class Index:
    """A tree's repository modules (parsed on demand) for comparing versions and the flow."""

    def __init__(self, files: list[str], read):
        self.files, self.read = sorted(files), read
        self.modules = {module_name(rel): rel for rel in self.files}
        self.parsed = {}
        self._classes = self._hooked = None
        self._imports, self._binding_only, self._reads, self._scopes = {}, {}, {}, {}

    def module(self, rel: str) -> Module | None:
        if rel not in self.parsed:
            try:
                self.parsed[rel] = Module(rel, self.read(rel), self.modules)
            except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
                self.parsed[rel] = None
        return self.parsed[rel]

    def classes(self) -> dict[str, list[tuple[Module, ast.ClassDef]]]:
        """Every repository class by name (module-level and nested)."""
        if self._classes is None:
            self._classes = collections.defaultdict(list)
            for rel in self.files:
                if (module := self.module(rel)) is not None:
                    for node in ast.walk(module.tree):
                        if isinstance(node, ast.ClassDef):
                            self._classes[node.name].append((module, node))
        return self._classes

    def hooked(self) -> frozenset[str]:
        """The names of classes that define a class-creation hook (`HOOKS`) or derive from one."""
        if self._hooked is None:
            found = {name for name, defined in self.classes().items() for _, cls in defined
                     if any(isinstance(s, DEFS) and s.name in HOOKS for s in cls.body)}
            while more := {name for name, defined in self.classes().items() for _, cls in defined
                           if {base_name(b) for b in cls.bases} & found} - found:
                found |= more
            self._hooked = frozenset(found)
        return self._hooked

    def plain(self, module: Module, cls: ast.ClassDef, seen=frozenset()) -> bool:
        """A class whose attributes code outside the repository neither enumerates nor calls by name: no keywords, at
        most `dataclasses.dataclass` decorators, every base a plain repository class."""
        if cls.keywords or any(module.target(d.func if isinstance(d, ast.Call) else d) != "dataclasses.dataclass"
                               for d in cls.decorator_list):
            return False
        return all((found := self.base(module, base)) is not None and id(found[1]) not in seen
                   and self.plain(*found, seen | {id(cls)}) for base in cls.bases)

    def base(self, module: Module, node: ast.expr) -> tuple[Module, ast.ClassDef] | None:
        """The repository's module-level class a base expression stands for (through imports), or None."""
        if isinstance(node, ast.Name) and node.id not in module.bound:
            found = [stmt for stmt in module.tree.body if isinstance(stmt, ast.ClassDef) and stmt.name == node.id]
            return (module, found[-1]) if found else None
        dotted = module.target(node)
        for _ in range(8):     # through re-exports
            owner, _, name = (dotted or "").rpartition(".")
            if (rel := self.modules.get(owner)) is None or (found := self.module(rel)) is None:
                return None
            classes = [stmt for stmt in found.tree.body if isinstance(stmt, ast.ClassDef) and stmt.name == name]
            if classes:
                return found, classes[-1]
            dotted = found.bound.get(name)
        return None

    def imports(self, rel: str) -> set[str]:
        """The repository files a module's top-level code imports, packages' `__init__`s included."""
        if rel not in self._imports:
            module, found = self.module(rel), set()
            for name in self.loaded(rel):
                parts = name.split(".")
                found |= {self.modules[p] for i in range(1, len(parts) + 1)
                          if (p := ".".join(parts[:i])) in self.modules}
            self._imports[rel] = found - {rel}
        return self._imports[rel]

    def closure(self, rels: set[str]) -> set[str]:
        seen, stack = set(rels), list(rels)
        while stack:
            for dep in self.imports(stack.pop()) - seen:
                seen.add(dep)
                stack.append(dep)
        return seen

    def cycle(self, rel: str) -> set[str]:
        """The import cycle ``rel`` is in (not counting its packages' `__init__`s, which run first), or {rel}."""
        return {dep for dep in self.closure({rel}) if rel in self.closure(self.imports(dep) - packages(dep))} | {rel}

    def binding_only(self, rel: str) -> bool:
        if rel not in self._binding_only:
            module = self.module(rel)
            self._binding_only[rel] = module is not None and all(
                module.binding_only(stmt, self.hooked()) for stmt in module.tree.body)
        return self._binding_only[rel]

    def reads(self, rel: str, qualname: str) -> tuple[set[str], set[str]]:
        """What the code object ``qualname`` of ``rel`` names (`reads`); code compiled from elsewhere under the file's
        name ("*:" when the file is unreadable) reads all of its module's names and every attribute."""
        if (rel, qualname) not in self._reads:
            module = self.module(rel)
            if module is not None and rel not in self._scopes:
                self._scopes[rel] = scopes(module.tree)
            nodes = [] if qualname == "<module>" else self._scopes[rel].get(qualname) if module is not None else None
            names, attrs = (set(), set()) if nodes is not None else (
                {f"{'*' if module is None else rel}:*"}, {"__dict__"})
            for node in filter(None, nodes or ()):
                body = node.body if isinstance(node, (*DEFS, ast.ClassDef, ast.Lambda)) else [node]
                for stmt in body if isinstance(body, list) else [body]:
                    loaded, attributes = module.loads(stmt, class_bodies=False)
                    names |= loaded
                    attrs |= attributes | {sub.value for sub in evaluated(stmt, class_bodies=False) if isinstance(
                        sub, ast.Constant) and isinstance(sub.value, str) and sub.value.isidentifier()}
            self._reads[rel, qualname] = names, attrs
        return self._reads[rel, qualname]

    def loaded(self, rel: str) -> list[str]:
        """The dotted modules a module's top-level code imports, in first-import order; a name a lazy package (a
        module-level `__getattr__`) does not bind loads its `_EXPORTS` submodule (without one: any submodule)."""
        module, found = self.module(rel), {}
        for stmt in module.tree.body if module else ():
            for node in evaluated(stmt, class_bodies=True):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    found |= dict.fromkeys(name for alias in node.names for name in module.imported(node, alias))
                if isinstance(node, ast.ImportFrom):
                    found |= dict.fromkeys(sub for alias in node.names for sub in self.lazy(module.absolute(node),
                                                                                           alias.name))
                elif isinstance(node, ast.Attribute) and (owner := module.target(node.value)):
                    found |= dict.fromkeys(self.lazy(owner, node.attr))
        return list(found)

    def lazy(self, package: str, name: str) -> list[str]:
        """The submodules reading ``name`` from the dotted ``package`` may load through its `__getattr__`."""
        module = self.module(self.modules[package]) if package in self.modules else None
        if module is None or "__getattr__" not in module.local or name in module.local | set(module.bound):
            return []
        exports = next((ast.literal_eval(stmt.value) for stmt in module.tree.body if isinstance(stmt, ast.Assign)
                        and any(getattr(t, "id", None) == "_EXPORTS" for t in stmt.targets)), None)
        found = [sub for sub, names in (exports or {}).items() if name in names]
        return [f"{package}.{sub}" for sub in found] if exports is not None else [
            dotted for dotted in self.modules if dotted.startswith(package + ".")]

    def loud(self, name: str) -> set[str]:
        """What importing the dotted ``name`` may load that has effects: its repository modules (closure) that are not
        binding-only throughout, or its top package outside the repository and the standard library."""
        parts = name.split(".")
        inside = {self.modules[p] for i in range(1, len(parts) + 1) if (p := ".".join(parts[:i])) in self.modules}
        if not inside:
            return set() if parts[0] in sys.stdlib_module_names else {parts[0]}
        return {rel for rel in self.closure(inside) if not self.binding_only(rel)}


def effects_of(module: Module, stmt: ast.stmt, dump: str, hooked: frozenset[str]) -> list[str]:
    """The parts with effects of a unit that is not binding-only: a class whose header (decorators, bases, keywords)
    is binding-only has those of its body's units; any other unit is one."""
    if not isinstance(stmt, ast.ClassDef) or not module.binding_only(
            ast.ClassDef(stmt.name, stmt.bases, stmt.keywords, [ast.Pass()], stmt.decorator_list, []), hooked):
        return [dump]
    return [found for sub, sub_dump, _, only in units(module, stmt.body, hooked) if not only
            for found in effects_of(module, sub, sub_dump, hooked)]


def side(module: Module, body: list[ast.stmt], hooked: frozenset[str]):
    """One version of a namespace: name -> its binding units' skeletons, the units with effects, the units' order,
    name -> its (last) binding statement, and the docstrings below the units."""
    bindings, effects, order, defs, docs = collections.defaultdict(list), [], [], {}, []
    for stmt, dump, names, only in units(module, body, hooked):
        order.append(dump)
        if not only:
            effects += effects_of(module, stmt, dump, hooked)
        for name in names:
            bindings[name].append(dump)
            defs[name] = stmt
        docs += docstrings(stmt)
    return bindings, effects, order, defs, docs


def compare(old: Module, new: Module, old_index: Index, new_index: Index, delta: Delta, bodies=None,
            prefix: str = "", owner: str | None = None):
    """Add the differences of two versions of a namespace's units to ``delta`` (``owner``: the plain module-level
    class whose body they are)."""
    hooked = old_index.hooked() | new_index.hooked()
    (old_bindings, old_effects, old_order, old_defs, old_docs), (new_bindings, new_effects, new_order, new_defs,
                                                                 new_docs) = (
        side(module, body, hooked) for module, body in zip((old, new), bodies or (old.tree.body, new.tree.body)))
    common = set(old_order) & set(new_order)
    if old_effects != new_effects or [d for d in old_order if d in common] != [d for d in new_order if d in common]:
        delta.effects.add(new.rel)
    if old_docs != new_docs:
        delta.attrs.add("__doc__")
    for name in old_bindings.keys() | new_bindings.keys():
        if old_bindings.get(name) == new_bindings.get(name):
            continue
        a, b = old_defs.get(name), new_defs.get(name)
        if owner is None and isinstance(a, ast.ClassDef) and isinstance(b, ast.ClassDef) and same_header(a, b):
            compare(old, new, old_index, new_index, delta, (a.body, b.body), f"{prefix}{name}.", name)
            if not (old_index.plain(old, a) and new_index.plain(new, b)):
                delta.names.add(f"{new.rel}:{name}")
            continue
        delta.defs |= {prefix + name + qualname for stmt in (a, b) for qualname in functions(stmt)}
        if owner is not None and (name == "__doc__" or not dunder(name) and not isinstance(a, ast.AnnAssign)
                                    and not isinstance(b, ast.AnnAssign)):
            delta.attrs.add(name)
        else:
            delta.names.add(f"{new.rel}:{owner or name}")


def functions(stmt: ast.stmt | None) -> list[str]:
    """The qualified-name suffixes of the functions a unit defines ("" for itself, ".m" for a class's method)."""
    if isinstance(stmt, DEFS):
        return [""]
    if isinstance(stmt, ast.ClassDef):
        return [f".{sub.name}{rest}" for sub in stmt.body for rest in functions(sub)]
    return []


def same_header(a: ast.ClassDef, b: ast.ClassDef) -> bool:
    return [ast.dump(n) for n in [*a.decorator_list, *a.bases, *a.keywords]] == [
        ast.dump(n) for n in [*b.decorator_list, *b.bases, *b.keywords]]


def changes(old_index: Index, new_index: Index, rel: str, delta: Delta):
    """Add the change of ``rel``'s top-level code between two trees to ``delta``: its units' (`compare`), and when
    what it imports, or in what order, changed, what of that has effects (`Index.loud`): a test whose process had not
    loaded all of it before ``rel`` now loads it at another time (`Delta.loads`)."""
    old, new = old_index.module(rel), new_index.module(rel)
    if old is None or new is None:
        delta.effects.add(rel)
        return
    compare(old, new, old_index, new_index, delta)
    before, after = old_index.loaded(rel), new_index.loaded(rel)
    common = set(before) & set(after)
    moved = set(before) ^ set(after) | (common if [m for m in before if m in common] != [
        m for m in after if m in common] else set())
    loud = {found for name in moved for index in (old_index, new_index) for found in index.loud(name)}
    loud |= {index.modules[name] for name in moved for index in (old_index, new_index)    # bound on its package
             if name in index.modules and name.rpartition(".")[0] in index.modules}
    if loud:
        delta.loads[rel] = loud
    if future(old) != future(new):
        delta.effects.add(rel)


def future(module: Module) -> set[str]:
    """The `__future__` features a module turns on: they change how all its code compiles."""
    return {alias.name for stmt in module.tree.body if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
            for alias in stmt.names}


def flow(index: Index, files: list[str], delta: Delta):
    """Grow ``delta`` through the top-level code of ``files`` (in ``index``'s tree) to a fixed point."""
    hooked = index.hooked()
    steps = []      # (module, what a unit reads, module names it binds, attribute names it binds, binding-only)
    for rel in files:
        module = index.module(rel)
        for stmt in module.tree.body if module else ():
            if isinstance(stmt, ast.ClassDef):
                header = ast.ClassDef(stmt.name, stmt.bases, stmt.keywords, [ast.Pass()], stmt.decorator_list, [])
                steps.append((module, module.loads(header), {stmt.name}, set(), module.binding_only(header, hooked)))
                local = set().union(*map(binds, stmt.body))
                owner = set() if index.plain(module, stmt) else {stmt.name}    # what a non-plain class's change is
                for sub in stmt.body:     # a name of the class's own is its attribute
                    names, attrs = module.loads(sub)
                    attrs |= {name.partition(":")[2] for name in names} & local
                    steps.append((module, (names, attrs), owner, binds(sub), module.binding_only(sub, hooked)))
            else:
                stars = {f"{rel_}:*" for node in ast.walk(stmt) if isinstance(node, ast.ImportFrom)
                         and any(a.name == "*" for a in node.names)
                         and (rel_ := index.modules.get(module.absolute(node)))}
                names, attrs = module.loads(stmt)
                steps.append((module, (names | stars, attrs), binds(stmt), set(), module.binding_only(stmt, hooked)))
    grown = True
    while grown:
        grown = False
        whole = {name.partition(":")[0] for name in delta.names}
        for module, (names, attrs), bound, attributes, only in steps:
            stars = {name.partition(":")[0] for name in names if name.endswith(":*")}
            if not (names & delta.names or attrs & delta.attrs or stars & whole):
                continue
            starred = {f"{module.rel}:{name}" for found, _, name in map(lambda n: n.partition(":"), delta.names)
                       if found in stars and (not name.startswith("_") or "__all__" in index.module(found).local)}
            new = {f"{module.rel}:{name}" for name in bound} | starred
            if not only and module.rel not in delta.effects:
                delta.effects.add(module.rel)
                grown = True
            if new - delta.names or attributes - delta.attrs:
                delta.names |= new
                delta.attrs |= attributes
                grown = True


def scopes(tree: ast.Module) -> dict[str, list[ast.AST]]:
    """Each code object's qualified name (CPython's) -> its nodes (all lambdas or generator expressions of one scope
    share theirs); a module-level class body maps to None (it runs at import: the flow's)."""
    found = collections.defaultdict(list)

    def visit(node, prefix, top):
        if isinstance(node, (*DEFS, ast.ClassDef, ast.Lambda)):
            for outer in evaluated(node, class_bodies=False):     # decorators, defaults, bases: the enclosing scope's
                if outer is not node:
                    visit(outer, prefix, top)
        if isinstance(node, DEFS):
            found[prefix + node.name].append(node)
            for stmt in node.body:
                visit(stmt, f"{prefix}{node.name}.<locals>.", False)
        elif isinstance(node, ast.ClassDef):
            found[prefix + node.name].append(None if top else node)
            for stmt in node.body:
                visit(stmt, f"{prefix}{node.name}.", top)
        elif isinstance(node, ast.Lambda):
            found[prefix + "<lambda>"].append(node)
            visit(node.body, f"{prefix}<lambda>.<locals>.", False)
        elif isinstance(node, ast.GeneratorExp):
            found[prefix + "<genexpr>"].append(node)
            visit(node.generators[0].iter, prefix, top)
            for child in [node.elt, *node.generators]:
                visit(child, f"{prefix}<genexpr>.<locals>.", False)
        else:
            for child in ast.iter_child_nodes(node):
                visit(child, prefix, top)
    visit(tree, "", True)
    return found


def reads(functions: list[str], index: Index) -> dict[str, list[str]]:
    """What the executed functions (``file:qualname``) name: "globals" ("file:name", "file:*"), "attrs", and
    "wholesale" ("*": every module's names; "attrs": every attribute)."""
    names, attrs, wholesale = set(), set(), set()
    for entry in functions:
        found = index.reads(*entry.partition(":")[::2])
        names |= found[0]
        attrs |= found[1]
    every = attrs | {name.partition(":")[2] for name in names}
    if "__globals__" in every or any(name.startswith("*:") for name in names):
        wholesale.add("*")
    if every & ATTRS_WHOLE:
        wholesale.add("attrs")
    if every & DOC_READERS:
        attrs.add("__doc__")
    return {"globals": sorted(name for name in names if not name.startswith("*:")), "attrs": sorted(attrs),
            "wholesale": sorted(wholesale)}
