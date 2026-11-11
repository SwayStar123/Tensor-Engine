"""Which engine code reads each claim: one parse (no import, so no torch) of every `tensor_engine` module outside
`claims/` (the claims state each other, which is not engine reading). A function or method that names a claim, or a
dataclass field a call fills with its name (``Activation.second_moment_claim``), *reads* it when the claim reaches a
reading (`COMPUTES`, through ``restricted``, containers, local names, call arguments, dataclass fields and return
values) or a decision on its ``facts`` that selects a computation (not a guard that only raises); otherwise it only
*mentions* it. A primitive's rule-language rules read the claims they evaluate; its ``claims`` tuple is a mention.
Module-level code is not scanned and a nested function counts with its enclosing one. Printed under each claim and
used by the formalization map; `used_by_references` / `resolves` check the `used_by` links."""
from __future__ import annotations

import ast
import importlib
import re
from functools import cache
from pathlib import Path

PACKAGE = Path(__file__).parent
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _label(path: Path) -> str:
    return ".".join(path.relative_to(PACKAGE).with_suffix("").parts)


def _all_sources() -> list[Path]:
    return [path for path in sorted(PACKAGE.rglob("*.py")) if path != Path(__file__)]  # test-select: tensor_engine


def engine_sources() -> list[Path]:
    """The modules whose functions read claims."""
    return [path for path in _all_sources() if path.relative_to(PACKAGE).parts[0] != "claims"]


def _definitions(body: list[ast.stmt], prefix: str) -> list[tuple[str, ast.AST]]:
    """(label, definition) of a module's functions and its classes' methods, nested classes included."""
    out = []
    for node in body:
        if isinstance(node, _FUNCTIONS):
            out.append((f"{prefix}.{node.name}", node))
        elif isinstance(node, ast.ClassDef):
            out += _definitions(node.body, f"{prefix}.{node.name}")
    return out


def claim_names() -> set[str]:
    """The Python names of every claim (attributes of `tensor_engine.claims`)."""
    from . import claims
    from .claims.core import Claim
    return {name for name, value in vars(claims).items() if isinstance(value, Claim)}


def _scan(tree: ast.Module, names: set[str]) -> tuple[dict[str, set[str]], list]:
    """A module's dataclasses' field names, and the calls passing claim names (callee, keyword, claims) in keywords."""
    dataclasses_: dict[str, set[str]] = {}
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any("dataclass" in ast.unparse(d) for d in node.decorator_list):
            dataclasses_[node.name] = {m.target.id for m in node.body
                                       if isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name)}
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                values = kw.value.elts if isinstance(kw.value, ast.Tuple) else [kw.value]
                if held := {v.value for v in values if isinstance(v, ast.Constant)} & names:
                    calls.append((ast.unparse(node.func).rpartition(".")[2], kw.arg, held))
    return dataclasses_, calls


def claim_fields(trees: list[ast.Module]) -> dict[str, set[str]]:
    """Dataclass field -> the claims (Python names) some call of that dataclass passes in it as a string (or tuple of
    strings), e.g. ``second_moment_claim`` of `Activation`."""
    names = claim_names()
    scans = [_scan(tree, names) for tree in trees]
    dataclasses_ = {name: fields for classes, _ in scans for name, fields in classes.items()}
    fields: dict[str, set[str]] = {}
    for _, calls in scans:
        for callee, arg, held in calls:
            if arg in dataclasses_.get(callee, ()):
                fields.setdefault(arg, set()).update(held)
    return fields


@cache
def _modules() -> list[str]:
    """The dotted names (relative to tensor_engine) of every engine module, subpackages included."""
    return [_label(path).removesuffix(".__init__") for path in _all_sources()]


@cache
def _classes() -> dict[str, list[tuple[str, set[str]]]]:
    """Class name -> (defining module, the members the source gives it: methods, class variables, annotated fields and
    ``self.x`` assignments) for every engine class, nested ones included."""
    out: dict[str, list[tuple[str, set[str]]]] = {}
    for path in _all_sources():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                members = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                members |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
                            and isinstance(n.ctx, ast.Store)}
                members |= {n.name for n in ast.walk(node) if isinstance(n, _FUNCTIONS)}
                out.setdefault(node.name, []).append((_label(path).removesuffix(".__init__"), members))
    return out


@cache
def _lean_words() -> set[str]:
    from .claims import LEAN_DIR
    return {w for path in LEAN_DIR.rglob("*.lean")
            for w in re.findall(r"[A-Za-z_][\w']*", path.read_text(encoding="utf-8"))}


def is_lean_name(dotted: str) -> bool:
    """Whether ``dotted`` is a Lean name (``Ops.linear``, ``Pre.scale``): every component an identifier of the Lean
    sources, and its first no engine module or class (a Python-looking reference must resolve in Python)."""
    root = dotted.partition(".")[0]
    python = root in _classes() or any(module.rpartition(".")[2] == root for module in _modules())
    return not python and all(part in _lean_words() for part in dotted.split("."))


def _attributes(obj, attrs: list[str]) -> bool:
    for attr in attrs:
        if not hasattr(obj, attr) and attr not in getattr(obj, "__annotations__", {}):
            return False
        obj = getattr(obj, attr, None)
    return True


def _engine_module(name: str):
    return importlib.import_module("tensor_engine." + name)  # test-select: tensor_engine


def resolves(dotted: str) -> bool:
    """Whether ``dotted`` names an existing object: ``module.attr...`` (``module`` any engine module, by its full dotted
    name or its basename: ``route`` is ``primitives.route``; `tensor_engine.` is optional) or ``Class.attr...`` (any
    engine class; only ``attr``, a member the class's source or an import of it gives, is checked, not what follows)."""
    parts = dotted.removeprefix("tensor_engine.").split(".")
    homes = [(module, parts[1:]) for module in _modules() if module.rpartition(".")[2] == parts[0]]
    homes += [(module, parts[len(module.split(".")):]) for module in _modules()
              if parts[:len(module.split("."))] == module.split(".")]
    found = any(_attributes(_engine_module(module), rest) for module, rest in homes)
    # a nested class (defined in a function or class body) is no module attribute: only its source members count
    return found or any(parts[1] in members or _attributes(getattr(_engine_module(module), parts[0], None), parts[1:2])
                        for module, members in _classes().get(parts[0], []) if len(parts) > 1)


_DOTTED = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)")
_FILE_SUFFIXES = {"py", "md", "lean", "json", "txt", "toml", "yaml", "csv"}


def used_by_references(used_by: str) -> list[str]:
    """The dotted tokens of a claim's ``used_by`` that may name engine code, in order: not prose, which is a single
    letter first (``e.g``, ``w.r.t``, ``p.grown``) or a file name (``x.py``)."""
    return [ref for ref in _DOTTED.findall(used_by)
            if len(ref.partition(".")[0]) > 1 and ref.rpartition(".")[2] not in _FILE_SUFFIXES]


COMPUTES = frozenset({"exponent", "coef", "value", "evaluate", "formula"})    # `Claim` (`ConstClaim`) readings
HOPS = 2        # calls, returns and fields a claim is followed through (the engine needs two: `rules._present`)
_CARRIERS = (ast.Tuple, ast.List, ast.Set, ast.Starred, ast.BinOp, ast.BoolOp)   # an expression holding its operand


class _Flow:
    """Whether a claim-valued expression reaches a reading, across every engine function (parents and scopes linked)."""

    def __init__(self, trees: list[ast.Module]):
        self.defs: dict[str, list] = {}         # function name -> its definitions
        self.classes: dict[str, list] = {}      # class name -> its definitions
        self.uses: dict[str, list] = {}         # name -> the calls of it and the attribute loads of it
        for tree in trees:
            self._link(tree, None, tree)
        self.memo: dict[tuple[int, int], bool] = {}

    def _link(self, node: ast.AST, scope, module: ast.Module) -> None:
        for child in ast.iter_child_nodes(node):
            child.parent, child.scope, child.home = node, scope, module
            if isinstance(child, _FUNCTIONS):
                self.defs.setdefault(child.name, []).append(child)
            elif isinstance(child, ast.ClassDef):
                self.classes.setdefault(child.name, []).append(child)
            elif isinstance(child, ast.Call) and isinstance(child.func, (ast.Name, ast.Attribute)):
                self.uses.setdefault(_callee(child), []).append(child)
            elif isinstance(child, ast.Attribute) and isinstance(child.ctx, ast.Load):
                self.uses.setdefault(child.attr, []).append(child)
            self._link(child, child if isinstance(child, _FUNCTIONS) else scope, module)

    def computes(self, node: ast.AST, hops: int = HOPS) -> bool:
        """Whether the value of ``node`` (a claim, or a collection of claims) reaches a reading within ``hops``
        calls, returns and fields."""
        key = (id(node), hops)
        if key not in self.memo:
            self.memo[key] = False                  # a cycle reads nothing
            self.memo[key] = self._flow(node, hops)
        return self.memo[key]

    def _flow(self, node: ast.AST, hops: int) -> bool:
        parent = node.parent
        if isinstance(parent, ast.Attribute):
            if parent.attr in COMPUTES:
                return True
            if parent.attr == "restricted":
                return self.computes(parent.parent, hops)
            return parent.attr == "facts" and _decides(parent)
        if isinstance(parent, ast.Call):
            if node is parent.func:
                return False
            if isinstance(parent.func, ast.Name) and parent.func.id == "getattr":
                return node is parent.args[1] and self.computes(parent, hops)     # getattr(claims, <claim name>)
            return hops > 0 and self._argument(parent, parent.args.index(node), hops - 1)
        if isinstance(parent, ast.keyword):
            return hops > 0 and parent.arg is not None and self._argument(parent.parent, parent.arg, hops - 1)
        if isinstance(parent, _CARRIERS) or isinstance(parent, ast.IfExp) and node is not parent.test \
                or isinstance(parent, ast.Subscript) and node is parent.value \
                or isinstance(parent, ast.Dict) and node in parent.values:
            return self.computes(parent, hops)
        if isinstance(parent, ast.NamedExpr):
            return self.computes(parent, hops) or self._bound([parent.target], node.scope, hops)
        if isinstance(parent, (ast.Assign, ast.AnnAssign)) and node is parent.value:
            return self._bound(parent.targets if isinstance(parent, ast.Assign) else [parent.target], node.scope, hops)
        if isinstance(parent, (ast.For, ast.comprehension)) and node is parent.iter:
            return self._bound([parent.target], node.scope, hops)
        if isinstance(parent, ast.Return) and node.scope is not None and hops > 0:
            return any(self.computes(use, hops - 1) for use in self.uses.get(node.scope.name, ()))
        return False

    def _bound(self, targets: list, scope, hops: int) -> bool:
        """Whether a name or attribute the value is bound to reaches a reading."""
        names = {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        fields = {n.attr for t in targets for n in ast.walk(t) if isinstance(n, ast.Attribute)}
        if hops > 0 and any(self._field(field, targets[0].home, hops - 1) for field in fields):
            return True
        return scope is not None and any(self.computes(n, hops) for n in ast.walk(scope)
                                         if isinstance(n, ast.Name) and n.id in names and isinstance(n.ctx, ast.Load))

    def _field(self, attr: str, module: ast.Module, hops: int) -> bool:
        """Whether some load of the attribute ``attr`` in ``module`` reaches a reading (a field matched by name in the
        module that defines or sets it)."""
        return any(self.computes(n, hops) for n in self.uses.get(attr, ())
                   if isinstance(n, ast.Attribute) and n.home is module)

    def _argument(self, call: ast.Call, key: int | str, hops: int) -> bool:
        """Whether a callee named like ``call``'s reads its argument ``key`` (a position or a keyword): a function's
        parameter, a class's ``__init__`` parameter or a dataclass field."""
        method = isinstance(call.func, ast.Attribute)
        callees = [(d, method) for d in self.defs.get(_callee(call), ())]
        for cls in self.classes.get(_callee(call), ()):
            init = [d for d in cls.body if isinstance(d, _FUNCTIONS) and d.name == "__init__"]
            if init:
                callees.append((init[0], True))
                continue
            fields = [m.target.id for m in cls.body if isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name)]
            field = key if isinstance(key, str) else fields[key] if key < len(fields) else None
            if field in fields and self._field(field, cls.home, hops):
                return True
        return any(self._parameter(d, key, method, hops) for d, method in callees)

    def _parameter(self, function, key: int | str, method: bool, hops: int) -> bool:
        params = function.args.posonlyargs + function.args.args
        if method and params and params[0].arg in ("self", "cls"):
            params = params[1:]
        if isinstance(key, str):
            named = {a.arg for a in params + function.args.kwonlyargs}
            param = key if key in named else function.args.kwarg and function.args.kwarg.arg
        else:
            param = params[key].arg if key < len(params) else function.args.vararg and function.args.vararg.arg
        return bool(param) and any(self.computes(n, hops) for n in ast.walk(function)
                                   if isinstance(n, ast.Name) and n.id == param and isinstance(n.ctx, ast.Load))


def _callee(call: ast.Call) -> str:
    return call.func.id if isinstance(call.func, ast.Name) else call.func.attr


def _decides(facts: ast.Attribute) -> bool:
    """Whether a read of a claim's ``facts`` decides a computation: a membership test whose value is used, other than
    as the test of an ``if`` whose only effect is to raise."""
    node = facts.parent
    if not isinstance(node, ast.Compare) or facts not in node.comparators:
        return False
    while isinstance(node.parent, (ast.UnaryOp, ast.BoolOp, ast.Compare)):
        node = node.parent
    guard = node.parent
    return not (isinstance(guard, ast.If) and guard.test is node and not guard.orelse
                and all(isinstance(s, ast.Raise) for s in guard.body))


def _references(function, names: set[str], fields: dict[str, set[str]]):
    """(node, claims) for every name of a claim (not one its module binds to something else), and every use of a
    field a call fills with claim names, in ``function``."""
    own = _module_names(function.home)
    for node in ast.walk(function):
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        if name is None or not isinstance(node.ctx, ast.Load) or isinstance(node, ast.Name) and name in own:
            continue
        if name in names:
            yield node, {name}
        elif name in fields:
            yield node, fields[name]


@cache
def _module_names(module: ast.Module) -> frozenset[str]:
    """The names a module's own top-level assignments bind."""
    return frozenset(n.id for stmt in module.body if isinstance(stmt, (ast.Assign, ast.AnnAssign))
                     for t in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])
                     for n in ast.walk(t) if isinstance(n, ast.Name))


def function_readings(modules: dict[str, ast.Module]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Claim (its Python name) -> the labels (``<module label>.<function>``) of the functions of ``modules`` that read
    it, and -> those that name it without reading it."""
    names = claim_names()
    fields = claim_fields(list(modules.values()))
    flow = _Flow(list(modules.values()))
    read: dict[str, list[str]] = {}
    named: dict[str, list[str]] = {}
    for prefix, tree in modules.items():
        for label, function in _definitions(tree.body, prefix):
            for node, held in _references(function, names, fields):
                for claim in held:
                    (read if flow.computes(node) else named).setdefault(claim, []).append(label)
    return read, named


@cache
def _readings() -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Claim (its `Claim.name`) -> the engine functions that read it, and -> those that only mention it."""
    from . import claims, rulelang
    from .primitives import PRIMITIVES
    read, named = function_readings({_label(path): ast.parse(path.read_text(encoding="utf-8"))
                                     for path in engine_sources()})
    for primitive in PRIMITIVES.values():
        cls = type(primitive)
        prefix = cls.__module__.removeprefix("tensor_engine.")
        own = {claim for claim, labels in read.items() for label in labels
               if label.startswith(f"{prefix}.{cls.__name__}.") or label.rpartition(".")[0] == prefix}
        if "rule_set" in vars(cls):                   # its rules in the rule language (`rulelang`) evaluate the claims
            for direction in rulelang.DIRECTIONS:
                for claim in primitive.rule_set.claims(direction):
                    read.setdefault(claim, []).append(f"{prefix}.{cls.__name__}.rule_set.{direction}")
                    own.add(claim)
        for claim in set(cls.claims) - own:           # listed: a mention
            named.setdefault(claim, []).append(f"{prefix}.{cls.__name__}")

    def by_name(found: dict[str, list[str]]) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {}          # keyed by the claim's own (Lean) name
        for attr, found_labels in sorted(found.items()):
            out.setdefault(getattr(claims, attr).name, []).extend(found_labels)
        return {claim: tuple(dict.fromkeys(found_labels)) for claim, found_labels in out.items()}
    reads = by_name(read)
    return reads, {claim: only for claim, found_labels in by_name(named).items()
                   if (only := tuple(label for label in found_labels if label not in reads.get(claim, ())))}


def readers() -> dict[str, tuple[str, ...]]:
    """Claim (its `Claim.name`) -> the engine functions that read it (labels such as
    ``primitives.linear.Linear.rule_set.forward``)."""
    return _readings()[0]


def mentions() -> dict[str, tuple[str, ...]]:
    """Claim -> the engine functions (and primitives listing it in ``claims``) that name it without reading it."""
    return _readings()[1]

