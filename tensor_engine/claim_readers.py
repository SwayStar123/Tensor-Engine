"""Which engine code reads each claim: one parse (no import, so no torch) of every `tensor_engine` module outside
`claims/`. A function naming a claim (or a dataclass field a call fills with its name,
``Activation.lipschitz_claim``) *reads* it when a reading of it (`COMPUTES`, or a fact) is used in a computation,
followed through locals, resolved calls, fields and returns (`_Flow`); otherwise it *mentions* it (a listing, a
message, a guard that only raises). A primitive's rule-language rules read the claims they evaluate, as does a function
running a module-level rule outside any op (`rulelang.semantics.bound_term`) where its result is used. A nested function
counts with its enclosing one. Mutable field/slot stores without established receiver identity and lifetime stay
mentions. `used_by_references` / `resolves` check the claims' `used_by` links."""
from __future__ import annotations

import ast
import importlib
import re
from functools import cache
from pathlib import Path
from typing import NamedTuple

PACKAGE = Path(__file__).parent
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _label(path: Path) -> str:
    return ".".join(path.relative_to(PACKAGE).with_suffix("").parts)


def _all_sources() -> list[Path]:
    return [path for path in sorted(PACKAGE.rglob("*.py")) if path != Path(__file__)]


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
    strings), e.g. ``lipschitz_claim`` of `Activation`."""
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
    return importlib.import_module("tensor_engine." + name)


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
_MESSAGES = frozenset({"str", "repr", "format", "print", "warn", "warning", "info", "debug", "error", "exception"})
_STRUCTURE = frozenset({"len", "isinstance", "issubclass", "type", "id", "bool", "hash", "callable"})  # not the value
_WHOLE_READS = frozenset({"max", "min", "sum", "sorted", "list", "tuple", "set", "frozenset", "abs", "any", "all",
                          "reversed"})          # read every element of a container argument, mutate nothing
_CLAIM_CARRIERS = (ast.Tuple, ast.List, ast.Set, ast.Starred, ast.BinOp, ast.BoolOp)    # a claim stays a claim
_BLOCKS = ("body", "orelse", "finalbody", "handlers")


class _Slot(NamedTuple):
    """A literal container's selected position/key, retained across bindings and calls (size None: dictionary)."""
    mode: str | _Slot
    index: object
    size: int | None
    origin: int


def _slots(mode: str | _Slot) -> list[_Slot]:
    """The nested literal slots holding a value, outermost first."""
    out = []
    while isinstance(mode, _Slot):
        out.append(mode)
        mode = mode.mode
    return out


def _base(mode: str | _Slot) -> str:
    """The mode of the value a (possibly nested) literal slot holds."""
    slots = _slots(mode)
    return slots[-1].mode if slots else mode


def _argument_index(call: ast.Call, node: ast.AST) -> int:
    """``node``'s positional index in ``call``; after a ``*`` spread, negative: counted from the last argument."""
    k = call.args.index(node)
    return k - len(call.args) if any(isinstance(a, ast.Starred) for a in call.args[:k]) else k


def _spread(node: ast.AST, mode: str | _Slot, index: type | None) -> bool:
    """Whether ``node`` is the literal whose slot ``mode`` is, spread into a call: by position (``index`` int) or by
    keyword (None: a dict literal's string key)."""
    if not isinstance(mode, _Slot) or mode.origin != id(node):
        return False
    return mode.size is not None if index is int else mode.size is None and isinstance(mode.index, str)


class _Flow:
    """Whether a claim (mode "claim") or a value read from one (mode "value") reaches a computation, across the engine:
    a reachability search over successors (`_next`), calls followed only to callees resolved through the module, its
    imports or ``self``. A container projection without an established position/key stays a mention. ``relaxed``: where
    the strict search loses a value (a field, slot or attribute store, a mutable container, an unknown callee holding
    it), the value is taken as read: what reaches a computation only so is unresolved, not a mention."""

    def __init__(self, modules: dict[str, ast.Module], relaxed: bool = False):
        self.modules, self.relaxed = modules, relaxed
        self.label = {id(tree): label for label, tree in modules.items()}
        self.imports = {label: _imports(label, tree, modules) for label, tree in modules.items()}
        self.uses: dict[str, list] = {}         # attribute name -> its loads
        self.named_calls: dict[str, list] = {}  # name -> the calls by it, and its loads other than as a callee
        self.memo: dict[tuple[int, str | _Slot], bool] = {}
        self.found_callers: dict[int, list] = {}
        self.found_escapes: dict[int, bool] = {}
        self.active: set[tuple[int, str | _Slot]] = set()     # searches in progress
        self.cuts = 0                                   # nested searches cut short by one in progress
        for tree in modules.values():
            _link(tree, None, tree)
        for tree in modules.values():
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    self.uses.setdefault(node.attr, []).append(node)
                if isinstance(node, ast.Call) or isinstance(node, (ast.Attribute, ast.Name)) and isinstance(
                        node.ctx, ast.Load) and node is not getattr(node.parent, "func", None):
                    self.named_calls.setdefault(_callee(node), []).append(node)

    def callers(self, function: ast.AST) -> list:
        """The calls (and property loads) that resolve to ``function``."""
        if id(function) not in self.found_callers:
            self.found_callers[id(function)] = [node for node in self.named_calls.get(function.name, ())
                                                if not isinstance(node, ast.Name) and function in self.resolve(node)]
        return self.found_callers[id(function)]

    def escapes(self, function: ast.AST) -> bool:
        """Whether some reference to ``function``'s name may run it unseen: a call by that name resolving to nothing,
        or the name loaded as a value (an attribute not a resolved property, or a name resolving to it)."""
        if id(function) not in self.found_escapes:
            self.found_escapes[id(function)] = any(
                function in self._named(node.id, node) if isinstance(node, ast.Name) else not self.resolve(node)
                for node in self.named_calls.get(function.name, ()))
        return self.found_escapes[id(function)]

    def computes(self, node: ast.AST) -> bool:
        """Whether the claim ``node`` holds reaches a reading whose value is used other than in a message."""
        return self._reaches(node, "claim")

    def value_used(self, node: ast.AST) -> bool:
        """Whether the value read at ``node`` (a claim's reading) is used other than in a message."""
        return self._reaches(node, "value")

    def _reaches(self, node: ast.AST, mode: str | _Slot) -> bool:
        """Whether the value of ``node`` (in ``mode``) reaches a computation: a search over `_next`. A nested search
        (an unpacking's targets) meeting one in progress answers no, and then no "no" is cached."""
        key = (id(node), mode)
        if key in self.active:
            self.cuts += 1
            return False
        self.active.add(key)
        cuts, stack, seen = self.cuts, [(node, mode)], {key}
        try:
            while stack:
                current, current_mode = stack.pop()
                known = self.memo.get((id(current), current_mode))
                if known is False:
                    continue
                following = True if known else self._next(current, current_mode)
                if following is True:
                    self.memo[key] = True
                    return True
                for item in following:
                    if (id(item[0]), item[1]) not in seen:
                        seen.add((id(item[0]), item[1]))
                        stack.append(item)
            if self.cuts == cuts:
                self.memo.update(dict.fromkeys(seen, False))   # nothing reachable from any of them computes
            return False
        finally:
            self.active.discard(key)

    def _next(self, node: ast.AST, mode: str | _Slot):
        """True (``node``'s value is computed with here), or the (node, mode) pairs its value flows to."""
        parent = node.parent
        if isinstance(parent, ast.Call) and node is not parent.func:
            if mode == "claim" and isinstance(parent.func, ast.Name) and parent.func.id == "getattr":
                return [(parent, mode)] if node is parent.args[1] else []      # getattr(claims, <claim name>)
            return self._argument(parent, _argument_index(parent, node), mode)
        if isinstance(parent, ast.keyword):
            if parent.arg is None:              # ``f(**{"a": v})``: a literal's key names the parameter
                return self._argument(parent.parent, mode.index, mode.mode) if _spread(node, mode, None) else []
            return self._argument(parent.parent, parent.arg, mode)
        if isinstance(parent, ast.Starred) and isinstance(parent.parent, ast.Call):
            call = parent.parent                # ``f(*[v, 1])``: a literal's position after the arguments before it
            k = call.args.index(parent)
            if _spread(node, mode, int) and not any(isinstance(a, ast.Starred) for a in call.args[:k]):
                return self._argument(call, k + mode.index, mode.mode)
            if isinstance(mode, _Slot):
                return []
        if isinstance(parent, (ast.Tuple, ast.List, ast.Dict)):
            if isinstance(parent, ast.Dict):
                if not any(value is node for value in parent.values):
                    return []                   # a key does not establish a selected value
                try:
                    keys = [ast.literal_eval(key) for key in parent.keys]
                    if len(set(keys)) != len(keys):
                        return []               # duplicate keys can overwrite the reading
                except (ValueError, TypeError):
                    return []                   # computed keys or **spreads establish no selected value
                i = next(k for k, value in enumerate(parent.values) if value is node)
                index, size = keys[i], None
            else:
                if any(isinstance(element, ast.Starred) for element in parent.elts):
                    return []                   # a spread changes the positions
                index = next(k for k, element in enumerate(parent.elts) if element is node)
                size = len(parent.elts)
            held = mode
            while isinstance(held, _Slot):
                if held.origin == id(parent):
                    return []                   # recursive packing has no finite position to establish
                held = held.mode
            return [(parent, _Slot(mode, index, size, id(parent)))]
        if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node is parent.value:
            if isinstance(parent, ast.NamedExpr) and isinstance(mode, _Slot):
                return []                       # the bound container also escapes through the expression
            out = self._bound(parent.targets if isinstance(parent, ast.Assign) else [parent.target], mode)
            return out + [(parent, mode)] if isinstance(parent, ast.NamedExpr) and out is not True else out
        if isinstance(parent, (ast.For, ast.comprehension)) and node is parent.iter:
            if isinstance(mode, _Slot) and mode.size is None:
                return []                       # dictionary iteration yields keys, not the held values
            return self._bound([parent.target], mode.mode if isinstance(mode, _Slot) else mode)
        if isinstance(mode, _Slot):
            return self._slot_next(node, parent, mode)
        if mode == "claim":
            return self._claim_next(node, parent)
        return self._value_next(node, parent)

    def _slot_next(self, node: ast.AST, parent: ast.AST, slot: _Slot):
        if isinstance(parent, ast.Subscript) and node is parent.value:
            try:
                index = ast.literal_eval(parent.slice)
            except (ValueError, TypeError):
                return []                       # an unknown projection establishes no selected position
            if slot.size is None:
                return [(parent, slot.mode)] if index == slot.index else []
            if type(index) is int and -slot.size <= index < slot.size and index % slot.size == slot.index:
                return [(parent, slot.mode)]
            return []
        if isinstance(parent, ast.Return):
            callers = self.callers(node.scope) if node.scope is not None else []
            if _base(slot) == "value" and (node.scope is None or self.escapes(node.scope) or not callers):
                return True                     # the entire returned container includes the reading
            return [(call, slot) for call in callers]
        if isinstance(parent, ast.IfExp) and node is not parent.test:
            return [(parent, slot)]
        return []

    def _claim_next(self, node: ast.AST, parent: ast.AST):
        if isinstance(parent, ast.Attribute):
            if parent.attr in COMPUTES:          # the reading's value: the call's result, or the bound evaluator
                call = parent.parent
                return [(call if isinstance(call, ast.Call) and call.func is parent else parent, "value")]
            if parent.attr == "restricted" and isinstance(parent.parent, ast.Call):
                return [(parent.parent, "claim")]
            test = parent.parent
            if parent.attr == "facts" and isinstance(test, ast.Compare) and parent in test.comparators:
                return [(test, "value")]        # a fact's membership: a value, used or only guarded
            return []
        if isinstance(parent, _CLAIM_CARRIERS) or isinstance(parent, ast.IfExp) and node is not parent.test \
                or isinstance(parent, ast.Subscript) and node is parent.value:
            return [(parent, "claim")]
        if isinstance(parent, ast.Return):
            return [(call, "claim") for call in self.callers(node.scope)]
        return []

    def _value_next(self, node: ast.AST, parent: ast.AST):
        if isinstance(parent, (ast.If, ast.While)) and node is parent.test:
            guard = isinstance(parent, ast.If) and _effectless(parent.body) and _effectless(parent.orelse)
            return [] if guard else True        # a guard only raises or reports; a branch that computes uses it
        if isinstance(parent, ast.Return):          # followed only into callers when every reference resolves
            if node.scope is None or self.escapes(node.scope) or not self.callers(node.scope):
                return True
            return [(call, "value") for call in self.callers(node.scope)]
        if isinstance(parent, ast.comprehension):           # a filter decides the comprehension
            return [(parent.parent, "value")]
        if isinstance(parent, (ast.JoinedStr, ast.FormattedValue)) or not isinstance(parent, ast.expr):
            return []                           # a message, or a statement that drops it (raise, assert, expression)
        return [(parent, "value")]              # an expression of it, a lambda returning it, an `x if it else y`

    def _bound(self, targets: list, mode: str | _Slot):
        """The loads a local binding reaches until rebound. Mutable field and slot stores establish no receiver
        identity or lifetime. Unpacked into several targets (no literal to match positions), it
        is used only if every target's value reaches a computation (sound for credit)."""
        if isinstance(mode, _Slot) and len(targets) != 1:
            return []                           # multiple assignment exposes aliases to the same container
        out = []
        for target in targets:
            if isinstance(target, (ast.Tuple, ast.List)) and isinstance(mode, _Slot):
                if mode.size is not None and len(target.elts) == mode.size \
                        and not any(isinstance(e, ast.Starred) for e in target.elts):
                    following = self._bound([target.elts[mode.index]], mode.mode)
                    if following is True:
                        return True
                    out += following
                continue
            if isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
                leaves = [n for n in ast.walk(target) if isinstance(n, (ast.Name, ast.Attribute, ast.Subscript))
                          and isinstance(n.ctx, ast.Store)]
                if leaves and all(self._reaches_any(self._bound([leaf], mode)) for leaf in leaves):
                    return True
            elif isinstance(target, (ast.Attribute, ast.Subscript)):
                if self.relaxed:
                    return True
                continue                        # receiver identity, intervening writes and aliases are unproved
            elif isinstance(target, ast.Name):
                out += self._loads(target, mode)
        return out

    def _loads(self, binding, mode):
        if isinstance(mode, _Slot) and not self.relaxed and not self._stable_container(binding, mode, set()):
            return []
        return [(load, mode) for load in _reached(binding)]

    def _reads_whole(self, call: ast.Call, mode: str | _Slot) -> bool:
        """Whether an unresolved call computes with every value a container argument holds and keeps the result
        (``max([v, 1])``, ``list(items)``): a pure whole read, so a read-only use. Not of a dict, whose keys it
        would read."""
        sequence = all(held.size is not None for held in _slots(mode))
        return sequence and _callee(call) in _WHOLE_READS and not isinstance(call.parent, ast.Expr) \
            and not self.resolve(call)

    def _stable_container(self, binding, mode: str | _Slot, seen: set) -> bool:
        """Credit only containers with read-only uses. Writes to any slot, aliases and unresolved escapes invalidate
        the whole binding, even on a possible branch. Resolved callees must keep their parameter read-only too."""
        if id(binding) in seen:
            return False                        # recursive calls do not establish immutability
        seen = seen | {id(binding)}
        for load in _reached(binding):
            node, held = load, mode
            while isinstance(node.parent, ast.Subscript) and node is node.parent.value:
                node = node.parent
                if not isinstance(node.ctx, ast.Load):
                    return False
                try:
                    index = ast.literal_eval(node.slice)
                except (ValueError, TypeError):
                    return False
                if not isinstance(held, _Slot):
                    return False
                matches = index == held.index if held.size is None else (
                    type(index) is int and -held.size <= index < held.size and index % held.size == held.index)
                if not matches:
                    return False                # an untracked child may escape or alias the selected value
                held = held.mode
            parent = node.parent
            if not isinstance(held, _Slot):
                continue                        # the selected scalar or claim no longer aliases the container
            if isinstance(parent, ast.Attribute):
                return False                    # arbitrary attributes and methods may mutate the container
            elif isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
                return False                    # an alias may subsequently mutate the original container
            elif isinstance(parent, ast.Return):
                return False                    # returning the container itself exposes an alias
            elif isinstance(parent, (ast.Call, ast.keyword)):
                call = parent.parent if isinstance(parent, ast.keyword) else parent
                if node is call.func:
                    return False
                if self._reads_whole(call, held):
                    continue
                key = parent.arg if isinstance(parent, ast.keyword) else _argument_index(call, node)
                if key is None:
                    return False
                targets = self.resolve(call)
                if not targets or any(not isinstance(target, _FUNCTIONS) for target in targets):
                    return False
                for target in targets:
                    param = self._parameter_binding(target, key, isinstance(call.func, ast.Attribute))
                    if param is None or not self._stable_container(param, held, seen):
                        return False
            else:
                return False                    # repacking, iteration or another escape does not prove read-only use
        return True

    def _reaches_any(self, following) -> bool:
        return following is True or any(self._reaches(node, mode) for node, mode in following)

    def _argument(self, call: ast.Call, key: int | str, mode: str | _Slot):
        """Where an argument goes: the resolved callees' parameter (or dataclass field). A value passed to an
        unresolved callee flows into its result, or is used if the call is kept only for its effect; a container
        holding one only into a pure whole read's (`_reads_whole`); one that reads only structure (``len``) uses
        neither; a claim is not followed into one."""
        targets = self.resolve(call)
        if not targets:
            if _base(mode) == "claim" or _callee(call) in _MESSAGES | _STRUCTURE:
                return []
            if isinstance(mode, _Slot):
                if self._reads_whole(call, mode):
                    return [(call, "value")]
                if not self.relaxed or _callee(call) in _WHOLE_READS:
                    return []                   # a known reader of a dict's keys, or strict: a callee may mutate it
                return True if isinstance(call.parent, ast.Expr) else [(call, "value")]
            return True if isinstance(call.parent, ast.Expr) else [(call, "value")]
        out = []
        for target in targets:
            if isinstance(target, ast.ClassDef):
                if isinstance(mode, _Slot) and not self.relaxed:
                    continue                    # storing a container on an object exposes a mutable alias
                init = [d for d in target.body if isinstance(d, _FUNCTIONS) and d.name == "__init__"]
                if init:
                    out += self._parameter(init[0], key, True, mode)
                    continue
                fields = self._fields(target, set())
                if isinstance(key, str):
                    field = key
                elif -len(fields) <= key < len(fields) and (key >= 0 or not self._defaulted(target, set())):
                    field = fields[key][0]      # after a spread (negative): from the end, only without defaults
                else:
                    field = None
                for home in {id(h): h for f, h in fields if f == field}.values():
                    out += [(load, mode) for load in self.uses.get(field, ()) if self._sees(load, home)]
                if mode == "value":
                    out.append((call, mode))        # the object holding it
            else:
                out += self._parameter(target, key, isinstance(call.func, ast.Attribute), mode)
        return out

    def _parameter(self, function, key: int | str, method: bool, mode: str | _Slot):
        param = self._parameter_binding(function, key, method)
        return [] if param is None else self._loads(param, mode)

    def _parameter_binding(self, function, key: int | str, method: bool):
        params = function.args.posonlyargs + function.args.args
        if method and params and params[0].arg in ("self", "cls"):
            params = params[1:]
        if isinstance(key, str):
            named = [a for a in params + function.args.kwonlyargs if a.arg == key]
            param = named[0] if named else function.args.kwarg
        elif key < 0:                           # counted from the end, after a spread: only without defaults or *args
            plain = not function.args.defaults and function.args.vararg is None
            param = params[key] if plain and -key <= len(params) else None
        else:
            param = params[key] if key < len(params) else function.args.vararg
        return param

    def resolve(self, node: ast.Call | ast.Attribute) -> list:
        """The engine definitions a call (or a ``self.<property>`` load) runs: a name defined in an enclosing
        function, the module or imported from an engine module; ``self.f`` / ``cls.f`` in the class or its bases;
        ``module.f`` of an imported engine module."""
        func = node.func if isinstance(node, ast.Call) else node
        if isinstance(func, ast.Name):
            return self._named(func.id, node)
        if not isinstance(func, ast.Attribute) or not isinstance(func.value, ast.Name):
            return []
        owner = func.value.id
        if owner in ("self", "cls"):
            cls = _enclosing_class(node)
            found = [] if cls is None else self._methods(cls, func.attr, set())
            if isinstance(node, ast.Attribute):            # a property load
                found = [d for d in found if any(ast.unparse(x).endswith("property") for x in d.decorator_list)]
            return found
        imported = self.imports[self.label[id(node.home)]].get(owner)
        if isinstance(node, ast.Call) and imported and imported[0] == "module":
            return _top(self.modules[imported[1]], func.attr)
        return []

    def _named(self, name: str, node: ast.AST) -> list:
        scope = node.scope
        while scope is not None:
            nested = [d for d in ast.walk(scope) if isinstance(d, (*_FUNCTIONS, ast.ClassDef)) and d.name == name
                      and d.scope is scope]
            if nested:
                return nested
            scope = scope.scope
        own = _top(node.home, name)
        if own:
            return own
        imported = self.imports[self.label[id(node.home)]].get(name)
        return _top(self.modules[imported[1]], imported[2]) if imported and imported[0] == "name" else []

    def _bases(self, cls: ast.ClassDef) -> list:
        return [b for base in cls.bases if isinstance(base, ast.Name)
                for b in self._named(base.id, cls) if isinstance(b, ast.ClassDef)]

    def _defaulted(self, cls: ast.ClassDef, seen: set) -> bool:
        """Whether a dataclass field of ``cls`` or its bases has a default."""
        if id(cls) in seen:
            return False
        seen.add(id(cls))
        return any(isinstance(m, ast.AnnAssign) and m.value is not None for m in cls.body) or any(
            self._defaulted(base, seen) for base in self._bases(cls))

    def _sees(self, load, home: ast.Module) -> bool:
        """Whether a field load may read the dataclass defined in ``home``: in that module or one importing from it
        (strict), anywhere (relaxed)."""
        source = self.label[id(home)]
        return self.relaxed or load.home is home or any(
            entry[1] == source for entry in self.imports[self.label[id(load.home)]].values())

    def _fields(self, cls: ast.ClassDef, seen: set) -> list[tuple[str, ast.Module]]:
        """A dataclass's fields in order, inherited ones first, with the module defining each."""
        if id(cls) in seen:
            return []
        seen.add(id(cls))
        inherited = [f for base in self._bases(cls) for f in self._fields(base, seen)]
        return inherited + [(m.target.id, cls.home) for m in cls.body
                            if isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name)]

    def _methods(self, cls: ast.ClassDef, name: str, seen: set) -> list:
        if id(cls) in seen:
            return []
        seen.add(id(cls))
        own = [d for d in cls.body if isinstance(d, _FUNCTIONS) and d.name == name]
        if own:
            return own
        return [m for base in self._bases(cls) for m in self._methods(base, name, seen)]


def _link(node: ast.AST, scope, module: ast.Module) -> None:
    for child in ast.iter_child_nodes(node):
        child.parent, child.scope, child.home = node, scope, module
        _link(child, child if isinstance(child, _FUNCTIONS) else scope, module)


def _imports(label: str, tree: ast.Module, modules: dict[str, ast.Module]) -> dict[str, tuple]:
    """Local name -> ("module", engine module label) or ("name", engine module label, its name there)."""
    package = label.split(".")[:-1]

    def engine(dotted: str) -> str | None:
        return next((m for m in (dotted, f"{dotted}.__init__") if m in modules), None)

    out = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else []
            source = ".".join(base + (node.module or "").removeprefix("tensor_engine").strip(".").split(".")).strip(".")
            for alias in node.names:
                local = alias.asname or alias.name
                if (module := engine(f"{source}.{alias.name}".strip("."))) is not None:
                    out[local] = ("module", module)
                elif (module := engine(source)) is not None:
                    out[local] = ("name", module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module = engine(alias.name.removeprefix("tensor_engine").strip("."))
                if module is not None and alias.asname:
                    out[alias.asname] = ("module", module)
    return out


def _top(tree: ast.Module, name: str) -> list:
    return [d for d in tree.body if isinstance(d, (*_FUNCTIONS, ast.ClassDef)) and d.name == name]


def _enclosing_class(node: ast.AST) -> ast.ClassDef | None:
    scope = node.scope
    while scope is not None and not isinstance(scope.parent, ast.ClassDef):
        scope = scope.scope
    return None if scope is None else scope.parent


def _position(node: ast.AST) -> tuple[int, int]:
    return node.lineno, node.col_offset


def _effectless(statements: list) -> bool:
    """Whether a branch only raises, reports (`_MESSAGES`) or passes."""
    return all(isinstance(s, (ast.Raise, ast.Pass)) or isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
               and _callee(s.value) in _MESSAGES for s in statements)


def _bound_at(store: ast.Name) -> tuple[int, int]:
    """Where a name is bound: an assignment's targets after its value."""
    node = store
    while isinstance(node.parent, (ast.Tuple, ast.List, ast.Starred, ast.Subscript)):
        node = node.parent
    statement = node.parent
    if isinstance(statement, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
        return statement.end_lineno, statement.end_col_offset
    return _position(store)


def _blocks(node: ast.AST) -> list[tuple[int, str]]:
    """The statement lists holding ``node`` (outermost first), up to its function."""
    out = []
    while not isinstance(node.parent, (*_FUNCTIONS, ast.Module, ast.Lambda)) and node.parent is not None:
        parent = node.parent
        out += [(id(parent), f) for f in _BLOCKS
                if isinstance(getattr(parent, f, None), list) and node in getattr(parent, f)]
        node = parent
    return out[::-1]


def _reached(binding: ast.Name | ast.arg) -> list:
    """The loads of the name ``binding`` binds that it reaches: after it in its region (a comprehension's own, else
    its function), with no later binding of the name before the load on every path to it (one in a statement list
    holding the load)."""
    name = binding.id if isinstance(binding, ast.Name) else binding.arg
    region = binding.parent.parent if isinstance(binding.parent, ast.comprehension) else (
        binding.scope if isinstance(binding, ast.Name) else binding.parent.parent)
    if region is None:
        return []
    stores = [n for n in ast.walk(region) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)]
    inside = isinstance(binding, ast.arg) or isinstance(binding.parent, ast.comprehension)   # bound before its loads
    origin = (0, 0) if inside else _bound_at(binding)
    out = []
    for load in ast.walk(region):
        if not (isinstance(load, ast.Name) and load.id == name and isinstance(load.ctx, ast.Load)
                and _position(load) > origin) or _shadowed(load, region, name):
            continue
        blocks = _blocks(load)
        if not any(origin < _bound_at(s) < _position(load) and s is not binding
                   and _blocks(s) == blocks[:len(_blocks(s))] for s in stores):
            out.append(load)
    return out


def _shadowed(load: ast.Name, region: ast.AST, name: str) -> bool:
    """Whether a scope inside ``region`` holding ``load`` binds ``name`` itself (a parameter, a local, a
    comprehension's target)."""
    node = load.parent
    while node is not region and node is not None:
        if isinstance(node, (*_FUNCTIONS, ast.Lambda)):
            arguments = node.args
            if name in {a.arg for a in arguments.posonlyargs + arguments.args + arguments.kwonlyargs
                        + [a for a in (arguments.vararg, arguments.kwarg) if a]}:
                return True
            if isinstance(node, _FUNCTIONS) and any(isinstance(n, ast.Name) and n.id == name and isinstance(
                    n.ctx, ast.Store) and n.scope is node for n in ast.walk(node)):
                return True
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any(
                isinstance(n, ast.Name) and n.id == name for g in node.generators for n in ast.walk(g.target)):
            return True
        node = node.parent
    return False


def _callee(node: ast.Call | ast.Attribute) -> str:
    func = node.func if isinstance(node, ast.Call) else node
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")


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
    it, and -> those that name it without reading it (mentions and unresolved reads alike)."""
    read, named, _, _, unresolved = _function_readings(modules)
    return read, {claim: named.get(claim, []) + unresolved.get(claim, []) for claim in {*named, *unresolved}}


def _function_readings(modules: dict[str, ast.Module]):
    """`function_readings`, the flow, and every definition's label (a nested one's is its enclosing function's)."""
    names = claim_names()
    fields = claim_fields(list(modules.values()))
    flow, relaxed = _Flow(modules), _Flow(modules, relaxed=True)
    read: dict[str, list[str]] = {}
    named: dict[str, list[str]] = {}
    unresolved: dict[str, list[str]] = {}
    labels: dict[int, tuple[str, ast.AST]] = {}
    for prefix, tree in modules.items():
        for label, function in _definitions(tree.body, prefix):
            labels.update({id(d): (label, function) for d in ast.walk(function) if isinstance(d, _FUNCTIONS)})
            for node, held in _references(function, names, fields):
                found = read if flow.computes(node) else unresolved if relaxed.computes(node) else named
                for claim in held:
                    found.setdefault(claim, []).append(label)
    return read, named, flow, labels, unresolved


def _evaluator_claims(read: dict[str, list[str]], flow: _Flow, labels: dict) -> dict[str, set[str]]:
    """Rule-language node type -> the claims (Python names) its evaluator (`rulelang.semantics._EVALUATORS`) reads
    through the engine functions outside `rulelang` it calls, transitively (resolved calls). A callee nested in a
    function is followed as its whole enclosing function (an over-approximation)."""
    claims_of: dict[str, set[str]] = {}
    for claim, found in read.items():
        for label in found:
            claims_of.setdefault(label, set()).add(claim)
    semantics = flow.modules.get("rulelang.semantics")
    tables = [stmt.value for stmt in (semantics.body if semantics else ()) if isinstance(stmt, ast.Assign)
              and isinstance(stmt.value, ast.Dict) and [ast.unparse(t) for t in stmt.targets] == ["_EVALUATORS"]]
    table = tables[0] if tables else None
    out = {}
    for key, value in zip(table.keys, table.values) if table else ():
        seen, todo, found = set(), list(_top(semantics, value.id)), set()
        while todo:
            for call in (n for n in ast.walk(todo.pop()) if isinstance(n, ast.Call)):
                for callee in flow.resolve(call):
                    owner = labels.get(id(callee))
                    if owner and not owner[0].startswith("rulelang") and owner[0] not in seen:
                        seen.add(owner[0])
                        found |= claims_of.get(owner[0], set())
                        todo.append(owner[1])
        out[key.id] = found
    return out


def _evaluated(roots, helpers: dict[str, set[str]]) -> set[str]:
    """The claims (Python names) rule-language expressions ``roots`` evaluate: their own and their evaluators' helpers'
    (`evaluator_claims`)."""
    from . import rulelang
    nodes = [n for root in roots for n in rulelang.walk(root)]
    return set(rulelang.claims_of(roots)).union(*(helpers.get(type(n).__name__, ()) for n in nodes))


def _bound_rule(call: ast.Call, prefix: str, label: str):
    """The module-level rule a `rulelang.semantics.bound_term` call in module ``prefix`` runs."""
    if not call.args or not isinstance(call.args[0], ast.Name):
        raise ValueError(f"{label}: bound_term runs a rule its module names, not {ast.unparse(call)}")
    rule = getattr(importlib.import_module(f"{__package__}.{prefix}"), call.args[0].id, None)
    if rule is None:
        raise ValueError(f"{label}: {call.args[0].id} is not a module-level rule of {prefix}")
    return rule


@cache
def _readings() -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], dict[str, frozenset[str]],
                        dict[str, tuple[str, ...]]]:
    """Claim (its `Claim.name`) -> the engine functions that read it, -> those that only mention it; `evaluator_claims`;
    and -> the functions whose reading of it only the relaxed search follows (`unresolved`)."""
    from . import claims, rulelang
    from .primitives import PRIMITIVES
    modules = {_label(path): ast.parse(path.read_text(encoding="utf-8")) for path in engine_sources()}
    read, named, flow, labels, unresolved = _function_readings(modules)
    helpers = _evaluator_claims(read, flow, labels)
    for prefix, tree in modules.items():
        for label, function in _definitions(tree.body, prefix):
            for call in (n for n in ast.walk(function) if isinstance(n, ast.Call)
                         and ast.unparse(n.func).rpartition(".")[2] == "bound_term"):
                rule = _bound_rule(call, prefix, label)
                for claim in _evaluated((rule,), helpers):
                    (read if flow.value_used(call) else named).setdefault(claim, []).append(label)
    for primitive in PRIMITIVES.values():
        cls = type(primitive)
        prefix = cls.__module__.removeprefix("tensor_engine.")
        own = {claim for claim, found in read.items() for label in found
               if label.startswith(f"{prefix}.{cls.__name__}.") or label.rpartition(".")[0] == prefix}
        if "rule_set" in vars(cls):     # its rules (`rulelang`) evaluate their claims and their helpers' readings
            for direction, roots in primitive.rule_set.roots():
                evaluated = _evaluated(roots, helpers)
                for claim in evaluated:
                    read.setdefault(claim, []).append(f"{prefix}.{cls.__name__}.rule_set.{direction}")
                own |= evaluated
        for claim in set(cls.claims) - own:           # listed: a mention
            named.setdefault(claim, []).append(f"{prefix}.{cls.__name__}")

    def by_name(found: dict[str, list[str]]) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {}          # keyed by the claim's own (Lean) name
        for attr, found_labels in sorted(found.items()):
            out.setdefault(getattr(claims, attr).name, []).extend(found_labels)
        return {claim: tuple(dict.fromkeys(found_labels)) for claim, found_labels in out.items()}
    reads = by_name(read)
    # The schedule executes the linear forms generated from the claims, not Python Claim.exponent calls.
    from .claims.schedules import PROGRAM_FORMS, SDE_MOMENT_CANDIDATE
    for claim in PROGRAM_FORMS:
        reads[claim.name] = (*reads.get(claim.name, ()), "core.schedule")
    reads[SDE_MOMENT_CANDIDATE.name] += ("core.dominant",)

    def besides_reads(found: dict[str, list[str]]) -> dict[str, tuple[str, ...]]:
        return {claim: only for claim, found_labels in by_name(found).items()
                if (only := tuple(label for label in found_labels if label not in reads.get(claim, ())))}
    return reads, besides_reads(named), {node: frozenset(found) for node, found in helpers.items()}, \
        besides_reads(unresolved)


def evaluator_claims() -> dict[str, frozenset[str]]:
    """Rule-language node type -> the claims (Python names) its evaluator's engine helpers read (`SumGains`:
    EQUICORRELATED_SUM through `rules.sum_gains`)."""
    return _readings()[2]


def readers() -> dict[str, tuple[str, ...]]:
    """Claim (its `Claim.name`) -> the engine functions that read it (labels such as
    ``primitives.linear.Linear.rule_set.forward``)."""
    return _readings()[0]


def unresolved() -> dict[str, tuple[str, ...]]:
    """Claim -> the engine functions whose reading of it the strict search loses (a field, slot or attribute store, a
    mutable container) but the relaxed one follows to a computation: neither a read nor a mention."""
    return _readings()[3]


def mentions() -> dict[str, tuple[str, ...]]:
    """Claim -> the engine functions (and primitives listing it in ``claims``) that name it without reading it."""
    return _readings()[1]

