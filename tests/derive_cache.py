"""One derivation per run: a `BOUNDARIES` call outside another, made while the engine is as imported (`Pristine`),
runs in the first process of the run to ask; the others read its outcome from an entry under `tests.disk_cache.ROOT`
in the run's own folder, keyed on the call's pickled arguments, filled memos aside (`memos`). The run deletes the
folder at its end: a test module's class in the arguments (a custom primitive) can change under an equal pickle, and
the values of PYTHONHASHSEED and TE_* are in no key.

An entry is written only when the call left its arguments as it found them (their key's pickle unchanged), warned of
nothing, and its outcome (the result, or an exception without a cause or context) pickles and unpickles with every
object it shares with the arguments, or with an engine module's binding, as a reference to the caller's own (by its
path from the arguments, through containers and attributes but not sets, or by its module and name): a reader gets
its own copy of the rest, its arguments untouched. A call taking under `MIN_SECONDS` is not stored.

A call made while engine functions are rebound by a tracked monkeypatch (`Pristine.patches`) reads an entry whose
`Reads` show none of them read. Those reads are the call's made `cold`: on a fresh import of the engine in a forked
child, where no memo is filled (in this process, a filled memo hides what its body reads) and no patch applies, so that
any run of the call reads no more; until the patches are read, a run under them is that run. A patched call with no
reads makes the call itself, recorded, and marks its key (`.asked`) if it read none of them; asked again, the cold call
writes the entry and its reads, and is the answer if it read none of the patches. It is refused (reads None) when the
call's arguments hold a test's object or it reads an engine registry holding one (`registrations`): a fresh import
lacks them. Not seen: a binding looked up by a name built at run time (but a function its module defines, whose code
runs), a registry reached by no name, and an engine container edited in place but through a monkeypatch (as for every
entry)."""
import ast
import builtins
import copyreg
import dataclasses
import dis
import functools
import gc
import hashlib
import importlib
import io
import os
import pickle
import pickletools
import re
import select
import signal
import sys
import sysconfig
import tempfile
import time
import traceback
import types
import typing
import warnings
from contextvars import ContextVar
from fractions import Fraction
from pathlib import Path

import filelock

from tests import disk_cache

BOUNDARIES = (("tensor_engine.solve", "derive"), ("tensor_engine.solve", "derive_for"))
ENGINE = "tensor_engine"
REPO = Path(__file__).resolve().parents[1]
MIN_SECONDS = 0.2
COLD_SECONDS = 900     # a cold call's child outlasting this is stopped (and nothing shared)
# the step meter the engine sets once per context and keeps (`exponents._counter`): an open budget is its state
METERS = {("tensor_engine.exponents", "_STEPS")}
# a caller's reading's memo of pure facts (`defn.memo.fact`, `validate.conformance` opens one): a call made in it or not
# returns the same
MEMOS = {("tensor_engine.defn.memo", "_current")}
ATOMS = (int, float, complex, str, bytes, bool, type(None), Fraction)
depth = [0]
run = [""]  # the run's nonce (`install`)


@functools.cache
def memos(cls) -> frozenset[str]:
    """The `functools.cached_property` names of ``cls``: values of the object's own state, filled on first read."""
    return frozenset(name for klass in cls.__mro__ for name, found in vars(klass).items()
                     if isinstance(found, functools.cached_property))


class _Plain(pickle.Pickler):
    """Pickles an object without its filled memos (`memos`), so that a call reading one is not taken to edit it (nor
    one editing a memo's value in place: a memo is the object's own state, not an argument)."""

    def reducer_override(self, obj):
        filled = memos(type(obj)) & getattr(obj, "__dict__", {}).keys()
        if not filled:
            return NotImplemented
        return copyreg.__newobj__, (type(obj),), {k: v for k, v in vars(obj).items() if k not in filled}


def encode_plain(value) -> bytes | None:
    """A pickle of ``value`` without its filled memos (the cache key, and the check that a call left its arguments as
    it found them), or None when it does not pickle as it is."""
    buffer = io.BytesIO()
    try:
        _Plain(buffer, protocol=5).dump(value)
    except Exception:
        return None
    return buffer.getvalue()


@functools.cache
def own_state(file: str | None) -> frozenset:
    """The names a module's functions declare ``global``, and the (class, attribute) pairs they assign on the module's
    own classes (a class held memo): the module's own state, rebound by its code."""
    if file is None or not file.endswith(".py"):
        return frozenset()
    tree = ast.parse(Path(file).read_text(encoding="utf-8"))
    classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    targets = [target for function in functions for node in ast.walk(function)
               if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign))
               for top in (node.targets if isinstance(node, ast.Assign) else [node.target])
               for target in (top.elts if isinstance(top, ast.Tuple) else [top])]
    return frozenset({name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names} |
                     {(target.value.id, target.attr) for target in targets if isinstance(target, ast.Attribute)
                      and isinstance(target.value, ast.Name) and target.value.id in classes})


def rewrapped(now, before) -> bool:
    """Whether ``now`` is a wrapper (`functools.wraps`) whose code lies outside the repository around ``before``, as
    torch rebinds an optimizer class's ``step`` on its first instance; a repository-defined one (a test's spy) is not."""
    code = getattr(now, "__code__", None)
    if code is None or Path(code.co_filename).resolve().is_relative_to(REPO):
        return False
    seen = set()
    while hasattr(now, "__wrapped__") and id(now) not in seen:
        seen.add(id(now))
        now = now.__wrapped__
        if now is before:
            return True
    return False


class Pristine:
    """The engine's module and class bindings as imported (kept alive, compared by identity), no engine module,
    class or container patched through the test runner's monkeypatch or `mock.patch.dict` (`watch`: also a name
    added), every engine `ContextVar` at its import-time value (no log, memo or probe of a caller's open) and no
    search budget or branch recording open, no profile, trace or `sys.monitoring` tool watching, the suite's steering
    variables (`variables`) and torch's default dtype: a call made otherwise is not a function of its input alone, or
    is observed. Not watched: patches inside torch, numpy or the tests' own helpers (an engine binding to such a
    module is compared, the module's contents are not)."""

    def __init__(self):
        self.seen: dict[str, dict] = {}
        self.environ = self.variables()
        self.pending = False    # an engine module was still being imported at the last note
        self.noting = False     # (a snapshot's own imports note nothing)
        self.patching: dict[int, object] = {}    # id -> a patcher holding an engine patch
        self.opaque: set[int] = set()       # the patchers among them holding an engine container or instance patched
        self.contexts: dict[ContextVar, object] = {}     # engine context variable -> its value as imported

    def watch(self) -> None:
        """Note patches of engine modules, classes and containers by `MonkeyPatch.setattr` / `delattr` / `setitem` /
        `delitem` and `mock.patch.dict`, until undone."""
        from _pytest.monkeypatch import MonkeyPatch, derive_importpath
        from unittest import mock
        pristine = self

        def attribute(original):
            @functools.wraps(original)
            def patched(patcher, target, *args, **kwargs):
                owner = derive_importpath(target, False)[1] if isinstance(target, str) else target
                if pristine.engine_owner(owner):
                    pristine.patching[id(patcher)] = patcher
                return original(patcher, target, *args, **kwargs)
            return patched

        def item(original):
            @functools.wraps(original)
            def patched(patcher, dic, *args, **kwargs):
                if pristine.engine_container(dic) or pristine.engine_instance_dict(dic):
                    pristine.patching[id(patcher)] = patcher
                    pristine.opaque.add(id(patcher))
                return original(patcher, dic, *args, **kwargs)
            return patched

        def undo(original):
            @functools.wraps(original)
            def undone(patcher, *args, **kwargs):
                pristine.patching.pop(id(patcher), None)
                pristine.opaque.discard(id(patcher))
                return original(patcher, *args, **kwargs)
            return undone

        def entering(original):
            @functools.wraps(original)
            def entered(patcher):
                found = original(patcher)
                if pristine.engine_container(patcher.in_dict):
                    pristine.patching[id(patcher)] = patcher
                    pristine.opaque.add(id(patcher))
                return found
            return entered
        MonkeyPatch.setitem, MonkeyPatch.delitem = item(MonkeyPatch.setitem), item(MonkeyPatch.delitem)
        MonkeyPatch.setattr, MonkeyPatch.delattr = attribute(MonkeyPatch.setattr), attribute(MonkeyPatch.delattr)
        MonkeyPatch.undo = undo(MonkeyPatch.undo)
        patch_dict = type(mock.patch.dict({}))
        patch_dict._patch_dict = entering(patch_dict._patch_dict)
        patch_dict._unpatch_dict = undo(patch_dict._unpatch_dict)

    def engine_container(self, value) -> bool:
        return any(binding is value for bindings in self.seen.values() for binding in bindings.values())

    def engine_owner(self, value) -> bool:
        """An engine module, a class or container one binds, or an instance of an engine class."""
        return (getattr(value, "__name__", None) in self.seen or self.engine_container(value)
                or type(value).__module__ in self.seen)

    def engine_instance_dict(self, value) -> bool:
        """The ``__dict__`` of an instance of an engine class (`vars` of a primitive, say)."""
        frozen = gc.get_freeze_count()
        gc.unfreeze()       # get_referrers skips frozen objects (`conftest.module_boundary` freezes survivors)
        try:
            owners = gc.get_referrers(value)
        finally:
            if frozen:
                gc.freeze()
        return any(getattr(owner, "__dict__", None) is value and type(owner).__module__ in self.seen for owner in owners)

    def note(self) -> list[str]:
        """Snapshot each engine module whose import finished since the last note; their names."""
        if self.noting:
            return []
        self.noting = True
        try:
            return self._note()
        finally:
            self.noting = False

    def _note(self) -> list[str]:
        new, self.pending = [], False
        for name, module in list(sys.modules.items()):
            if name in self.seen or not (name == ENGINE or name.startswith(ENGINE + ".")) or module is None:
                continue
            spec = getattr(module, "__spec__", None)
            if spec is not None and getattr(spec, "_initializing", False):
                self.pending = True
                continue
            self.seen[name] = self.bindings(module)
            self.contexts |= {var: var.get(None) for key, var in vars(module).items()
                              if isinstance(var, ContextVar) and (name, key) not in METERS | MEMOS}
            new.append(name)
        return new

    @staticmethod
    def bindings(module) -> dict:
        """Each binding, the module's class attributes too, but its own state (`own_state`: a counter, a lazily bound
        import, a class held memo)."""
        found, managed = {}, own_state(getattr(module, "__file__", None))
        for key, value in list(vars(module).items()):
            if key in managed:
                continue
            found[key] = value
            if isinstance(value, type) and value.__module__ == module.__name__:
                found.update({(key, attribute): item for attribute, item in list(vars(value).items())
                              if (key, attribute) not in managed})
        return found

    @staticmethod
    def variables() -> dict:
        """The variables steering the suite (PYTHONHASHSEED, TE_*); the engine reads none."""
        return {key: value for key, value in os.environ.items() if key == "PYTHONHASHSEED" or key.startswith("TE_")}

    def patches(self) -> tuple["Patch", ...] | None:
        """The engine functions a tracked monkeypatch rebinds on an engine module or class (`Patch`), or None when the
        engine differs from its import otherwise: an observer, a patched container or instance, a rebound value holding
        no code (a constant), a name added or deleted, or a binding changed but through such a patch."""
        torch, monitoring = sys.modules.get("torch"), getattr(sys, "monitoring", None)
        exponents, semantics = sys.modules.get(f"{ENGINE}.exponents"), sys.modules.get(f"{ENGINE}.rulelang.semantics")
        if self.variables() != self.environ or (
                torch is not None and torch.get_default_dtype() is not torch.float32) or any(     # torch's own default
                monitoring is not None and monitoring.get_tool(tool) is not None for tool in range(6)) or (
                sys.getprofile() or sys.gettrace() or semantics is not None and semantics._recording) or any(
                var.get(None) is not value for var, value in self.contexts.items()) or (
                exponents is not None and exponents.search_steps_remaining() is not None):
            return None
        if self.opaque:
            return None
        found = {}
        for patcher in self.patching.values():
            for owner, name, _ in patcher._setattr:
                slot = self.slot(owner, name)
                if slot is None and self.engine_owner(owner):
                    return None
                if slot is not None:
                    found[slot] = getattr(owner, name, None)
        patches = []
        for (module, key), now in found.items():
            original = self.seen[module].get(key)
            if rewrapped(now, original):
                continue
            before, after = code_keys(original), code_keys(now)
            if not before or not after:
                return None
            owner, name = key if isinstance(key, tuple) else (None, key)
            if owner is None and getattr(original, "__module__", None) != module:
                before = frozenset()        # an alias (``from x import f``): its code runs whoever calls it
            patches.append(Patch(module, owner, name, before | after))
        for name, before in self.seen.items():
            module = sys.modules.get(name)
            if module is None:
                return None
            now = self.bindings(module)
            if any(now.get(key, before) is not value and not rewrapped(now.get(key, before), value)
                   and (name, key) not in found for key, value in before.items()):
                return None
        return tuple(patches)

    def slot(self, owner, name: str):
        """The key of an engine module's binding ``name`` (module, name), or of an attribute of a class an engine module
        defines and binds (module, (class, name)); None for another owner."""
        if isinstance(owner, types.ModuleType) and owner.__name__ in self.seen:
            return owner.__name__, name
        if isinstance(owner, type) and self.seen.get(owner.__module__, {}).get(owner.__name__) is owner:
            return owner.__module__, (owner.__name__, name)
        return None


pristine = Pristine()


@dataclasses.dataclass(frozen=True)
class Patch:
    """A rebound engine function: its module, its class (None for a module's binding), its name, and the code
    (`code_key`) of its current value and of its original (but one a module binds by import from another)."""
    module: str
    owner: str | None
    name: str
    code: frozenset[str]


def code_key(code: types.CodeType) -> str:
    return f"{code.co_filename}:{code.co_firstlineno}:{code.co_qualname}"


def code_keys(value) -> frozenset[str]:
    """The code ``value`` runs when called or read: a function's, through wrappers, methods, partials and properties."""
    found, seen, todo = set(), set(), [value]
    while todo:
        item = todo.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(getattr(item, "__code__", None), types.CodeType):
            found.add(code_key(item.__code__))
        if isinstance(item, (types.FunctionType, types.MethodType, staticmethod, classmethod, property,
                             functools.partial)) or hasattr(item, "__wrapped__"):
            todo.extend(getattr(item, part) for part in ("__wrapped__", "__func__", "fget", "fset", "fdel", "func")
                        if getattr(item, part, None) is not None)
    return frozenset(found)


class Reads(typing.NamedTuple):
    """What a call read (`code_reads`) in the code objects it started, and their `code_key`s."""
    slots: frozenset[str]
    attributes: frozenset[str]
    code: frozenset[str]

    def touch(self, patches) -> bool:
        """Whether the call could read a patched function: by its slot (a module's binding) or as an attribute, or by
        running its code reached by a name built at run time (a dunder is looked up implicitly)."""
        return any(p.name.startswith("__") or p.name in self.attributes or p.code & self.code or (
            p.owner is None and f"{p.module}:{p.name}" in self.slots) for p in patches)


IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")


def string_names(text: str) -> set[str]:
    """The names a string could look up (`getattr`, a dotted path): itself if a name, the parts of a dotted path."""
    if IDENTIFIER.fullmatch(text):
        return {text}
    return {part for path in DOTTED.findall(text) for part in path.split(".")}


@functools.cache
def code_reads(code: types.CodeType, module: str | None) -> tuple[frozenset[str], frozenset[str]]:
    """The slots ("module:name") of its globals ``code`` of ``module`` loads, and the attribute names it loads (``from
    x import name`` included) or the strings it loads name; the globals of code of no known module count as
    attributes."""
    slots, attributes, constants = set(), set(), []
    for instruction in dis.get_instructions(code):
        op, value = instruction.opname, instruction.argval
        if op in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS") and module:
            slots.add(f"{module}:{value}")
        elif op in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS", "LOAD_ATTR", "LOAD_SUPER_ATTR",
                    "IMPORT_FROM"):
            attributes.add(value)
        elif op in ("LOAD_CONST", "RETURN_CONST"):    # (a docstring is no constant the code loads)
            constants.append(value)
    todo = list(constants)
    while todo:
        item = todo.pop()
        if isinstance(item, str):
            attributes |= string_names(item)
        elif isinstance(item, (tuple, frozenset)):
            todo.extend(item)
    return frozenset(slots), frozenset(attributes)


def called(function, args, kwargs) -> tuple[bool, object]:
    try:
        return False, function(*args, **kwargs)
    except Exception as error:
        return True, error


def recorded(function, args, kwargs) -> tuple[bool, object, "Reads"]:
    """`called`, and its `Reads`."""
    monitoring, started = sys.monitoring, []

    def start(code, offset):
        started.append(code)
        return monitoring.DISABLE
    tool = next(t for t in range(6) if monitoring.get_tool(t) is None)
    monitoring.use_tool_id(tool, "derive_cache")
    try:
        monitoring.register_callback(tool, monitoring.events.PY_START, start)
        monitoring.set_events(tool, monitoring.events.PY_START)
        monitoring.restart_events()
        try:
            raised, value = called(function, args, kwargs)
        finally:
            monitoring.set_events(tool, 0)
    finally:
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)
    modules = {getattr(loaded, "__file__", None): name for name, loaded in list(sys.modules.items())}
    slots, attributes = set(), set()
    for code in started:
        found = code_reads(code, modules.get(code.co_filename))
        slots |= found[0]
        attributes |= found[1]
    return raised, value, Reads(frozenset(slots), frozenset(attributes), frozenset(map(code_key, started)))


def paths(root) -> dict[int, tuple]:
    """id -> the first path (breadth first) from ``root`` to each object reachable through tuples, lists, dicts
    (key or value by position) and instance attributes other than filled memos (`memos`: an equal key need not have
    them); atoms are not tracked."""
    found, queue = {}, [(root, ())]
    for value, path in queue:
        if isinstance(value, ATOMS) or isinstance(value, type) or id(value) in found:
            continue
        found[id(value)] = path
        if isinstance(value, (tuple, list)):
            queue.extend((item, (*path, ("i", index))) for index, item in enumerate(value))
        elif isinstance(value, dict):
            for index, (key, item) in enumerate(value.items()):
                queue.extend([(key, (*path, ("k", index))), (item, (*path, ("v", index)))])
        elif hasattr(value, "__dict__") and not callable(value):
            queue.extend((item, (*path, ("a", name))) for name, item in vars(value).items()
                         if name not in memos(type(value)))
    return found


def follow(root, path: tuple):
    for kind, step in path:
        if kind == "i":
            root = root[step]
        elif kind == "a":
            root = vars(root)[step]
        else:
            key, item = list(root.items())[step]
            root = key if kind == "k" else item
    return root


def engine_globals(seen: dict[str, dict]) -> dict[int, tuple]:
    """id -> ("global", module, name) of each engine module binding (``seen``, `Pristine.seen`) that is an instance
    (a sentinel, a constant)."""
    return {id(value): ("global", module, name) for module, found in seen.items()
            for name, value in found.items() if isinstance(name, str) and not isinstance(value, ATOMS)
            and not isinstance(value, (type, types.ModuleType, types.FunctionType))}


class _Shared(pickle.Pickler):
    def __init__(self, file, shared, objects, seen):
        super().__init__(file, protocol=5)
        self.shared, self.objects, self.globals = shared, objects, engine_globals(seen)

    def persistent_id(self, obj):
        path = self.shared.get(id(obj))
        if path is not None and self.objects.get(id(obj)) is obj:
            return path
        return self.globals.get(id(obj))


class _Bound(pickle.Unpickler):
    def __init__(self, file, root):
        super().__init__(file)
        self.root = root

    def persistent_load(self, path):
        if path and path[0] == "global":     # a module this process has not imported yet (a lazy import's)
            return getattr(importlib.import_module(path[1]), path[2])
        return follow(self.root, path)


def _objects(root, found: dict) -> dict:
    """id -> object of ``found``'s paths (kept alive and checked against id reuse)."""
    return {key: follow(root, path) for key, path in found.items()}


def encode(raised: bool, value, root, seen: dict[str, dict]) -> bytes | None:
    """The outcome's entry bound to ``root`` (the module's docstring), or None when it cannot be shared."""
    if raised and (value.__cause__ is not None or value.__context__ is not None):
        return None
    shared = paths(root)
    buffer = io.BytesIO()
    try:
        _Shared(buffer, shared, _objects(root, shared), seen).dump((raised, value))
        _Bound(io.BytesIO(buffer.getvalue()), root).load()
    except Exception:
        return None
    return buffer.getvalue()


def write(path: Path, data: bytes) -> None:
    fd, temp = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(fd, "wb") as file:
        file.write(data)
    os.replace(temp, path)


def blob_strings(blob: bytes) -> frozenset[str]:
    """The names the strings of the pickle ``blob`` could look up (`string_names`): a call's arguments' data."""
    return frozenset().union(*(string_names(arg) for op, arg, _ in pickletools.genops(blob) if isinstance(arg, str)
                               and op.name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE")))


def foreign(value) -> bool:
    """Whether ``value`` (or its class) is defined outside the engine and every library: a test's, made on this
    process's engine."""
    module = getattr(value if isinstance(value, (type, types.FunctionType)) else type(value), "__module__", None)
    if module is None or module.partition(".")[0] in (ENGINE, *sys.stdlib_module_names):
        return False
    file = getattr(sys.modules.get(module), "__file__", None)
    return file is None or not any(Path(file).resolve().is_relative_to(path) for path in LIBRARIES)


LIBRARIES = {Path(sysconfig.get_path(kind)).resolve() for kind in ("stdlib", "platstdlib", "purelib", "platlib")}


def registrations() -> tuple["Patch", ...]:
    """Each container an engine module or class binds that holds a `foreign` key or item (a test's registration, made
    in place), as a `Patch` holding no code: a call reading one is not the call a fresh import makes."""
    found = []
    for module, bindings in pristine.seen.items():
        for key, value in bindings.items():
            items = [*value.keys(), *value.values()] if isinstance(value, dict) else value if isinstance(
                value, (list, set, tuple)) else ()
            if any(foreign(item) for item in items):
                owner, name = key if isinstance(key, tuple) else (None, key)
                found.append(Patch(module, owner, name, frozenset()))
    return tuple(found)


class _ColdArgs(_Plain):
    """`_Plain`, an engine module's instance binding (a singleton the call may compare by identity) by reference."""

    def __init__(self, file):
        super().__init__(file, protocol=5)
        self.globals = engine_globals(pristine.seen)

    def persistent_id(self, obj):
        return self.globals.get(id(obj))


def cold_blob(asked: tuple) -> bytes | None:
    """``asked`` pickled for `cold_call`, or None when it does not pickle."""
    buffer = io.BytesIO()
    try:
        _ColdArgs(buffer).dump(asked)
    except Exception:
        return None
    return buffer.getvalue()


class Foreign(Exception):
    """Arguments naming a `foreign` class or function."""


class _Fresh(pickle.Unpickler):
    def find_class(self, module, name):
        found = super().find_class(module, name)
        if foreign(found):
            raise Foreign(module)
        return found

    def persistent_load(self, path):
        return getattr(importlib.import_module(path[1]), path[2])


def cold_call(blob: bytes) -> tuple[Reads, bytes] | None:
    """In a forked child: the call ``blob`` pickles, made on a fresh import of the engine (no patch, no memo filled):
    its `Reads` and entry; None when its arguments are `Foreign`, or it warns, edits its arguments or its outcome
    cannot be shared."""
    for name in [name for name in sys.modules if name == ENGINE or name.startswith(ENGINE + ".")]:
        del sys.modules[name]
    try:
        root = _Fresh(io.BytesIO(blob)).load()
    except Foreign:
        return None
    module, name, args, kwargs = root
    function, before = getattr(importlib.import_module(module), name), encode_plain(root)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raised, value, reads = recorded(function, args, kwargs)
    if caught or encode_plain(root) != before:
        return None
    seen = {found: Pristine.bindings(loaded) for found, loaded in list(sys.modules.items())
            if found == ENGINE or found.startswith(ENGINE + ".")}
    entry = encode(raised, value, root, seen)
    attributes = reads.attributes | blob_strings(encode_plain((args, kwargs)))
    return None if entry is None else (reads._replace(attributes=attributes), entry)


def cold(blob: bytes) -> tuple[Reads, bytes] | None:
    """`cold_call` in a forked child (this process's engine, patches and memos untouched); a failure of the child
    raises, as does its outlasting `COLD_SECONDS`."""
    read, written = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)     # a fork of a process with threads
        pid = os.fork()
    if pid == 0:
        try:
            os.close(read)
            try:
                found = False, cold_call(blob)
            except BaseException:
                found = True, traceback.format_exc()
            with os.fdopen(written, "wb") as file:
                file.write(pickle.dumps(found, protocol=5))
        finally:
            os._exit(0)
    os.close(written)
    chunks, deadline, poll = [], time.monotonic() + COLD_SECONDS, select.poll()
    poll.register(read, select.POLLIN)
    try:
        while poll.poll(max(0.0, deadline - time.monotonic()) * 1000):
            if not (chunk := os.read(read, 1 << 20)):
                break
            chunks.append(chunk)
        else:
            os.kill(pid, signal.SIGKILL)
            raise TimeoutError(f"derive_cache: the cold call outlasted {COLD_SECONDS} s")
    finally:
        os.close(read)
        os.waitpid(pid, 0)
    failed, found = pickle.loads(b"".join(chunks))
    if failed:
        raise RuntimeError(f"derive_cache: the cold call failed:\n{found}")
    return found


def share_cold(path: Path, blob: bytes | None) -> Reads | None:
    """Write the `Reads` of the `cold` call ``blob`` pickles (`cold_blob`) beside ``path``, and its entry there if none
    is; a refusal (None) when it cannot be made, outlasts `COLD_SECONDS` or reads one of the `registrations`."""
    try:
        reads, entry = (cold(blob) if blob is not None else None) or (None, None)
    except TimeoutError:        # (a patch may be what ends the call)
        reads = entry = None
    if reads is not None and reads.touch(registrations()):
        reads = entry = None
    if entry is not None and not path.exists():
        write(path, entry)
    write(path.with_suffix(".reads"), pickle.dumps(reads, protocol=5))
    return reads


def wrap(original):
    module, name = original.__module__, original.__name__

    def call(*args, **kwargs):
        root = disk_cache.ROOT
        if depth[0] or root is None:
            return original(*args, **kwargs)
        asked = (module, name, args, kwargs)
        blob = encode_plain(asked)
        patches = None if blob is None else pristine.patches()
        if patches is None or patches and not hasattr(sys, "monitoring"):     # (Python 3.12+ records reads)
            return original(*args, **kwargs)
        folder = root / "derive_cache" / run[0]
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = folder / f"{hashlib.sha256(blob).hexdigest()}.pkl"
        with filelock.FileLock(f"{path}.lock"):
            known = path.with_suffix(".reads")
            reads = pickle.loads(known.read_bytes()) if patches and known.exists() else None
            if path.exists() and (not patches or reads is not None and not reads.touch(patches)):
                raised, value = _Bound(io.BytesIO(path.read_bytes()), asked).load()
                return outcome(raised, value)
            mark = path.with_suffix(".asked")
            if patches and not known.exists() and mark.exists():    # asked again
                reads = share_cold(path, cold_blob(asked))
                if reads is not None and not reads.touch(patches):
                    raised, value = _Bound(io.BytesIO(path.read_bytes()), asked).load()
                    return outcome(raised, value)
            elif not (patches and known.exists()):
                depth[0] += 1
                start = time.perf_counter()
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        if patches:
                            raised, value, reads = recorded(original, args, kwargs)
                        else:
                            raised, value = called(original, args, kwargs)
                finally:
                    depth[0] -= 1
                for warned in caught:   # (shown again under the caller's filters)
                    warnings.warn_explicit(warned.message, warned.category, warned.filename, warned.lineno,
                                           source=warned.source)
                if encode_plain(asked) == blob and not caught and time.perf_counter() - start >= MIN_SECONDS:
                    if not patches and (entry := encode(raised, value, asked, pristine.seen)) is not None:
                        write(path, entry)
                    elif patches and not reads.touch(patches):    # (a patch read here, normally read cold too)
                        write(mark, b"")
                return outcome(raised, value)
        return original(*args, **kwargs)     # a patched function the call reads
    # filed as the engine's, by file (a forward-state digest, `frontend._library`, reads it by name, not through the
    # cache) and by module (a caller walk, `solve._warning_without_core`, passes over it as over the engine's frames)
    filed = types.FunctionType(call.__code__.replace(co_filename=original.__code__.co_filename),
                               _Named(__name__=module), None, None, call.__closure__)
    return functools.update_wrapper(filed, original)


def outcome(raised: bool, value):
    if raised:
        raise value
    return value


class _Named(dict):
    """A wrapper's globals: this module's, read live, under the wrapped function's module name."""

    def __missing__(self, key):
        return globals()[key]


def noting(original):
    """An import function that snapshots each engine module as its import finishes (`Pristine.note`)."""
    count = [0]

    @functools.wraps(original)
    def imported(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            if len(sys.modules) != count[0] or pristine.pending:
                count[0] = len(sys.modules)
                pristine.note()
    return imported


def install(nonce: str) -> None:
    """Route this process's boundary calls through the cache of run ``nonce``, and snapshot engine modules as they are
    imported."""
    run[0] = nonce
    bootstrap = sys.modules["importlib._bootstrap"]
    pristine.watch()
    builtins.__import__ = noting(builtins.__import__)
    bootstrap._gcd_import = noting(bootstrap._gcd_import)
    for module_name, function in BOUNDARIES:
        module = importlib.import_module(module_name)
        setattr(module, function, wrap(getattr(module, function)))
        pristine.note()
        pristine.seen[module_name] = pristine.bindings(module)     # the cache's wrappers are the bindings as imported
