"""Deep content fingerprints of values, code and classes: what the derivation cache keys and checks (`manifest`).

A fingerprint is a SHA-256 over a tagged stream of a value's content, shared and cyclic references written as
back-references in visit order (never by address), so equal content in any process gives equal bytes. A value with
hidden state (a C object, a weak map) raises `Unhashable`. Code is fingerprinted without its file name and line
table. Objects declared with `memo` (a cache whose content never changes a result) and functools caches count by
type alone: that their content never changes a result is one assumption here; the other, that a builtin bound to an
opaque C object (an extension's function record) is its name and docstring, its code being its library's."""
from __future__ import annotations

import ctypes
import enum
import functools
import hashlib
import io
import os
import re
import struct
import sys
import threading
import types
import typing
import weakref
from contextvars import ContextVar
from decimal import Decimal
from fractions import Fraction
from pathlib import PurePath

_MEMOS: dict[int, object] = {}      # id -> the object, or a weak reference to it dropping the id as it dies
_MEMOS[id(_MEMOS)] = _MEMOS
_MISSING = object()
_LOCKS = (type(threading.Lock()), type(threading.RLock()))
_DESCRIPTORS = (types.MethodDescriptorType, types.WrapperDescriptorType, types.GetSetDescriptorType,
                types.MemberDescriptorType, types.ClassMethodDescriptorType, types.MethodWrapperType)
_TYPING = (typing.ForwardRef, types.GenericAlias, types.UnionType, typing.TypeVar)
_CONTAINERS = (tuple, list, dict, set, frozenset)
# a builtin base's own content, read past any override of the subclass
_BUILTIN_BASES = {tuple: tuple, list: list, dict: dict, set: set, frozenset: frozenset, int: int.__index__,
                  str: str.__str__, float: float.__float__, bytes: bytes.__bytes__,
                  Fraction: lambda q: Fraction(q.numerator, q.denominator)}


# the runtime's own entries in a namespace: a module's builtins and import state, warnings', copyreg's and abc's caches
RUNTIME = frozenset({"__builtins__", "__loader__", "__spec__", "__warningregistry__", "__slotnames__", "_abc_impl"})


class Unhashable(Exception):
    """A value with no content fingerprint."""


def memo(obj):
    """Declare ``obj`` a memo: its content never changes a result, so a fingerprint reads its type alone. One a weak
    reference reaches is not kept alive (a per-instance memo: `MemoDict`); others are held."""
    key = id(obj)
    try:
        _MEMOS[key] = weakref.ref(obj, lambda _: _MEMOS.pop(key, None))
    except TypeError:
        _MEMOS[key] = obj
    return obj


REPLAYED: set = memo(set())     # the ContextVars declared `replayed`


def replayed(var):
    """Declare ``var`` (a ``ContextVar``) a log a derive writes into that a derivation cache hit replays: what it
    gains holds no object identity (`derivation_cache`)."""
    REPLAYED.add(var)
    return var


class MemoDict(dict):
    """A dict a weak reference reaches: a per-instance `memo` that dies with its owner."""
    __slots__ = ("__weakref__",)


class MemoList(list):
    __slots__ = ("__weakref__",)


MEMO_CONTAINERS = {dict: MemoDict, list: MemoList, set: set}       # a set takes weak references as it is


def heap_type(cls: type) -> bool:
    """Whether ``cls`` is defined in Python (its state is its ``__dict__`` and slots): a heap type whose instances are
    its first builtin base's plus one pointer per slot (an extension's heap type, such as pybind11's, holds C state)."""
    if not cls.__flags__ & (1 << 9):
        return False
    solid = next(b for b in cls.__mro__ if not b.__flags__ & (1 << 9))
    return cls.__basicsize__ == solid.__basicsize__ + 8 * len(slot_names(cls))


def reference(cls: type) -> str:
    """A class or function's importable name."""
    return f"{cls.__module__}:{cls.__qualname__}"


class Fingerprint:
    """A running fingerprint; ``strings`` collects every string met and the names in every function's code (a manifest
    follows what a function it reads calls, run or not), ``classes`` the class of every instance met, ``modules`` the
    module of every function met."""

    def __init__(self):
        self._hash = hashlib.sha256()
        self._out = bytearray()     # tokens not yet hashed
        self.seen: dict[int, int] = {}      # id -> visit index of every object met (`encoding` reads it)
        self.held: list = []        # the objects met, in visit order (held, so no id is reused while this runs)
        self.strings: set[str] = set()
        self.classes: dict[type, None] = {}
        self.modules: set[str] = set()

    def digest(self) -> bytes:
        self._hash.update(self._out)
        self._out.clear()
        return self._hash.digest()

    def _put(self, tag: bytes, payload: bytes = b"") -> None:
        self._out += tag
        self._out += len(payload).to_bytes(8, "little")
        self._out += payload

    def add(self, value) -> Fingerprint:
        stack = [value]
        while stack:
            stack.extend(reversed(self._one(stack.pop())))
            if len(self._out) > 1 << 16:
                self._hash.update(self._out)
                self._out.clear()
        return self

    def _one(self, value) -> list:
        """Write ``value``'s own tokens; return the values that follow it, in order."""
        t = type(value)
        if t is str:
            self.strings.add(value)
            self._put(b"s", value.encode("utf-8", "surrogatepass"))
            return []
        token = atom(value, t)
        if token is not None:
            self._put(*token)
            return []
        key = id(value)
        if key in self.seen:
            self._put(b"r", str(self.seen[key]).encode())
            return []
        self.seen[key] = len(self.held)
        self.held.append(value)
        return self._object(value, t)

    def _many(self, tag: bytes, items) -> list:
        items = list(items)
        self._put(tag, str(len(items)).encode())
        return items

    def _object(self, value, t: type) -> list:
        if id(value) in _MEMOS:
            self._put(b"memo", reference(t).encode())
        elif isinstance(value, functools._lru_cache_wrapper):
            self._put(b"memo", reference(t).encode())
            return [value.__wrapped__, tuple(sorted(value.cache_parameters().items()))]
        elif t in _CONTAINERS or t is types.MappingProxyType:
            return self._many(t.__name__.encode(), items(value, t))
        elif isinstance(value, type):
            self._put(b"class", reference(value).encode())
        elif isinstance(value, types.ModuleType):     # a module subclass too (torch's op namespaces)
            self._put(b"module", value.__name__.encode())
        elif t is types.FunctionType:     # its attributes other than __wrapped__ are anyone's markers
            self._put(b"function", reference(value).encode() + code_digest(value.__code__))
            self.strings |= code_names(value.__code__)
            if isinstance(value.__module__, str):
                self.modules.add(value.__module__)
            return [value.__defaults__, value.__kwdefaults__, tuple(map(cell_contents, value.__closure__ or ())),
                    getattr(value, "__wrapped__", None)]
        elif t is types.CodeType:
            self._put(b"code", code_digest(value))
            self.strings |= code_names(value)
        elif t is types.GeneratorType and value.gi_frame is not None and not value.gi_running | value.gi_suspended:
            self._put(b"generator", code_digest(value.gi_code))     # not started: its code and arguments
            return [dict(value.gi_frame.f_locals)]
        elif t is types.MethodType:
            self._put(b"method")
            return [value.__func__, value.__self__]
        elif t is types.BuiltinFunctionType:
            self._put(b"builtin", f"{value.__module__}:{value.__qualname__}".encode())
            owner = value.__self__
            if owner is None or type(owner) is types.ModuleType or _named(value):
                return []
            # bound to an opaque C object (an extension's function record): its code is its library's
            return [value.__doc__] if _opaque(owner) else [owner]
        elif isinstance(value, _DESCRIPTORS):
            self._put(b"descriptor", f"{t.__name__}:{getattr(value, '__objclass__', t).__qualname__}."
                                     f"{getattr(value, '__name__', '')}".encode())
        elif t in (staticmethod, classmethod):
            self._put(t.__name__.encode())
            return [value.__func__]
        elif t is property:
            return self._many(b"property", (value.fget, value.fset, value.fdel))
        elif t is functools.partial:
            return self._many(b"partial", (value.func, value.args, value.keywords))
        elif isinstance(value, enum.Enum) or _member(value, t):     # by name and value (its class holds it by name)
            self._put(b"enum", f"{reference(t)}.{value.name}".encode())
            self.classes[t] = None
            return [value.value]
        elif t is ContextVar:     # its value here; a memo it holds reads as unset (made lazily, it changes no result)
            self._put(b"contextvar", value.name.encode())
            current = value.get(_MISSING)
            return ["<unset>" if current is _MISSING or id(current) in _MEMOS else current]
        elif isinstance(value, _LOCKS):
            self._put(b"lock")
        elif isinstance(value, _TYPING) or t.__module__ == "typing":
            self._put(b"typing", repr(value).encode())
        elif t is struct.Struct:
            self._put(b"struct", value.format.encode())
        elif t is re.Pattern:
            self._put(b"pattern", f"{value.flags}:".encode() + repr(value.pattern).encode())
        elif isinstance(value, (Decimal, PurePath)):
            self._put(b"str", f"{reference(t)}:{value}".encode())
        elif t.__module__ == "torch" and t.__name__ in ("dtype", "device", "layout", "memory_format", "qscheme",
                                                                 "FunctionSchema"):
            self._put(b"torch", str(value).encode())
        elif isinstance(value, ctypes.CDLL):
            self._put(b"library", str(value._name).encode())       # its content: the libraries' (`manifest`)
        elif isinstance(value, ctypes._CFuncPtr):
            self._put(b"symbol", str(getattr(value, "__name__", "")).encode())
        elif (numpy := sys.modules.get("numpy")) is not None and isinstance(value, (
                numpy.ndarray, numpy.generic, numpy.dtype, numpy.ufunc, numpy.random.RandomState,
                type(numpy.sum))):
            self._numpy(value, numpy)
        else:
            kind, parts = instance_state(value, t)
            self.classes[t] = None
            self._put(b"instance", f"{kind} {reference(t)}".encode())
            return list(parts)
        return []

    def _numpy(self, value, numpy) -> None:
        if isinstance(value, numpy.ufunc):
            self._put(b"ufunc", value.__name__.encode())
        elif isinstance(value, type(numpy.sum)):      # a numpy function (its dispatcher), pinned by numpy's version
            self._put(b"numpy function", f"{value.__module__}:{value.__qualname__}".encode())
        elif isinstance(value, numpy.random.RandomState):
            self._put(b"random state")
            self.add(value.get_state(legacy=False))
        elif isinstance(value, numpy.dtype):
            self._put(b"dtype", value.str.encode())
        elif value.dtype.hasobject:
            raise Unhashable("a numpy array of objects")
        else:
            self._put(b"ndarray", f"{type(value).__name__}:{value.dtype.str}:{value.shape}".encode() + value.tobytes())


def atom(value, t: type) -> tuple[bytes, bytes] | None:
    """An immutable scalar's (tag, payload), else None."""
    if t is str:
        return b"s", value.encode("utf-8", "surrogatepass")
    if t is int or t is bool:
        return (b"i" if t is int else b"b"), repr(value).encode()
    if t is float:
        return b"f", value.hex().encode()
    if value is None or value is Ellipsis or value is NotImplemented:
        return b"c", repr(value).encode()
    if t is object:     # a sentinel: no content
        return b"o", b""
    if t is bytes:
        return b"y", value
    if t is Fraction:
        return b"q", f"{value.numerator}/{value.denominator}".encode()
    if t is complex:
        return b"j", f"{value.real.hex()},{value.imag.hex()}".encode()
    return None


def items(value, t: type):
    """A container's items: a mapping's keys and values interleaved in its order, a set's ordered by their own
    fingerprints (its iteration order is its table's, which a copy need not keep), a sequence's in order."""
    if t in (dict, types.MappingProxyType):
        return [x for kv in value.items() for x in kv]
    return sorted(value, key=digest) if t in (set, frozenset) else value


def instance_state(value, t: type) -> tuple[str, tuple]:
    """A Python-defined class's instance state, by the protocol its class follows: ``("reduce", (callable, args,
    state...))`` where it defines ``__reduce__`` (its portable state, as pickled), else ``("state", (builtin base's
    content, exception args, its declared ``__getstate__`` or its ``__dict__`` without cached properties, its
    slots))``. Raises `Unhashable` for a C object or one holding a C base's state."""
    if isinstance(value, (io.IOBase, weakref.ref, weakref.WeakKeyDictionary, weakref.WeakValueDictionary,
                          weakref.WeakSet)):
        raise Unhashable(f"a {reference(t)} has no content fingerprint")
    if any("__reduce__" in vars(c) for c in t.__mro__ if c is not object):
        reduced = value.__reduce__()
        return "reduce", ((f"{t.__module__}:{reduced}",) if isinstance(reduced, str) else tuple(reduced))
    if not heap_type(t):
        raise Unhashable(f"a {reference(t)} has no content fingerprint")
    bases = [b for b in t.__mro__ if not heap_type(b) and b is not object]
    builtin = next((b for b in bases if b in _BUILTIN_BASES), None)
    hidden = [b for b in bases if b is not builtin and not issubclass(builtin or object, b)
              and not issubclass(b, BaseException)]
    if hidden:
        raise Unhashable(f"a {reference(t)} holds the state of {reference(hidden[0])}")
    if t.__getstate__ is not object.__getstate__:      # the state its class declares (caches left out)
        state = value.__getstate__()
    else:
        state = {k: v for k, v in getattr(value, "__dict__", {}).items()
                 if not isinstance(getattr(t, k, None), functools.cached_property)}
    return "state", (None if builtin is None else _BUILTIN_BASES[builtin](value),
                     value.args if isinstance(value, BaseException) else None, state,
                     tuple(slot_value(value, name) for name in slot_names(t)))


def _named(value) -> bool:
    """Whether ``value`` is what its module's attribute path ``__qualname__`` names (a version-pinned builtin, not a
    method of some C object's state)."""
    owner = sys.modules.get(getattr(value, "__module__", None) or "")
    for part in getattr(value, "__qualname__", "").split("."):
        owner = getattr(owner, part, None)
    return owner is value


def _opaque(value) -> bool:
    """Whether ``value`` is a C object with no state a fingerprint reads (no Python state, no ``__reduce__``)."""
    t = type(value)
    return not (heap_type(t) or t in _CONTAINERS or atom(value, t) is not None or isinstance(value, type)
                or any("__reduce__" in vars(c) for c in t.__mro__ if c is not object))


def _member(value, t: type) -> bool:
    """Whether ``value`` is a member of an extension's enum (pybind11's: ``__members__`` by name)."""
    members = getattr(t, "__members__", None)
    found = members.get(getattr(value, "name", None)) if isinstance(members, dict) else None
    return type(found) is t and found == value


def cell_contents(cell):
    try:
        return cell.cell_contents
    except ValueError:      # an empty cell
        return _EMPTY


class _Empty:
    """An empty closure cell's stand-in."""


_EMPTY = memo(_Empty())


def slot_names(t: type) -> tuple[str, ...]:
    names = []
    for c in reversed(t.__mro__):
        slots = c.__dict__.get("__slots__", ())
        names.extend((slots,) if isinstance(slots, str) else slots)
    return tuple(n for n in dict.fromkeys(names) if n not in ("__dict__", "__weakref__"))


def slot_value(value, name: str):
    return getattr(value, name, _EMPTY)


def digest(value) -> bytes:
    return Fingerprint().add(value).digest()


_CODES: dict[int, tuple[types.CodeType, bytes]] = memo({})    # by identity: equal code objects may differ in qualname


def code_digest(code: types.CodeType) -> bytes:
    """A code object's content, nested code included, without its file name, line numbers or positions."""
    found = _CODES.get(id(code))
    if found is None:
        found = _CODES[id(code)] = (code, _code_digest(code))
    return found[1]


def _code_digest(code: types.CodeType) -> bytes:
    h = hashlib.sha256()
    for part in (code.co_code, code.co_exceptiontable, repr((code.co_names, code.co_varnames, code.co_cellvars,
                 code.co_freevars, code.co_flags, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
                 code.co_nlocals, code.co_stacksize, code.co_qualname)).encode()):
        h.update(len(part).to_bytes(8, "little") + part)
    for const in code.co_consts:
        h.update(code_digest(const) if type(const) is types.CodeType else Fingerprint().add(const).digest())
    return h.digest()


_UNWRAP = ("__func__", "fget", "fset", "fdel", "func", "__wrapped__")


def functions_in(value):
    """The functions ``value`` holds: itself, and those under staticmethods, properties, partials, wrappers and
    closures."""
    seen, stack = set(), [value]
    while stack:
        v = stack.pop()
        if id(v) in seen:
            continue
        seen.add(id(v))
        if type(v) is types.FunctionType:
            yield v
            stack.extend(x for x in map(cell_contents, v.__closure__ or ()) if x is not _EMPTY)
        stack.extend(getattr(v, name) for name in _UNWRAP if getattr(v, name, None) is not None)


def generated(code: types.CodeType) -> bool:
    """Whether ``code`` was compiled from a string at run time (a dataclass's or namedtuple's methods)."""
    return not os.path.isabs(code.co_filename) and not code.co_filename.startswith("<frozen")


def code_names(code: types.CodeType) -> set[str]:
    """The names and string constants of ``code`` and the code nested in it."""
    names = set(code.co_names)
    for const in code.co_consts:
        if type(const) is str:
            names.add(const)
        elif type(const) is types.CodeType:
            names |= code_names(const)
        elif type(const) in (tuple, frozenset):
            names |= {c for c in const if type(c) is str}
    return names


def class_definition(cls: type) -> bytes:
    """What `class_definition` reads off each class in ``cls``'s MRO: its name, its own attribute names, its dataclass
    fields and the code it generated from strings (dataclass and namedtuple methods). Methods written in source are
    the code channel's (`manifest`), attribute values the namespaces'."""
    f = Fingerprint()
    for c in cls.__mro__:
        f._put(b"class", reference(c).encode())
        if not heap_type(c):
            continue
        own = {name: value for name, value in vars(c).items() if name not in RUNTIME}
        f.add(sorted(own))
        for name in sorted(own):
            for function in functions_in(own[name]):
                if generated(function.__code__):
                    f.add(name)
                    f._put(b"code", code_digest(function.__code__))
        fields = own.get("__dataclass_fields__")
        if fields is not None:
            for name, field in fields.items():
                f.add((name, field.default, field.default_factory, field.init, field.repr, field.hash,
                       field.compare, field.kw_only, repr(field.type)))
            f.add(repr(own.get("__dataclass_params__")))
    return f.digest()
