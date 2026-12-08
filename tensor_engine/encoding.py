"""A derivation's stored form (`derivation_cache`): a non-executable encoding decoded by a closed type table, no pickle.

The encoding is the fingerprint's walk (`fingerprint.Fingerprint`) written out: scalars, containers in iteration order,
back-references to objects met before (the inputs' first, so a decoded derivation shares the caller's graph as a
fresh one does), classes, enum members and functions by name, and instances by the state their class declares
(`fingerprint.instance_state`). Decoding builds only these: the code it runs is an engine class's ``__new__`` or
``__setstate__`` and, for a reduced instance, the engine class or function the entry names, called with the arguments it
holds; names resolve only to the engine's modules and the builtin classes listed here. An entry is therefore trusted
code input: local entries are the user's own, shared ones signed (`derivation_cache.share`).

A derive may annotate its inputs (an op's analysis attributes): `changes` records, against a `snapshot` taken
before, the new content of each input object it changed, and `apply` replays it on a hit's inputs."""
from __future__ import annotations

import enum
import hashlib
import sys
import types
from fractions import Fraction

from .fingerprint import (_EMPTY, _MEMOS, MEMO_CONTAINERS, Fingerprint, Unhashable, atom, heap_type, instance_state,
                          items, memo, reference, slot_names)

ENGINE = __name__.rsplit(".", 1)[0]
_CONTAINER_TAGS = {tuple: b"T", list: b"L", dict: b"D", set: b"S", frozenset: b"F"}
_IMMUTABLE = (tuple, frozenset)
_BUILTINS = {reference(t): t for t in (types.SimpleNamespace,)}     # the non-engine classes an instance may have


class Unencodable(Exception):
    """A value outside the closed type table, or one no decoding rebuilds."""


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte, n = n & 0x7F, n >> 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _global(ref: str):
    """The engine object named ``ref`` (``module:qualname``), or a listed builtin class."""
    if ref in _BUILTINS:
        return _BUILTINS[ref]
    module, qualname = ref.split(":", 1)
    if module.split(".")[0] != ENGINE or module not in sys.modules:
        raise Unencodable(f"{ref}: not in the type table")
    owner = sys.modules[module]
    for part in qualname.split("."):
        if not isinstance(owner, (type, types.ModuleType)) or part not in vars(owner):
            raise Unencodable(f"{ref}: not found")
        owner = vars(owner)[part]
        if isinstance(owner, (staticmethod, classmethod)):
            owner = owner.__func__
    return owner


def _resolved(ref: str):
    """The engine class or function, or listed builtin class, named ``ref``."""
    found = _global(ref)
    if not isinstance(found, type) and type(found) is not types.FunctionType:
        raise Unencodable(f"{ref}: not an engine class or function")
    return found


def _by_name(value) -> str:
    ref = reference(value)
    if (_resolved(ref) if ref not in _BUILTINS else _BUILTINS[ref]) is not getattr(value, "__func__", value):
        raise Unencodable(f"{ref}: not reachable by its name")
    return ref


class _Writer:
    def __init__(self, inputs: Fingerprint):
        self.seen = dict(inputs.seen)
        self.held = list(inputs.held)
        self.open: set[int] = set()       # immutable objects whose items are being written
        self.out = bytearray()

    def put(self, tag: bytes, payload: bytes = b"") -> None:
        self.out += tag + _varint(len(payload)) + payload

    def write(self, value) -> bytes:
        stack = [value]
        while stack:
            v = stack.pop()
            if type(v) is _Close:
                self.open.discard(v.key)
                continue
            stack.extend(reversed(self._one(v)))
        return bytes(self.out)

    def _one(self, value) -> list:
        t = type(value)
        token = atom(value, t)
        if token is not None:
            if t is object:
                raise Unencodable("a sentinel object() is identity, not content")
            self.put(*token)
            return []
        if value is _EMPTY:
            self.put(b"X")
            return []
        key = id(value)
        if key in self.seen:
            if key in self.open:
                raise Unencodable(f"a {reference(t)} holds itself through an immutable value")
            self.put(b"r", _varint(self.seen[key]))
            return []
        self.seen[key] = len(self.held)
        self.held.append(value)
        if id(value) in _MEMOS:     # a memo's content never changes a result: decoded empty
            base = next((b for b in MEMO_CONTAINERS if isinstance(value, b)), None)
            if base is None:
                raise Unencodable(f"a memo {reference(t)} is not a container")
            self.put(b"Y", base.__name__.encode())
            return []
        if t in _CONTAINER_TAGS:
            found = list(items(value, t))
            self.put(_CONTAINER_TAGS[t], _varint(len(found)))
            return self._closing(key, t, found)
        if isinstance(value, enum.Enum):
            self.put(b"E", f"{_by_name(t)}.{value.name}".encode())
            return []
        if isinstance(value, type) or t is types.FunctionType:
            self.put(b"C", _by_name(value).encode())
            return []
        if t is types.MethodType and isinstance(value.__self__, type):      # a classmethod reconstructor
            self.put(b"M", _by_name(value.__self__).encode() + b"." + value.__name__.encode())
            return []
        if not heap_type(t) or t.__module__.split(".")[0] != ENGINE and reference(t) not in _BUILTINS:
            raise Unencodable(f"a {reference(t)} is not in the type table")
        kind, parts = instance_state(value, t)
        if kind == "reduce" and len(parts) == 1:        # a singleton, pickled by its global name
            if _global(parts[0]) is not value:
                raise Unencodable(f"{parts[0]}: not the singleton it names")
            self.put(b"G", parts[0].encode())
            return []
        self.put(b"I", f"{kind} {_by_name(t)}".encode())
        self.put(b"n", _varint(len(parts)))
        immutable = kind == "reduce" or parts[0] is not None and type(parts[0]) in (*_IMMUTABLE, int, str, float,
                                                                                    bytes, Fraction)
        return self._closing(key, t if immutable else None, list(parts))

    def _closing(self, key: int, t, found: list) -> list:
        if t is not None and (t in _IMMUTABLE or t not in _CONTAINER_TAGS):
            self.open.add(key)
            return [*found, _Close(key)]
        return found


class _Close:
    __slots__ = ("key",)

    def __init__(self, key: int):
        self.key = key


def encode(value, inputs: Fingerprint) -> bytes:
    """``value``'s encoding; objects it shares with the inputs (as ``inputs`` walked them) are written as references."""
    return _Writer(inputs).write(value)


class _Reader:
    def __init__(self, data: bytes, inputs: Fingerprint):
        self.data, self.at = memoryview(data), 0
        self.objects = list(inputs.held)

    def varint(self) -> int:
        n = shift = 0
        while True:
            byte = self.data[self.at]
            self.at += 1
            n |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                return n

    def token(self) -> tuple[bytes, bytes]:
        tag = bytes(self.data[self.at:self.at + 1])
        self.at += 1
        size = self.varint()
        payload = bytes(self.data[self.at:self.at + size])
        self.at += size
        return tag, payload

    def read(self):
        # frames: [build, items wanted, items so far]; a value finished is appended to the frame below
        root: list = []
        frames = [[None, 1, root]]
        while True:
            value, done = self._value()
            if not done:
                frames.append(value)
                continue
            while True:
                frame = frames[-1]
                frame[2].append(value)
                if len(frame[2]) < frame[1]:
                    break
                frames.pop()
                if not frames:
                    return root[0]
                value = frame[0](frame[2])

    def _value(self):
        """The next value (done) or the frame of a value whose items follow."""
        tag, payload = self.token()
        if tag == b"r":
            return self.objects[_from_varint(payload)], True
        if tag == b"X":
            return _EMPTY, True
        if tag == b"Y":
            kind = {b.__name__: m for b, m in MEMO_CONTAINERS.items()}[payload.decode()]
            return self._register(memo(kind())), True
        scalar = _scalar(tag, payload)
        if scalar is not _NONE:
            return scalar, True
        if tag in _BUILDERS:
            return self._container(tag, _from_varint(payload))
        if tag == b"E":
            ref, name = payload.decode().rsplit(".", 1)
            return self._register(_resolved(ref)[name]), True
        if tag == b"C":
            return self._register(_resolved(payload.decode())), True
        if tag == b"G":
            return self._register(_global(payload.decode())), True
        if tag == b"M":
            ref, name = payload.decode().rsplit(".", 1)
            return self._register(getattr(_resolved(ref), name)), True
        if tag == b"I":
            kind, ref = payload.decode().split(" ", 1)
            return self._instance(kind, _resolved(ref), _from_varint(self.token()[1])), False
        raise Unencodable(f"unknown tag {tag!r}")

    def _register(self, value):
        self.objects.append(value)
        return value

    def _container(self, tag: bytes, count: int):
        size = count
        if tag in (b"T", b"F"):
            index = len(self.objects)
            self.objects.append(None)

            def build(found, index=index, make=_BUILDERS[tag]):
                self.objects[index] = make(found)
                return self.objects[index]
        else:
            empty = {b"L": [], b"D": {}, b"S": set()}[tag]
            self._register(empty)

            def build(found, empty=empty, tag=tag):
                if tag == b"D":
                    empty.update(zip(found[::2], found[1::2]))
                else:
                    empty.extend(found) if tag == b"L" else empty.update(found)
                return empty
        if size == 0:
            return build([]), True
        return [build, size, []], False

    def _instance(self, kind: str, cls: type, count: int):
        index = len(self.objects)
        if kind == "reduce":
            self.objects.append(None)

            def build(found):
                made, args, *rest = found
                obj = made(*args)
                if rest and rest[0] is not None:
                    _set_state(obj, rest[0])
                self.objects[index] = obj
                return obj
            return [build, count, []]
        base = next((b for b in cls.__mro__ if not heap_type(b) and b is not object), None)
        mutable = base is None or base in (list, dict, set) or issubclass(base, BaseException)
        obj = (base.__new__(cls) if base is not None and mutable else object.__new__(cls)) if mutable else None
        self.objects.append(obj)

        def build(found):
            content, args, state, slots = found
            made = obj
            if made is None:
                made = base.__new__(cls, content)
                self.objects[index] = made
            elif content is not None:
                made.extend(content) if base is list else made.update(content)
            if args is not None:
                made.args = args
            if state:
                _set_state(made, state)
            for name, value in zip(slot_names(cls), slots):
                if value is not _EMPTY:
                    object.__setattr__(made, name, value)
            return made
        return [build, count, []]


def _set_state(obj, state) -> None:
    if hasattr(type(obj), "__setstate__"):
        obj.__setstate__(state)
    else:
        for name, value in state.items():
            object.__setattr__(obj, name, value)


_NONE = object()
_BUILDERS = {b"T": tuple, b"F": frozenset, b"L": list, b"D": dict, b"S": set}


def _from_varint(payload: bytes) -> int:
    n = shift = 0
    for byte in payload:
        n |= (byte & 0x7F) << shift
        shift += 7
    return n


def _scalar(tag: bytes, payload: bytes):
    text = payload.decode("utf-8", "surrogatepass") if tag in (b"s", b"i", b"b", b"f", b"c", b"q", b"j") else None
    if tag == b"s":
        return text
    if tag == b"i":
        return int(text)
    if tag == b"b":
        return text == "True"
    if tag == b"f":
        return float.fromhex(text)
    if tag == b"c":
        return {"None": None, "Ellipsis": Ellipsis, "NotImplemented": NotImplemented}[text]
    if tag == b"y":
        return payload
    if tag == b"q":
        return Fraction(*map(int, text.split("/")))
    if tag == b"j":
        real, imag = text.split(",")
        return complex(float.fromhex(real), float.fromhex(imag))
    return _NONE


def decode(data: bytes, inputs: Fingerprint):
    """The value `encode` wrote, sharing the inputs' objects (``inputs``: the same inputs' fingerprint walk)."""
    return _Reader(data, inputs).read()


def _key(x):
    """``x`` for comparison across a derive: a scalar by value, anything else by identity."""
    return id(x) if atom(x, type(x)) is None else (type(x), x)


def _contents(obj) -> tuple[str, object] | None:
    """A mutable input object's own (kind, content), the objects it holds kept as they are; None for one held
    immutable here (a scalar, a tuple, a memo, a class, an instance rebuilt by ``__reduce__``)."""
    t = type(obj)
    if id(obj) in _MEMOS:
        return None
    if t is dict:
        return "dict", dict(obj)
    if t in (list, set):
        return t.__name__, list(obj)
    if t in _CONTAINER_TAGS or not heap_type(t) or isinstance(obj, (type, enum.Enum)):
        return None
    try:
        kind, parts = instance_state(obj, t)
    except Unhashable:
        return None
    if kind == "reduce":
        return None
    content, _, state, slots = parts
    base = None if type(content) not in (dict, list, set) else _contents(content)     # a mutable builtin base's
    return "state", (dict(state), slots, base)


def _compared(contents) -> object:
    kind, content = contents
    if kind == "dict":
        return tuple((_key(k), _key(v)) for k, v in content.items())
    if kind == "set":
        return frozenset(map(_key, content))
    if kind == "list":
        return tuple(map(_key, content))
    state, slots, base = content
    return _compared(("dict", state)), tuple(map(_key, slots)), None if base is None else _compared(base)


def snapshot(inputs: Fingerprint) -> dict[int, object]:
    """The content of each mutable object the inputs' walk met, by visit index, for `changes`."""
    found = {}
    for i, obj in enumerate(inputs.held):
        contents = _contents(obj)
        if contents is not None:
            found[i] = _compared(contents)
    return found


def changes(inputs: Fingerprint, before: dict[int, object]) -> list:
    """``[(visit index, kind, new content)]`` of each input object whose content differs from ``before``."""
    found = []
    for i, was in before.items():
        contents = _contents(inputs.held[i])
        if _compared(contents) != was:
            found.append((i, *contents))
    return found


def apply(inputs: Fingerprint, found: list) -> None:
    """Replay `changes` (decoded against ``inputs``) on the inputs' objects."""
    for i, kind, content in found:
        obj = inputs.held[i]
        if kind == "dict":
            obj.clear()
            obj.update(content)
        elif kind == "list":
            obj[:] = content
        elif kind == "set":
            obj.clear()
            obj.update(content)
        else:
            state, slots, base = content
            if hasattr(type(obj), "__setstate__"):
                obj.__setstate__(state)
            else:
                obj.__dict__.clear()
                obj.__dict__.update(state)
            for name, value in zip(slot_names(type(obj)), slots):
                if value is _EMPTY:
                    if hasattr(obj, name):
                        object.__delattr__(obj, name)
                else:
                    object.__setattr__(obj, name, value)
            if base is not None:
                obj.clear()
                obj.extend(base[1]) if base[0] == "list" else obj.update(base[1])



def canonical(*values) -> bytes:
    """A digest of ``values`` as `encode` would write them, blind to which equal immutable parts (tuples, frozensets,
    immutable instances) are one object, which a process's caches decide. Mutable objects keep their sharing (an alias
    is part of a value), numbered by first visit with every immutable part walked where it occurs; an instance's
    state parts are its own, never shared."""
    writer = _Writer(Fingerprint())
    index, pure, held = {}, {}, []      # mutables by visit; immutables holding none, by digest
    stack = [[values, hashlib.sha256(), [*values], 0, False, False]]   # value, hash, children, next, own parts, impure
    while True:
        frame = stack[-1]
        v, h, children, i, own, impure = frame
        if i == len(children):
            stack.pop()
            digest = h.digest()
            if not stack:
                return digest
            tracked = id(v) in index
            if not tracked and not impure:
                pure[id(v)] = digest
                held.append(v)
            stack[-1][1].update(digest)
            stack[-1][5] |= tracked or impure
            continue
        frame[3] += 1
        child = children[i]
        if id(child) in index:
            h.update(b"r" + _varint(index[id(child)]))
            frame[5] = True
            continue
        if id(child) in pure:
            h.update(pure[id(child)])
            continue
        writer.seen, writer.held, writer.open, writer.out = {}, [], set(), bytearray()
        parts = [c for c in writer._one(child) if type(c) is not _Close]
        header = bytes(writer.out)
        t = type(child)
        if not own and (t in (dict, list, set) or header[:1] == b"I" and not _immutable(child)):
            index[id(child)] = len(index)
            held.append(child)
        stack.append([child, hashlib.sha256(header), parts, 0, header[:1] == b"I", False])


def _immutable(v) -> bool:
    t = type(v)
    params = getattr(t, "__dataclass_params__", None)
    return params is not None and params.frozen or any("__reduce__" in vars(c) for c in t.__mro__ if c is not object)
