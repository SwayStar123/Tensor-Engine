"""The complete canonical form of a store's inputs: every object reachable from them, by type and value, with their
sharing (an immutable value's identity aside), so equal forms are inputs no computation can tell apart. Named code is written by name: an engine function or
class (`tests.pristine` checks the engine) or one from an installed package. Other code (a test's lambda or class) is
written out with its closure, defaults and the globals it reads. What it cannot read completely, it refuses."""
import dataclasses
import enum
import functools
import hashlib
import sys
import sysconfig
import types
from fractions import Fraction

import numpy
import torch

_ATOMIC = (int, float, complex, bool, str, bytes, type(None), type(NotImplemented), type(...), Fraction)
_INSTALLED = tuple({sysconfig.get_paths()[k] for k in ("stdlib", "platstdlib", "purelib", "platlib")})
_NAMED_C = (types.BuiltinFunctionType, types.MethodDescriptorType, types.WrapperDescriptorType,
            types.ClassMethodDescriptorType, numpy.ufunc)
_UNSET = object()


class Unkeyable(TypeError):
    """An input holds something the canonical form cannot read completely."""


class _Token(str):
    """A literal token among the items still to write."""


@functools.cache
def _named_module(name: str) -> bool:
    """Whether code from module ``name`` is identified by its name: the engine's, or an installed package's."""
    module = sys.modules.get(name)
    file = getattr(module, "__file__", None)
    return name.split(".")[0] == "tensor_engine" or module is not None and (file is None or file.startswith(_INSTALLED))


def _named(x) -> str | None:
    """``x``'s module and name when they look it up and its module is named, else None."""
    if isinstance(x, types.BuiltinMethodType) and isinstance(x.__self__, type):        # e.g. `object.__new__`
        owner_name = _named(x.__self__)
        return f"{owner_name}.{x.__name__}" if owner_name and getattr(x.__self__, x.__name__, None) is x else None
    owner = getattr(x, "__objclass__", None)            # a C method: looked up on its class
    if owner is not None:
        owner_name = _named(owner)
        return f"{owner_name}.{x.__name__}" if owner_name and getattr(owner, x.__name__, None) is x else None
    name = getattr(x, "__module__", None) or ""
    module = sys.modules.get(name)
    if module is None or not _named_module(name):
        return None
    found = module
    for part in getattr(x, "__qualname__", "").split("."):
        found = getattr(found, part, None)
    if found is x or getattr(module, getattr(x, "__name__", ""), None) is x:
        return f"{name}:{getattr(x, '__qualname__', x.__name__)}"
    return None


def _code(code: types.CodeType) -> tuple:
    return (code.co_qualname, code.co_code, code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
            code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags,
            tuple(_code(c) if isinstance(c, types.CodeType) else (type(c).__name__, repr(c)) for c in code.co_consts))


def _global_names(code: types.CodeType):
    yield from code.co_names
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _global_names(const)


@functools.cache
def _python_state(cls) -> bool:
    """Whether a ``cls`` instance's state is its ``__dict__`` (or what its ``__getstate__`` declares) and slots, past
    an atomic base's value: every other base but `object` is a class statement's (which records its first line;
    before Python 3.13 none is recognised, and the stores serve nothing)."""
    return all(base is object or base in _ATOMIC or "__firstlineno__" in vars(base) for base in cls.__mro__)


def _named_value(name: str, value) -> list:
    return [_Token(name), _Token("!unset") if value is _UNSET else value]


def _function(x) -> list:
    """Code, defaults and closure; a function outside the engine also with the globals it reads."""
    items = [_Token(repr(_code(x.__code__))), x.__defaults__, x.__kwdefaults__, x.__dict__]
    for cell in x.__closure__ or ():
        try:
            items.append(cell.cell_contents)
        except ValueError:          # an empty cell
            items.append(_Token("!empty"))
    if not _named_module(x.__module__ or ""):           # the engine's globals are `tests.pristine`'s
        for name in dict.fromkeys(_global_names(x.__code__)):
            value = x.__globals__.get(name, x.__builtins__.get(name, _UNSET))
            if isinstance(value, types.ModuleType) and not _named_module(value.__name__):
                raise Unkeyable(f"{x.__qualname__} reads the module {value.__name__}, which may be patched")
            items += _named_value(name, value)
    return items


def _parts(x, cls, names: dict[int, str]) -> list:
    """What to write after ``x``'s type: objects, and `_Token` literals."""
    if cls in (tuple, list):
        return list(x)
    if cls in (set, frozenset):         # in a fixed order: a set's own order varies with the process's string hashes
        if all(type(v) in _ATOMIC for v in x):
            return sorted(x, key=lambda v: (type(v).__name__, repr(v)))
        order = {canonical(v, names=names)[0]: v for v in x}
        if len(order) < len(x):
            raise Unkeyable("a set holds equal objects: no order to write them in")
        return [order[digest] for digest in sorted(order)]
    if cls in (dict, types.MappingProxyType):
        return [item for pair in x.items() for item in pair]
    if isinstance(x, enum.Enum):
        return [cls, x.name]
    if isinstance(x, (type, types.FunctionType, *_NAMED_C)) and (name := _named(x)) is not None:
        return [_Token(name)]
    if isinstance(x, type):
        if not _python_state(x):
            raise Unkeyable(f"{x!r} is a C class outside the engine and installed packages")
        namespace = {k: v for k, v in vars(x).items() if k not in ("__dict__", "__weakref__", "_abc_impl")}
        return [x.__qualname__, x.__bases__, namespace]
    if cls is types.FunctionType:
        return _function(x)
    if cls in (staticmethod, classmethod):
        return [x.__func__]
    if cls is property:
        return [x.fget, x.fset, x.fdel]
    if cls is types.MethodType:
        return [x.__func__, x.__self__]
    if cls is functools.partial:
        return [x.func, x.args, x.keywords, vars(x)]
    if cls is types.ModuleType:
        return [_Token(x.__name__)]
    if isinstance(x, (torch.dtype, torch.device, torch.layout)):
        return [_Token(str(x))]
    if isinstance(x, torch.Tensor):
        if x.layout != torch.strided:
            raise Unkeyable(f"a {x.layout} tensor")
        data = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes().hex()
        return [_Token(f"{x.dtype}{tuple(x.shape)}{x.stride()}{x.device}{x.requires_grad}"), _Token(data), x.grad,
                vars(x)]
    if cls is numpy.ndarray:
        shape = _Token(f"{x.dtype.str}{x.shape}")
        if x.dtype.hasobject:
            return [shape, *x.ravel().tolist()]
        return [shape, _Token(numpy.ascontiguousarray(x).tobytes().hex())]
    if isinstance(x, tuple) and hasattr(cls, "_fields"):        # a named tuple
        return [cls, *x]
    if _python_state(cls):
        base = next((b for b in cls.__mro__ if b in _ATOMIC), None)
        state = x.__getstate__() if cls.__getstate__ is not object.__getstate__ else getattr(x, "__dict__", None)
        items = [cls, None if base is None else base(x), state]
        for name in (s for k in cls.__mro__ for s in vars(k).get("__slots__", ())):
            items += _named_value(name, getattr(x, name, _UNSET))
        return items
    raise Unkeyable(f"cannot read a {cls.__qualname__} completely")


def _value(x, digests: dict[int, str | None], names: dict[int, str]) -> str | None:
    """The digest of ``x``'s value if it is an immutable value (a tuple or frozenset of values, an enum member, a
    frozen dataclass of values that compares by value): such an object is written by value wherever it occurs, as its
    identity is invisible (a derivation shares an equal tuple or `Mono` depending on which memo made it). None for
    anything else."""
    cls = type(x)
    if cls in _ATOMIC:
        return f"{cls.__name__}:{x!r}"
    if id(x) in names:
        return f"={names[id(x)]}"
    if id(x) in digests:
        return digests[id(x)]
    digests[id(x)] = None           # (not a value while it is being read)
    if cls not in (tuple, frozenset) and _named(cls) is None:      # its class is keyed with its namespace (`_parts`)
        return None
    if isinstance(x, enum.Enum):
        parts = [cls.__module__, cls.__qualname__, x.name]
    elif cls in (tuple, frozenset):
        parts = [_value(v, digests, names) for v in x]
        parts = sorted(parts, key=str) if cls is frozenset else parts
    elif (dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen and cls.__dataclass_params__.eq
          and _python_state(cls) and not any("__slots__" in vars(k) for k in cls.__mro__)):
        state = x.__getstate__() if cls.__getstate__ is not object.__getstate__ else vars(x)
        if not isinstance(state, dict):
            return None
        parts = [cls.__module__, cls.__qualname__, *(p for k, v in state.items() for p in (k, _value(v, digests, names)))]
    else:
        return None
    if None in parts:
        return None
    digests[id(x)] = f"={cls.__name__}:" + hashlib.sha256("\x1f".join(parts).encode()).hexdigest()
    return digests[id(x)]


def _valued(x, digests: dict[int, str | None], names: dict[int, str]) -> str | None:
    try:
        return _value(x, digests, names)
    except RecursionError:
        raise Unkeyable("a value nested too deeply to read") from None


def written(*roots, names: dict[int, str] | None = None) -> tuple[list[str], list]:
    """``roots``' canonical form as tokens, and their non-atomic objects in the order it visits them. An object in
    ``names`` (id -> name) is written by that name, not visited."""
    names = names or {}
    tokens: list[str] = []
    objects: list = []          # kept alive while their ids index them
    index: dict[int, int] = {}
    digests: dict[int, str | None] = {}
    stack = [roots]
    while stack:
        x = stack.pop()
        cls = type(x)
        if cls is _Token:
            tokens.append(x)
        elif cls in _ATOMIC:
            tokens.append(f"{cls.__name__}:{x!r}")
        elif id(x) in index:
            tokens.append(f"@{index[id(x)]}")
        elif id(x) in names:
            tokens.append(f"={names[id(x)]}")
        elif (value := _valued(x, digests, names)) is not None:
            tokens.append(value)
        else:
            index[id(x)] = len(objects)
            objects.append(x)
            tokens.append(f"<{cls.__module__}.{cls.__qualname__}")
            stack.append(_Token(">"))
            stack.extend(reversed(_parts(x, cls, names)))
    return tokens, objects


def canonical(*roots, names: dict[int, str] | None = None) -> tuple[str, list]:
    """The SHA-256 of ``roots``' canonical form (`written`), and their objects in the order it visits them."""
    tokens, objects = written(*roots, names=names)
    return hashlib.sha256("\x1f".join(tokens).encode()).hexdigest(), objects
