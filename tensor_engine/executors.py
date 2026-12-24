"""Frozen snapshots of the executor tables (`activations.ACTIVATIONS`, `torch_ops.ACTIVATIONS`). A reading (a memo
scope, a derivation, a bound kernel, a `GraphModel`) takes one, and everything it reads and runs comes from it: a later
write to a table reaches new readings only. It needs no torch."""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import partial, wraps
from types import FunctionType, MappingProxyType, MethodType, ModuleType

from .errors import DerivationError

_TABLES: list[Table] = []
_bound: ContextVar[Executors | None] = ContextVar("executors", default=None)
_last: Executors | None = None


class Table(MutableMapping):
    """A name -> executor mapping: writes reach the live entries, reads inside `bound` see its snapshot's. A name not
    held is read by ``member`` (a family member), which `in` and `get` do not see."""

    __hash__ = object.__hash__      # a snapshot holds one entry per table

    def __init__(self, module: str, origin: Callable[[], dict],
                 member: Callable[[Mapping, str], object] | None = None):
        self.__module__, self._origin, self._member = module, origin, member
        token = _bound.set(None)        # the live entries are never made from a snapshot
        try:
            self._live = origin()
        finally:
            _bound.reset(token)
        _TABLES.append(self)

    def __reduce__(self):
        return "ACTIVATIONS"        # by reference (`__module__`): unpickling imports the table's module

    def _entries(self) -> Mapping:
        held = _bound.get()
        return self._live if held is None else held.entries(self)

    def __getitem__(self, name: str):
        entries = self._entries()
        if name in entries or self._member is None:
            return entries[name]
        return self._member(entries, name)

    def __contains__(self, name) -> bool:
        return name in self._entries()

    def get(self, name: str, default=None):
        return self._entries().get(name, default)

    def __setitem__(self, name: str, value) -> None:
        self._live[name] = value

    def __delitem__(self, name: str) -> None:
        del self._live[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries())

    def __len__(self) -> int:
        return len(self._entries())

    def copy(self) -> dict:
        return dict(self._entries())


class Executors:
    """One snapshot of every table, compared by identity."""

    def __init__(self):
        self._held = {table: MappingProxyType(dict(table._live)) for table in _TABLES}

    def entries(self, table: Table) -> Mapping:
        found = self._held.get(table)
        if found is None:       # a table made after this snapshot: as it is made from the snapshot's registry
            with bound(self):
                found = self._held[table] = MappingProxyType(table._origin())
        return found

    def live(self) -> bool:
        """Whether every table still holds exactly this snapshot's objects (`entries` makes a later table's)."""
        return all((held := self.entries(table)).keys() == table._live.keys()
                   and all(table._live[name] is value for name, value in held.items()) for table in _TABLES)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        # Functions do not travel: a load reads its own tables, so they are compared with these at both ends.
        if not self.live():
            raise DerivationError("executor tables were replaced since this reading: it cannot be pickled")
        return _restore, ({table: _identities(self.entries(table)) for table in _TABLES},)


def _identities(entries: Mapping) -> dict[str, tuple[str, str]]:
    """Each entry's (executed function's name, identity digest), the same on any machine."""
    return {name: (_executed(value), hashlib.sha256(repr(_identity(value, ())).encode()).hexdigest())
            for name, value in entries.items()}


def _executed(value) -> str:
    """The name of the function an entry runs: an `Activation`'s ``torch``, a torch table's entry itself."""
    run = getattr(value, "torch", value)
    run = getattr(run, "fn", run)       # a certified cap wraps its function
    if isinstance(run, str):
        return run
    return f"{getattr(run, '__module__', None)}.{getattr(run, '__qualname__', type(run).__name__)}"


def _identity(value, path: tuple):
    """What ``value`` is, as plain data: a function by its module, qualified name and closed-over parameters (never its
    bytecode, which differs between Python and torch versions, so two lambdas of one scope read alike), an object by
    its fields, a float to 12 digits (libm differs in the last). An object with neither is read by its `repr`, so one
    naming its address refuses another process's load."""
    if isinstance(value, float):
        return "float", f"{value:.12g}"
    if value is None or isinstance(value, (bool, int, complex, str, bytes)):
        return type(value).__name__, value
    if type(value) is object:       # a sentinel: nothing but its identity
        return "sentinel"
    if id(value) in path:
        return "cycle", path.index(id(value))
    path = (*path, id(value))

    def each(*values):
        return tuple(_identity(v, path) for v in values)

    if isinstance(value, (tuple, list)):
        return each(*value)
    if isinstance(value, (set, frozenset)):
        return "set", sorted(map(repr, each(*value)))
    if isinstance(value, Mapping):
        return "map", sorted(map(repr, (each(k, v) for k, v in value.items())))
    if isinstance(value, ModuleType):
        return "module", value.__name__
    if isinstance(value, type):
        return "type", value.__module__, value.__qualname__
    if isinstance(value, Enum):
        return each(type(value), value.name)
    if isinstance(value, partial):
        return "partial", each(value.func, value.args, value.keywords)
    if isinstance(value, MethodType):
        return "method", each(value.__func__, value.__self__)
    if isinstance(value, FunctionType):
        cells = tuple(cell.cell_contents for cell in value.__closure__ or ())
        return value.__module__, value.__qualname__, each(*cells)
    if is_dataclass(value):
        return each(type(value), *(getattr(value, f.name) for f in fields(value)))
    if callable(value) and hasattr(value, "__name__"):      # a builtin or ufunc, and what a bound one is bound to
        name = getattr(value, "__qualname__", value.__name__)      # older numpy's ufuncs have no qualified name
        return "builtin", getattr(value, "__module__", None), name, each(getattr(value, "__self__", None))
    return each(type(value), getattr(value, "__dict__", None) or repr(value))


def _restore(saved: dict[Table, dict[str, tuple[str, str]]]) -> Executors:
    """A loaded reading's executors: this process's, refused where a table differs from the pickled one."""
    held = capture()
    for table, identities in saved.items():
        found = _identities(held.entries(table))
        absent = ("absent", "")
        changed = [f"{n} (pickled {identities.get(n, absent)[0]}, here {found.get(n, absent)[0]})"
                   for n in sorted(identities.keys() | found.keys()) if identities.get(n) != found.get(n)]
        if changed:
            raise DerivationError(f"executor table {table.__module__}.ACTIVATIONS differs from the pickled reading's "
                                  f"at {', '.join(changed)}: it cannot be loaded")
    return held


def capture() -> Executors:
    """The bound snapshot; unbound, the live tables' (one object while they are unchanged)."""
    global _last
    if (held := _bound.get()) is not None:
        return held
    if _last is None or not _last.live():
        _last = Executors()
    return _last


@contextmanager
def bound(held: Executors | None):
    """Read and run from ``held`` inside (None: unchanged)."""
    if held is None:
        yield
        return
    token = _bound.set(held)
    try:
        yield
    finally:
        _bound.reset(token)


def read_from(pick: Callable[..., Executors | None]):
    """Decorate a function to run `bound` to what ``pick`` takes from its arguments."""
    def decorate(run: Callable):
        @wraps(run)
        def held(*args, **kwargs):
            with bound(pick(*args, **kwargs)):
                return run(*args, **kwargs)
        return held
    return decorate


class Kernel:
    """A kernel that runs from the executors it was bound under."""

    def __init__(self, run: Callable):
        self.run, self.executors = run, capture()

    def __call__(self, *args):
        with bound(self.executors):
            return self.run(*args)
