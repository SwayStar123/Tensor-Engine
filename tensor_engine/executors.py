"""Frozen snapshots of the executor tables (`activations.ACTIVATIONS`, `torch_ops.ACTIVATIONS`). A reading (a memo
scope, a derivation, a bound kernel, a `GraphModel`) takes one, and everything it reads and runs comes from it: a later
write to a table reaches new readings only. It needs no torch."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType

from .errors import DerivationError

_TABLES: list[Table] = []
_bound: ContextVar[Executors | None] = ContextVar("executors", default=None)
_last: Executors | None = None


class Table(MutableMapping):
    """A name -> executor mapping: writes reach the live entries, reads inside `bound` see its snapshot's. A name not
    held is read by ``member`` (a family member), which `in` and `get` do not see."""

    __hash__ = object.__hash__      # a snapshot holds one entry per table

    def __init__(self, origin: Callable[[], dict], member: Callable[[Mapping, str], object] | None = None):
        self._origin, self._member = origin, member
        token = _bound.set(None)        # the live entries are never made from a snapshot
        try:
            self._live = origin()
        finally:
            _bound.reset(token)
        _TABLES.append(self)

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
        """Whether every table still holds exactly this snapshot's objects."""
        return all((held := self._held.get(table)) is not None and held.keys() == table._live.keys()
                   and all(table._live[name] is value for name, value in held.items()) for table in _TABLES)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        # Functions do not travel: a load reads its own tables, so replaced executors are refused, not dropped.
        if not self.live():
            raise DerivationError("executor tables were replaced since this reading: it cannot be pickled")
        return capture, ()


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


class Kernel:
    """A kernel that runs from the executors it was bound under."""

    def __init__(self, run: Callable):
        self.run, self.executors = run, capture()

    def __call__(self, *args):
        with bound(self.executors):
            return self.run(*args)
