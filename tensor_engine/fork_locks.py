"""Locks held across a fork: while a caller forks inside `holding`, each lock made by `fork_held` is taken before the fork
(waiting at most the caller's bound) and released on both sides (`os.register_at_fork`), so a forked child
never waits on such a lock whose owner lives only in its parent (`validate._own_rows`' workers). A lock not taken in
time is marked (`Holding.missed`), for the caller to stop the child it forked."""
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Iterator

_LOCKS: list[Lock] = []


@dataclass
class Holding:
    wait: float                 # seconds a fork waits at most for the locks
    taken: list = field(default_factory=list)
    missed: bool = False


_HOLDING: list[Holding] = []        # the caller's, while it forks


def fork_held() -> Lock:
    """A new module-level lock, taken before a fork inside `holding` (a thread holding one must not fork there)."""
    lock = Lock()
    _LOCKS.append(lock)
    return lock


def _take() -> None:
    if not _HOLDING:
        return
    held = _HOLDING[0]
    until = monotonic() + held.wait
    for lock in _LOCKS:
        if not lock.acquire(timeout=max(0.0, until - monotonic())):
            held.missed = True
            return
        held.taken.append(lock)


def _release() -> None:
    while _HOLDING and _HOLDING[0].taken:
        _HOLDING[0].taken.pop().release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_take, after_in_parent=_release, after_in_child=_release)


@contextmanager
def holding(wait: float) -> Iterator[Holding]:
    """Forks made inside take the locks, each fork waiting at most ``wait`` seconds for them."""
    held = Holding(wait)
    _HOLDING.append(held)
    try:
        yield held
    finally:
        _HOLDING.clear()
