"""Locks held across a fork: while one thread forks inside `holding`, each lock made by `fork_held` is taken before each
of that thread's forks (all of them by one deadline) and released on both sides (`os.register_at_fork`), so its forked
child never waits on such a lock whose owner lives only in the parent (`validate._own_rows`' workers). Forks by other
threads, or outside `holding`, take none. A lock not taken in time is marked (`Holding.missed`), for the caller to stop
the child it forked."""
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import monotonic
from typing import Iterator

_LOCKS: list[threading.Lock] = []


@dataclass
class Holding:
    until: float                # the monotonic deadline for every lock taken at the holder's forks
    thread: int                 # the holder (its identity carries into the child)
    taken: list = field(default_factory=list)
    missed: bool = False


_HOLDER: list[Holding | None] = [None]       # one holder at a time (`validate._own_rows` holds its fork lock)


def fork_held() -> threading.Lock:
    """A new module-level lock, taken before the holder's forks (the holder must not fork while holding one)."""
    lock = threading.Lock()
    _LOCKS.append(lock)
    return lock


def _held() -> Holding | None:
    held = _HOLDER[0]
    return held if held is not None and held.thread == threading.get_ident() else None


def _take() -> None:
    if (held := _held()) is None:
        return
    for lock in _LOCKS:
        taken = False
        try:
            taken = lock.acquire(timeout=max(0.0, held.until - monotonic()))
        finally:        # an interrupt included: the fork goes on, so the caller stops its child
            if taken:
                held.taken.append(lock)
            else:
                held.missed = True
        if not taken:
            return


def _release() -> None:
    if (held := _held()) is not None:
        while held.taken:
            held.taken.pop().release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_take, after_in_parent=_release, after_in_child=_release)


@contextmanager
def holding(until: float) -> Iterator[Holding]:
    """This thread's forks inside take the locks, by the monotonic deadline ``until``."""
    held = Holding(until, threading.get_ident())
    _HOLDER[0] = held
    try:
        yield held
    finally:
        _HOLDER[0] = None
