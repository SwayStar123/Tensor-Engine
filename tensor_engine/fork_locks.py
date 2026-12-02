"""Locks held across a fork: each is taken before a fork and released on both sides (`os.register_at_fork`), so no
other thread holds one when a process forks and a forked child never waits on a lock whose owner lives only in its
parent (`validate._own_rows`' workers)."""
import os
from threading import Lock


def fork_held() -> Lock:
    """A new lock no fork copies while held. Module-level locks only (the fork hooks are never unregistered); a thread
    holding one must not fork (its own hook would wait on it)."""
    lock = Lock()
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(before=lock.acquire, after_in_parent=lock.release, after_in_child=lock.release)
    return lock
