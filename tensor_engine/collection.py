"""The cyclic collector's thresholds while a derivation runs.

A derivation allocates millions of small containers that die by reference counting, so Python's default young
threshold (700) spends 7-11 % of its CPU collecting what refcounts free anyway.
"""
from __future__ import annotations

import gc
import threading
from contextlib import contextmanager

THRESHOLD = (200_000, 20, 100)

_lock = threading.Lock()
_open = 0       # the `relaxed` blocks open, across threads
_found: tuple[int, int, int] = (0, 0, 0)    # the thresholds the first of them found


@contextmanager
def relaxed():
    """At least `THRESHOLD` within it (a disabled collector stays disabled); the thresholds found are restored when
    the last open block exits."""
    global _open, _found
    with _lock:
        if not _open:
            _found = gc.get_threshold()
            if _found[0]:       # a caller's 0 disabled the collector: left alone
                gc.set_threshold(*map(max, _found, THRESHOLD))
        _open += 1
    try:
        yield
    finally:
        with _lock:
            _open -= 1
            if not _open:
                gc.set_threshold(*_found)
