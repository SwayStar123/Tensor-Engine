"""Bit positions for hashable keys, assigned on first use and fixed for the process: a set of keys is then one int,
so unions and tests cost word operations instead of a walk over every key (`provenance.Parity`, `tp.series.Families`).
A mask means something only against the registry that made it: never persist a raw mask (pickle by keys)."""
from __future__ import annotations

from .fingerprint import memo
from .fork_locks import fork_held

_LOCK = fork_held()     # every registry's first registration of a key


class Registry:
    """``mark``: a predicate on keys; ``marked`` is the mask of the registered keys it holds for."""

    def __init__(self, mark=None):
        memo(self)      # its numbering never changes a result (`fingerprint`)
        self.bits: dict = {}
        self.keys: list = []
        self.mark = mark
        self.marked = 0

    def bit(self, key) -> int:
        bit = self.bits.get(key)
        if bit is None:
            with _LOCK:
                bit = self.bits.get(key)
                if bit is None:
                    bit = len(self.keys)
                    self.keys.append(key)
                    if self.mark is not None and self.mark(key):
                        self.marked |= 1 << bit
                    self.bits[key] = bit
        return bit

    def mask(self, keys) -> int:
        out = 0
        for key in keys:
            out |= 1 << self.bit(key)
        return out

    def has(self, mask: int, key) -> bool:
        bit = self.bits.get(key)
        return bit is not None and bool(mask >> bit & 1)

    def members(self, mask: int) -> list:
        """The keys of the set bits, in bit order."""
        out = []
        while mask:
            low = mask & -mask
            out.append(self.keys[low.bit_length() - 1])
            mask ^= low
        return out
