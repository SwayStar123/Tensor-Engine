"""Bit positions for hashable keys, assigned on first use and fixed for the process: a set of keys is then one int,
so unions and tests cost word operations instead of a walk over every key (`provenance.Parity`, `tp.series.Families`)."""
from __future__ import annotations


class Registry:
    def __init__(self):
        self.bits: dict = {}
        self.keys: list = []

    def bit(self, key) -> int:
        bit = self.bits.get(key)
        if bit is None:
            bit = self.bits[key] = len(self.keys)
            self.keys.append(key)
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
        return [self.keys[i] for i, bit in enumerate(reversed(bin(mask)[2:])) if bit == "1"]
