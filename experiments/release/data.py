"""Memory-mapped token shards and deterministic affine window order."""
import functools
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def manifest_identity(data_dir):
    """The SHA-256 of the train, validation and test splits' manifest entries (their shard files and the hashes
    preprocessing recorded) under ``data_dir``; "" where there is no manifest."""
    path = Path(data_dir) / "manifest.json"
    if not path.exists():
        return ""
    stat = path.stat()
    return _identity(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@functools.cache
def _identity(path, mtime, size):    # one read per manifest version: every config and loader asks
    return hashlib.sha256(json.dumps(json.loads(Path(path).read_text())["splits"], sort_keys=True).encode()).hexdigest()


class Shards:
    def __init__(self, data_dir, split: str):
        self.data_dir = Path(data_dir)
        manifest = json.loads((self.data_dir / "manifest.json").read_text())
        if manifest.get("dtype") != "uint16":
            raise ValueError(f"unsupported shard dtype {manifest.get('dtype')!r}")
        if split not in manifest["splits"]:
            raise ValueError(f"unknown split {split!r}")
        self.shards = [np.memmap(self.data_dir / item["file"], dtype="<u2", mode="r")
                       for item in manifest["splits"][split]]
        # the split's manifest entries (files and their hashes): two evaluations read the same split iff they agree
        self.identity = hashlib.sha256(json.dumps(manifest["splits"][split], sort_keys=True).encode()).hexdigest()
        self.offsets = np.cumsum([0] + [len(shard) for shard in self.shards])

    @property
    def tokens(self):
        return int(self.offsets[-1])

    def windows(self, seq: int):
        return (self.tokens - 1) // seq

    def window(self, j: int, seq: int) -> np.ndarray:
        start, stop = j * seq, j * seq + seq + 1
        if start < 0 or stop > self.tokens:
            raise IndexError(f"window {j} is outside the {self.windows(seq)} complete windows")
        first = int(np.searchsorted(self.offsets, start, side="right")) - 1
        last = int(np.searchsorted(self.offsets, stop, side="left"))
        parts = []
        for index in range(first, last):
            left, right = self.offsets[index], self.offsets[index + 1]
            lo, hi = max(start, left), min(stop, right)
            if lo < hi:
                parts.append(np.asarray(self.shards[index][lo - left:hi - left], dtype=np.int64))
        return np.concatenate(parts)


class Order:
    def __init__(self, n_windows: int, seed: int):
        if n_windows <= 0:
            raise ValueError(f"n_windows must be positive, got {n_windows}")
        self.n = n_windows
        rng = np.random.default_rng(seed)
        self.a = int(rng.integers(1, n_windows + 1))
        while math.gcd(self.a, n_windows) != 1:
            self.a = int(rng.integers(1, n_windows + 1))
        self.c = int(rng.integers(0, n_windows))

    def index(self, k: int) -> int:
        if k < 0 or k >= self.n:
            raise IndexError(f"sample {k} is outside the non-repeating order of {self.n} windows")
        return (self.a * k + self.c) % self.n

    def global_batch(self, step: int, batch_seqs: int) -> np.ndarray:
        start = step * batch_seqs
        if start + batch_seqs > self.n:
            raise ValueError(f"run needs {start + batch_seqs} windows but only {self.n} exist")
        return np.fromiter((self.index(k) for k in range(start, start + batch_seqs)), dtype=np.int64)

    @staticmethod
    def rank_slice(indices: np.ndarray, rank: int, world: int) -> np.ndarray:
        if len(indices) % world:
            raise ValueError(f"global batch {len(indices)} must be divisible by world size {world}")
        per = len(indices) // world
        return indices[rank * per:(rank + 1) * per]
