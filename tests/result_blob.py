"""The test-result cache's records as stored: segments of (piece table, node ids, outcomes, flags, packed dependency
bits), and the reuse decision over them. A piece is a key (`tests.result_record`) and its hash when recorded."""
import io
import json

import numpy as np

from tests import result_record

HIT = "hit"


class Segment:
    def __init__(self, keys, hashes, nodeids, outcomes, flags, bits):
        self.keys, self.hashes = [tuple(k) for k in keys], list(hashes)
        self.nodeids, self.outcomes, self.flags = list(nodeids), list(outcomes), list(flags)
        self.bits = bits        # uint8 (tests, ceil(pieces / 8)), little bit order

    def changed(self, current) -> np.ndarray:
        """Packed mask of the pieces whose hash differs now (``current``: key -> hash)."""
        mask = np.array([current(k) != h for k, h in zip(self.keys, self.hashes)] or [False], dtype=bool)
        return np.packbits(mask, bitorder="little")[:self.bits.shape[1]]

    def take(self, rows) -> "Segment":
        rows = list(rows)
        return Segment(self.keys, self.hashes, [self.nodeids[r] for r in rows], [self.outcomes[r] for r in rows],
                       [self.flags[r] for r in rows], self.bits[rows])


def merge(segments) -> Segment:
    """One segment holding every row of ``segments``, over the union of their pieces (a piece is a key and its hash)."""
    table: dict[tuple, int] = {}
    for segment in segments:
        for key, value in zip(segment.keys, segment.hashes):
            table.setdefault((key, value), len(table))
    width = (len(table) + 7) // 8
    rows, nodeids, outcomes, flags = [], [], [], []
    for segment in segments:
        columns = np.array([table[(k, h)] for k, h in zip(segment.keys, segment.hashes)], dtype=np.int64)
        for start in range(0, len(segment.nodeids), 512):
            dense = np.unpackbits(segment.bits[start:start + 512], axis=1, bitorder="little")[:, :len(columns)]
            wide = np.zeros((dense.shape[0], width * 8), dtype=np.uint8)
            wide[:, columns] = dense
            rows.append(np.packbits(wide, axis=1, bitorder="little"))
        nodeids += segment.nodeids
        outcomes += segment.outcomes
        flags += segment.flags
    keys = [k for k, _ in table]
    hashes = [h for _, h in table]
    bits = np.concatenate(rows) if rows else np.zeros((0, width), dtype=np.uint8)
    return Segment(keys, hashes, nodeids, outcomes, flags, bits)


def dump(env: dict, segments) -> bytes:
    arrays = {"meta": json.dumps({"env": env, "segments": [
        {"keys": s.keys, "hashes": s.hashes, "nodeids": s.nodeids, "outcomes": s.outcomes, "flags": s.flags}
        for s in segments]})}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, meta=np.frombuffer(arrays["meta"].encode(), dtype=np.uint8),
                        **{f"bits{i}": s.bits for i, s in enumerate(segments)})
    return buffer.getvalue()


def load(data: bytes) -> list[Segment]:
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        meta = json.loads(arrays["meta"].tobytes())
        return [Segment(m["keys"], m["hashes"], m["nodeids"], m["outcomes"], m["flags"], arrays[f"bits{i}"])
                for i, m in enumerate(meta["segments"])]


class Current:
    """Pieces' hashes in the working tree now."""

    def __init__(self):
        self.pieces = result_record.Pieces()
        self.memo = {}

    def __call__(self, key):
        if key not in self.memo:
            self.memo[key] = self.pieces.current(key)
        return self.memo[key]


def decide(segments) -> dict:
    """Node id -> ``hit`` or the reason it runs, over every segment's record of it."""
    current, found = Current(), {}
    for segment in segments:
        changed = segment.changed(current)
        stale = (segment.bits & changed).any(axis=1) if len(segment.nodeids) else []
        for row, nodeid in enumerate(segment.nodeids):
            outcome = segment.outcomes[row]
            if outcome == "untrackable":
                verdict = "untrackable: " + segment.flags[row]
            elif stale[row]:
                verdict = "changed: " + _first_changed(segment, row, changed)
            else:
                verdict = HIT if outcome == "passed" else outcome    # failed / flaky on unchanged dependencies
            found.setdefault(nodeid, []).append(verdict)
    return {nodeid: (HIT if HIT in verdicts and not {"failed", "flaky"} & set(verdicts) else
                     next((v for v in verdicts if v in ("failed", "flaky")), verdicts[0]))
            for nodeid, verdicts in found.items()}


def _first_changed(segment, row, changed) -> str:
    hit = np.unpackbits(segment.bits[row] & changed, bitorder="little")
    key = segment.keys[int(np.flatnonzero(hit)[0])]
    return key[1]
