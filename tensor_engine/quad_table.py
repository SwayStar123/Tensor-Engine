"""The verified core's replies to the quadrature requests the engine makes at the table's cells (an activation's Hermite,
|act| or moment at one RMS range, a softmax integral or a chi² integral), generated once instead of recomputed
by every process.

A reply is read only for the very request it answers (r inside the same `gauss_quad.rms_range`, the same program, grid
and level; keyed by the request's SHA-256), so every value read is the core's enclosure for it, never a snapped point;
any other request goes to the core. The table records the digest of the quadrature ops' Lean sources it was generated
from (`tools/build_core.py`'s `sources_digest`) and is read only when the stamp `build_core` writes names that digest
and the library's own; `tests/test_gauss_quad.py` checks the digest and that the core reproduces sampled replies.

    python -m tensor_engine.quad_table --write                    # regenerate from the built core
    python -m tensor_engine.quad_table --write --add cells.json   # extend a current table
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from . import core

TABLE = Path(__file__).with_name("quad_table.json")
STAMP = core.LIBRARY.with_name("quad_table.stamp")

_recorded: dict[str, str] | None = None     # while generating: every request's reply, the table unread
_replies: dict[str, str] = {}               # this process's decoded core replies beyond the table, by request digest
BATCH = 64      # requests per batched core request (`prefetch`): the core holds their shared expansions at once


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def entries() -> dict[str, str]:
    """The table's replies by request digest when the stamp names this library and the table's sources; else none."""
    if not (core.available() and TABLE.exists() and STAMP.exists()):
        return {}
    table = json.loads(TABLE.read_text())
    return table["replies"] if STAMP.read_text().split() == [_file_digest(core.LIBRARY), table["core"]] else {}


def _known(key: str) -> str | None:
    """The reply `ask` reads without the core: while generating, one recorded; else the table's or the process's."""
    return _recorded.get(key) if _recorded is not None else entries().get(key) or _replies.get(key)


def answered(text: str) -> bool:
    return _known(_digest(text)) is not None


def ask(text: str) -> str:
    """The core's answer to a quadrature request: the table's reply for it, else the core's (kept for the process); a
    refusal raises."""
    key = _digest(text)
    reply = _known(key)
    if reply is not None:
        return core.decode_reply(text, reply)
    reply = core.request(text)
    decoded = core.decode_reply(text, reply)        # a refused or malformed reply raises here, unkept
    (_replies if _recorded is None else _recorded)[key] = reply
    return decoded


def group(groups: dict, text: str) -> None:
    """Add a nest-shift request to ``groups``: by equal grid (its header's last three fields and its blocks, held once
    per group), digest -> header."""
    op, header, blocks = text.split("\n", 2)
    groups.setdefault((op, tuple(header.rsplit(" ", 3)[1:]), blocks), {})[_digest(text)] = header


def _batch(op, headers: dict[str, str], blocks) -> dict[str, str]:
    """One core request for equal-grid headers (`NestApi.batch`: they share inner expansions, each reply its request's
    own), the replies keyed as the individual requests'."""
    answers = core.ask("\n".join((op, "|".join(headers.values()), blocks))).splitlines()
    return {key: "ok " + answer for key, answer in zip(headers, answers, strict=True)}


def prefetch(groups: dict) -> None:
    """Ask the core for the requests of ``groups`` (`group`) that `ask` would, at most `BATCH` of a grid in one request;
    a refused batch (its summed work over the core's limit, or one request refused) leaves its requests to `ask`."""
    for (op, _, blocks), headers in groups.items():
        missing = [(key, header) for key, header in headers.items() if _known(key) is None]
        for start in range(0, len(missing), BATCH) if len(missing) > 1 else ():
            with contextlib.suppress(core.CoreError):
                (_replies if _recorded is None else _recorded).update(
                    _batch(op, dict(missing[start:start + BATCH]), blocks))


def _shift_replies(sigma, level, requests):
    """Batch equal-grid headers in the core; replies are keyed by the individual requests, as at runtime."""
    from . import gauss_quad, softmax_moments
    texts = [gauss_quad._nest_request(**softmax_moments._program(g, c, sigma, sink, parts, e),
                                      **softmax_moments._grid(g, c, sigma, sink, parts, e, level))
             for g, c, sink, parts, e in requests]
    groups, replies = {}, {}
    for text in texts:
        group(groups, text)
    for (op, _, blocks), headers in groups.items():
        replies.update(_batch(op, headers, blocks))
    return replies


def _row_replies(classes, constant, sink, common, degree, level):
    """The replies of every entry of one row's `ClassMoments` table up to ``degree``, the table unread."""
    global _recorded
    from . import softmax_moments
    for cached in (softmax_moments._class_entry, softmax_moments._entry, softmax_moments._means):
        cached.cache_clear()
    moments = softmax_moments.class_moments(tuple(map(tuple, classes)), constant, degree, sink, common)
    _recorded = {}
    try:
        moments.bounds(dict.fromkeys(moments.keys(), 1), level)
        return _recorded
    finally:
        _recorded = None


def _run(cell: list) -> dict[str, str]:
    """The replies of every request a cell makes, from the core (the table unread, the caches cleared). A cell is
    ["hermite", fn, r, degree, derivative], ["abs", fn, r, tolerance, derivative] or
    ["moment", fn, p, r, tolerance, size, derivative], r an exact rational "n/d"; also
    ["chi", k, damping, j, level], ["softmax", sigma, level, requests] or
    ["rows", classes, constant, sink, common, degree, level] (every entry of a multi-scale or shared-part row)."""
    global _recorded
    from . import gauss_quad
    kind, fn, *args = cell
    if kind == "softmax":
        return _shift_replies(fn, *args)
    if kind == "rows":
        return _row_replies(fn, *args)
    gauss_quad._request.cache_clear()
    gauss_quad._hermite.cache_clear()
    gauss_quad._abs_bound.cache_clear()
    _recorded = {}
    try:
        if kind == "chi":
            from .step_constants import _chi2_entry
            damping, j, level = args
            _chi2_entry.__wrapped__(Fraction(fn), Fraction(damping), j, level)
        elif kind == "hermite":
            r, degree, derivative = args
            gauss_quad.hermite_coefficients(fn, Fraction(r), degree, derivative)
        elif kind == "abs":
            r, tolerance, derivative = args
            gauss_quad.act_abs_bound(fn, Fraction(r), tolerance, derivative)
        else:
            p, r, tolerance, size, derivative = args
            gauss_quad.act_moment_bound(fn, p, Fraction(r), tolerance, size, derivative)
        return _recorded
    finally:
        _recorded = None


def generate(cells: list, workers: int | None = None) -> dict[str, str]:
    """Every cell's replies from the built core, cells in parallel processes."""
    if not core.available():
        raise core.CoreError(f"the table needs the built core: {core.UNAVAILABLE.name}")
    replies: dict[str, str] = {}
    with ProcessPoolExecutor(workers) as pool:
        for recorded in pool.map(_run, cells):
            replies.update(recorded)
    return dict(sorted(replies.items()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true", required=True, help="regenerate the replies from the built core")
    parser.add_argument("--add", type=Path, help="extend a current table with cells from this JSON array")
    parser.add_argument("--workers", type=int, help="parallel processes (default: one per CPU)")
    args = parser.parse_args(argv)
    from tools.build_core import sources_digest
    previous = json.loads(TABLE.read_text())
    digest = sources_digest()
    if not STAMP.exists() or STAMP.read_text().split() != [_file_digest(core.LIBRARY), digest]:
        parser.error("build the core from these sources before generating replies")
    cells = previous["cells"]
    if args.add:
        if previous["core"] != digest:
            parser.error("regenerate the table before extending it with a different core")
        extra = [c for c in json.loads(args.add.read_text()) if c not in cells]
        replies = previous["replies"] | generate(extra, args.workers)
        cells.extend(extra)
    else:
        replies = generate(cells, args.workers)
    table = {"core": digest, "cells": cells, "replies": dict(sorted(replies.items()))}
    TABLE.write_text(json.dumps(table, indent=0) + "\n")
    print(f"{TABLE.name}: {len(table['replies'])} replies for {len(cells)} cells")
    return 0


if __name__ == "__main__":     # through the package's module: `_run` records into the `_recorded` `ask` reads
    from tensor_engine.quad_table import main as packaged
    sys.exit(packaged())
