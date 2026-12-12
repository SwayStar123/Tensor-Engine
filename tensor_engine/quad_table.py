"""The verified core's replies to the `quad` requests of `CELLS` (activations at the input RMS ranges the engine reads),
generated once so a process reads them instead of recomputing them (~35 s per Hermite request).

Each entry is one request, by its SHA-256, and the core's exact reply: a request is answered from the table only when
it is that very request (r inside the same `gauss_quad.rms_range`, the same program, grid and level), so every value
read is the core's enclosure for it, never a snapped point. The table is read only under a stamp written by `--check`
(run by `tools/build_core.py` after building), which recomputes every cell with the built library and compares the
replies: the stamp names the library's and the table's digests, and a mismatch of either reads nothing (every request
goes to the core).

    python -m tensor_engine.quad_table --write    # regenerate from the built core
    python -m tensor_engine.quad_table --check    # recompute, compare, stamp
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from . import core

TABLE = Path(__file__).with_name("quad_table.json")
STAMP = core.LIBRARY.with_name("quad_table.stamp")

# (kind, fn, input RMS): "corr" the value map's Hermite request (`act_corr_bound`), "slope" the derivative map's,
# "abs" `act_abs_bound`, "moment<p>" `constants.act_moment_range`'s E fn(x)^p
CELLS: tuple[tuple[str, str, float], ...] = ()

_recorded: dict[str, str] | None = None     # while generating: every request's reply, the table unread


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def entries() -> dict[str, str]:
    """The table's replies by request digest, under a stamp matching this library and table; else none."""
    if not (core.available() and TABLE.exists() and STAMP.exists()):
        return {}
    if STAMP.read_text().split() != [_file_digest(core.LIBRARY), _file_digest(TABLE)]:
        return {}
    return json.loads(TABLE.read_text())


def ask(text: str) -> str:
    """The core's answer to a `quad` request: the table's reply for it, else the core's; a refusal raises."""
    reply = None if _recorded is not None else entries().get(_digest(text))
    if reply is None:
        reply = core.request(text)
        if _recorded is not None:
            _recorded[_digest(text)] = reply
    status, _, answer = reply.partition(" ")
    if status != "ok":
        raise core.CoreError(f"quad: {answer}")
    return answer


def _run(cell: tuple[str, str, float]) -> dict[str, str]:
    """The replies of every request a cell makes, from the core (the table unread, the caches cleared)."""
    global _recorded
    from . import constants, gauss_quad
    kind, fn, r = cell
    gauss_quad._request.cache_clear()
    gauss_quad._hermite.cache_clear()
    gauss_quad._abs_bound.cache_clear()
    _recorded = {}
    try:
        if kind in ("corr", "slope"):
            gauss_quad.hermite_coefficients(fn, r, derivative=kind == "slope")
        elif kind == "abs":
            gauss_quad.act_abs_bound(fn, r)
        else:
            constants.act_moment_range(fn, int(kind.removeprefix("moment")), r)
        return _recorded
    finally:
        _recorded = None


def generate(workers: int | None = None) -> dict[str, str]:
    """Every cell's replies from the built core, cells in parallel processes."""
    if not core.available():
        raise core.CoreError(f"the table needs the built core: {core.UNAVAILABLE.name}")
    table: dict[str, str] = {}
    with ProcessPoolExecutor(workers) as pool:
        for replies in pool.map(_run, CELLS):
            table.update(replies)
    return dict(sorted(table.items()))


def _text(table: dict[str, str]) -> str:
    return json.dumps(table, indent=0) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="regenerate the table from the built core")
    parser.add_argument("--check", action="store_true", help="recompute the table, compare and stamp it")
    parser.add_argument("--workers", type=int, help="parallel processes (default: one per CPU)")
    args = parser.parse_args(argv)
    if args.write == args.check:
        parser.error("give one of --write, --check")
    STAMP.unlink(missing_ok=True)
    table = _text(generate(args.workers))
    if args.write:
        TABLE.write_text(table)
    elif not TABLE.exists() or TABLE.read_text() != table:
        print(f"{TABLE.name} differs from the core's replies: regenerate it (python -m tensor_engine.quad_table "
              "--write)", file=sys.stderr)
        return 1
    STAMP.write_text(f"{_file_digest(core.LIBRARY)} {_file_digest(TABLE)}\n")
    print(f"{TABLE.name}: {len(json.loads(table))} replies checked against {core.LIBRARY.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
