"""The verified core's replies to the `quad` requests the engine makes at the table's cells (an activation's Hermite,
|act| or moment request at one input RMS range), generated once so a process reads them instead of recomputing them
(~35 s per Hermite request).

A reply is read only for the very request it answers (r inside the same `gauss_quad.rms_range`, the same program, grid
and level; keyed by the request's SHA-256), so every value read is the core's enclosure for it, never a snapped point;
any other request goes to the core. The table records the digest of the `quad` op's Lean sources it was generated
from (`sources_digest`) and is read only when the built library's stamp (written by `tools/build_core.py`) names the
same digest; `tests/test_gauss_quad.py` checks the digest and (slow) that the core reproduces every reply.

    python -m tensor_engine.quad_table --write    # regenerate the replies of the table's cells from the built core
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from . import core

TABLE = Path(__file__).with_name("quad_table.json")
STAMP = core.LIBRARY.with_name("quad_table.stamp")
FORMAL = Path(__file__).resolve().parent.parent / "formal"
QUAD_API = "TensorEngine.Core.GaussApi"

_recorded: dict[str, str] | None = None     # while generating: every request's reply, the table unread


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sources_digest(formal: Path = FORMAL) -> str:
    """SHA-256 of the toolchain pin and the `quad` op's Lean sources (`QUAD_API`'s import closure)."""
    seen: dict[str, str] = {}
    todo = [QUAD_API]
    while todo:
        module = todo.pop()
        if module not in seen:
            seen[module] = (formal / Path(*module.split("."))).with_suffix(".lean").read_text()
            todo += re.findall(r"^import (TensorEngine\.\S+)", seen[module], re.M)
    parts = [(formal / "lean-toolchain").read_text()] + [f"{m}\n{seen[m]}" for m in sorted(seen)]
    return _digest("\0".join(parts))


@lru_cache(maxsize=1)
def entries() -> dict[str, str]:
    """The table's replies by request digest when the built library's stamp names the table's sources; else none."""
    if not (core.available() and TABLE.exists() and STAMP.exists()):
        return {}
    table = json.loads(TABLE.read_text())
    return table["replies"] if STAMP.read_text().strip() == table["core"] else {}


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


def _run(cell: list) -> dict[str, str]:
    """The replies of every request a cell makes, from the core (the table unread, the caches cleared). A cell is
    ["hermite", fn, r, degree, derivative], ["abs", fn, r, tolerance] or ["moment", fn, p, r, tolerance, size], r an
    exact rational "n/d"."""
    global _recorded
    from . import gauss_quad
    kind, fn, *args = cell
    gauss_quad._request.cache_clear()
    gauss_quad._hermite.cache_clear()
    gauss_quad._abs_bound.cache_clear()
    _recorded = {}
    try:
        if kind == "hermite":
            r, degree, derivative = args
            gauss_quad.hermite_coefficients(fn, Fraction(r), degree, derivative)
        elif kind == "abs":
            r, tolerance = args
            gauss_quad.act_abs_bound(fn, Fraction(r), tolerance)
        else:
            p, r, tolerance, size = args
            gauss_quad.act_moment_bound(fn, p, Fraction(r), tolerance, size)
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
    parser.add_argument("--workers", type=int, help="parallel processes (default: one per CPU)")
    args = parser.parse_args(argv)
    cells = json.loads(TABLE.read_text())["cells"]
    table = {"core": sources_digest(), "cells": cells, "replies": generate(cells, args.workers)}
    TABLE.write_text(json.dumps(table, indent=0) + "\n")
    print(f"{TABLE.name}: {len(table['replies'])} replies for {len(cells)} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
