"""A primitive's init parity (`Primitive.init_parity`) from its term: per source key, the output's parity under that
key's flip from its inputs' and its parameter's (`ZERO`: exactly zero at init; `FREE`: a sign-symmetric draw no other
op reads, whose flip may join the key's), decided by the verified core (`Core/Flip.lean`) over the term's scalar
projection (`defn.scalar`). An own-values key (`provenance.OWN`) is also mixed where a sum over a growing feature label
or a broadcast along a feature label reads it. A zero absorbs only finite factors (`Flip.wild`); a divisor not known
zero is read nonzero. Without the core: generic in every input and the parameter."""
from __future__ import annotations

from functools import lru_cache

from .. import core
from ..provenance import OWN, Parity, count_grows, par_generic
from . import scalar, term

ZERO, FREE = "zero", "free"
CODES = {ZERO: "0", -1: "1", None: "2", 0: "3", FREE: "4"}     # zero, odd, even (absent), mixed, free
VALUES = {"0": -1, "1": -1, "3": 0}       # an exactly zero output is odd too (-0 = 0), as sums with odd terms read it


def _label(lab: term.Label) -> str:
    """0: not a feature; 1: a feature; 2: a feature whose sum adds a growing number of terms (a packed one too)."""
    if lab.sort != term.FEATURE:
        return "0"
    return "2" if lab.dim is None and lab.count is None or count_grows(lab.terms) else "1"


def _slots(xs, w) -> list:
    """Each slot's parity (`Parity.of`) or sentinel, the parameter's last (even where there is none)."""
    return [p if isinstance(p, str) else Parity.of(p) for p in (*xs, {} if w is None else w)]


def _fallback(op, defn, xs, w):
    return par_generic(*(p for p in _slots(xs, w) if isinstance(p, Parity)))


@core.verified(_fallback)
def init_parity(op, defn, xs: list, w) -> Parity:
    """``xs``: the inputs' parities (mappings) or `ZERO`; ``w``: the parameter's, `ZERO`, `FREE`, or None."""
    _, wire, labels = scalar.program(op, defn)
    slots = _slots(xs, w)
    keys = sorted(set().union(*(p for p in slots if isinstance(p, Parity))))
    rows = {k: " ".join([str(int(k.endswith(OWN))),
                         *(CODES[p.get(k) if isinstance(p, Parity) else p] for p in slots)]) for k in keys}
    distinct = sorted(set(rows.values()))
    flags = " ".join([str(len(labels)), *map(_label, labels)])
    reply = dict(zip(distinct, _ask(f"scalar.parity {wire} {flags} {len(distinct)} {' '.join(distinct)}")))
    return Parity.of({k: VALUES[reply[row]] for k, row in rows.items() if reply[row] in VALUES})


@lru_cache(maxsize=16384)
def _ask(request: str) -> str:
    return core.ask(request)
