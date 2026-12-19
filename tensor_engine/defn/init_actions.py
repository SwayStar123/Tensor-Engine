"""Init sweep observations. Finite simultaneous flips are not own-value resets.
Sum sites include intermediates; they carry no independence or attainment credit.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from .. import core, provenance
from ..assumptions import Stated
from ..errors import DerivationError
from ..graph import Op
from . import scalar, term
from .memo import dependent, term_for


class Sign(Enum):
    ZERO = "z"
    ODD = "o"
    EVEN = "e"
    MIXED = "m"


@dataclass(frozen=True)
class Sum:
    """An upper reading unless the indicated joint symmetries are supplied."""
    node: term.Term
    growing: tuple[term.Label, ...]
    clt_if: tuple[Stated, ...]


def _cross(owner, i, a):
    return Stated(f"init cross flip at {owner} instruction {i} label {a}",
                  "At each output entry, any two summands differing along this label have integrable product "
                  "and a joint-law symmetry negating the first and fixing the second, whatever the other indices.",
                  at=(owner,))


@dataclass(frozen=True)
class Feed:
    node: term.Ein
    port: int
    transposed: bool
    opposite: bool
    zdot: bool


@dataclass(frozen=True)
class Actions:
    finite: dict[str, Sign]
    parity: provenance.Parity
    sums: tuple[Sum, ...]
    feed: Feed | None
    simultaneous: tuple[Sign, ...]

    def record(self, op: Op, sweep: provenance.Sweep) -> None:
        """Commit once, after decoding the whole reply, also on the data shadow."""
        if f := self.feed:
            key = op.param.name, f.transposed
            sweep.fed.setdefault(key, []).append(op.inputs[f.port])
            sweep.hist = sweep.hist | {key}
            if f.zdot:
                sweep.out.zdot.append(op.output.name)


def _side(node, labels, side):
    if not isinstance(node, term.Param):
        return "0"
    return scalar._list(labels[l] for l, slot in zip(node.labels, node.slots) if slot and slot[0] == side)


@dependent
def _program(op, out):
    nodes, wire, labels = scalar.program(op, term.Defn(out))
    growing = (provenance.count_grows(l.terms) if l.count is not None or l.dim is not None else False
               for l in labels)
    sides = (_side(n, labels, side) for n in nodes for side in ("in_dims", "out_dims"))
    return nodes, tuple(labels), " ".join((wire, *(str(int(g)) for g in growing), *sides))


def _decode(reply, nodes, labels, keys, extra, op):
    if reply == "?":
        raise DerivationError("init actions: unsupported sweep; no verified use record")
    try:
        row, use, *records = reply.split("|")
        signs = tuple(map(Sign, row[::2]))
        safe = tuple(map(Sign, row[1::2]))
        if len(signs) != len(keys) + extra or len(signs) != len(safe):
            raise core.CoreError("wrong number of actions")
        if "-" in "".join(records) or use != "-" and "-" in use:
            raise core.CoreError("negative index")
        # No limit-law evidence at this boundary. In particular a finite even
        # action is NOT permission to delete the corresponding own key.
        values = {Sign.ODD: -1, Sign.MIXED: 0}
        parity = {k: values[v] for k, v in zip(keys, safe) if v in values}
        parity.update((k + provenance.OWN, 0) for k in keys)
        feed = None
        if use != "-":
            i, k, t, seen, z = use.split()
            bit = {"0": False, "1": True}
            slot = range(len(op.inputs))[int(k)]
            feed = Feed(nodes[int(i)], slot, bit[t], bit[seen], bit[z])
        sums = []
        for record in records:
            i, *axes = map(int, record.split())
            sums.append(Sum(nodes[i], tuple(labels[a] for a in axes),
                            tuple(_cross(op.output.name, i, a) for a in axes)))
        return Actions(dict(zip(keys, signs)), provenance.Parity.of(parity), tuple(sums), feed, signs[len(keys):])
    except (ValueError, KeyError, IndexError) as error:
        raise core.CoreError("malformed init actions reply") from error


def read(op: Op, xs, sweep: provenance.Sweep, ask: Callable[[str], str],
         simultaneous: tuple[tuple[Sign, ...], ...] = (), *, possible=()) -> Actions:
    """Bind the concrete sweep. Additional simultaneous rows include the parameter slot.
    Include any additional possible sources of a transpose correction in possible.
    Without the core an empty map or missing effect would be a positive claim: refuse.
    """
    from ..primitives import of
    if not core.available():
        raise DerivationError(f"{core.UNAVAILABLE.name}: cannot record init uses")
    definition = term_for(of(op), op)
    if definition is None:
        raise DerivationError(f"{op.output.name}: missing init term")
    if len(xs) != len(op.inputs) or any(len(row) != len(xs) + 1 for row in simultaneous):
        raise core.CoreError("wrong number of init ports")
    nodes, labels, wire = _program(op, definition.out)
    p = op.param
    name = p.name if p else None
    zero = name in sweep.out.zero
    flags = (bool(p and p.is_matrix), zero, bool(p and provenance.grows(p.in_dims)),
             bool(p and provenance.grows(p.out_dims)), (name, False) in sweep.hist, (name, True) in sweep.hist)
    keys = dict.fromkeys(k.removesuffix(provenance.OWN) for x in (*xs, possible) for k in x)
    if p:
        keys[name] = None
    codes = {-1: "o", 0: "m", None: "e"}
    rows = [(*(codes[x.get(k)] for x in xs), "z" if zero else "o" if name == k else "e") for k in keys]
    rows.extend(tuple(sign.value for sign in row) for row in simultaneous)
    request = " ".join((wire, *(str(int(b)) for b in flags), scalar._list(" ".join(row) for row in rows)))
    return _decode(ask(request), nodes, labels, keys, len(simultaneous), op)
