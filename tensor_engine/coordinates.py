"""Exact feature coordinate maps along value-preserving paths: which coordinate of a root tensor each coordinate holds.

A map gives each feature axis its digits, major to minor, as atoms of the root's coordinates: a root axis, or a part of
an atom a row-major regroup split into dims (the dims fix every digit's extent, so equal parts are equal digits). Two
tensors hold the root's entries at the same coordinates iff their maps are equal in `normal` form.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Root:
    name: str
    axis: int


@dataclass(frozen=True)
class Part:
    of: Root | Part
    dims: tuple             # the dims the atom was split into, row-major
    index: int


def source(name: str, dims) -> tuple:
    return tuple((Root(name, k),) for k in range(len(dims)))


def regrouped(held: tuple, lead: int, tail: int, dims: tuple) -> tuple | None:
    """``held`` regrouped row-major, its ``lead`` first and ``tail`` last axes kept and the axes between into ``dims``:
    one axis split into them, or several merged into one; None where neither (no exact map without the extents)."""
    inner = held[lead:len(held) - tail]
    if len(dims) == 1 and inner:
        middle = (tuple(atom for axis in inner for atom in axis),)
    elif len(inner) == 1 and len(inner[0]) == 1:
        middle = tuple((Part(inner[0][0], tuple(dims), i),) for i in range(len(dims)))
    elif not inner and not dims:
        middle = ()
    else:
        return None
    return normal(held[:lead] + middle + held[len(held) - tail:])


def covers(axis: tuple, atoms: tuple) -> bool:
    """Whether ``axis`` holds exactly the coordinates of ``atoms``, in any order: each split whole, nothing else."""
    held = set(axis)
    if len(held) < len(axis):
        return False
    merged = True
    while merged:
        merged = False
        for part in [atom for atom in held if isinstance(atom, Part)]:
            whole = {Part(part.of, part.dims, i) for i in range(len(part.dims))}
            if whole <= held:
                held = (held - whole) | {part.of}
                merged = True
                break
    return held == set(atoms)


def normal(held: tuple) -> tuple:
    """Each axis with the parts of one split, in order, merged back into the atom they split."""
    return tuple(_merged(axis) for axis in held)


def _merged(axis: tuple) -> tuple:
    out: list = []
    for atom in axis:
        out.append(atom)
        while out and isinstance(out[-1], Part) and out[-1].index == len(out[-1].dims) - 1:
            whole = out[-1]
            n = len(whole.dims)
            run = out[-n:]
            if len(run) < n or run != [Part(whole.of, whole.dims, i) for i in range(n)]:
                break
            del out[-n:]
            out.append(whole.of)
    return tuple(out)
