"""Which input entry each output entry of a term of moves reads, found by executing the term on the input's entry
numbers (one table for a regroup, selection, copy and permutation alike)."""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
import torch

from ..graph import Dim
from ..physical_layout import factors
from . import term
from .run import interpret

ENTRIES = 1 << 22       # the largest tensor whose entries are numbered


class Unread(Exception):
    """A term of moves whose entry map is not read: the reason."""


@dataclass(frozen=True)
class EntryMap:
    """Output entry -> input entry over the positions (``positions``: each output position's input position, None: all
    in order) and over the features flattened in dims order (``features``, likewise). ``inputs``, ``outputs``: the
    executed extent of each feature dim."""
    positions: np.ndarray | None
    features: np.ndarray | None
    inputs: tuple
    outputs: tuple


def _axes(layout, dims, ctx, positions: int | None, pinned: int | None = None):
    """(role, extent) per executed axis of a tensor of ``dims`` stored as ``layout`` (None: batch, positions, dims):
    "batch", "positions" (``pinned`` when given, else the layout's recorded extent or ``positions``, None: unknown) or
    the dims a storage axis holds."""
    if layout is None:
        return [("batch", 1), ("positions", pinned or positions), *(((d,), ctx.size(d)) for d in dims)]
    axes = []
    for entry in layout:
        parts = factors(entry)
        if entry == "batch":
            axes.append(("batch", 1))
        elif all(isinstance(d, Dim) for d in parts):
            axes.append((parts, math.prod(ctx.size(d) for d in parts)))
        else:
            axes.append(("positions", pinned or (entry if isinstance(entry, int) else positions)))
    return axes


def positions_of(t, default: int) -> int:
    """``t``'s executed position extent: its layout's recorded one, else ``default``."""
    layout = term.placement(t) or ()
    return next((e for e in layout if isinstance(e, int)), default)


def _held(axes, role) -> list[int]:
    return [k for k, (r, _) in enumerate(axes) if r == role]


def _coordinates(entries, shape):
    return np.stack(np.unravel_index(entries.ravel(), shape)).reshape(len(shape), *entries.shape)


def _labels(ix):
    """The labels an index map names."""
    for f in fields(ix):
        value = getattr(ix, f.name)
        for v in value if isinstance(value, tuple) else (value,):
            if isinstance(v, term.Label):
                yield v


def read(move: term.Term, op, ctx, positions: int, dims=None) -> EntryMap:
    """The `EntryMap` of ``move`` (moves of the op's one input, or of a tensor of ``dims`` stored canonically); `Unread`
    says why it is not read. Moves that name no position or batch label leave the positions in place, so one position
    is numbered; those along the batch axis are refused (it is numbered at extent 1)."""
    x, y = op.inputs[0], op.output
    layout = term.placement(x) if dims is None else None
    dims = x.dims if dims is None else dims
    named = {lab for m in term.walk(move) if isinstance(m, term.Move) for lab in _labels(m.ix)}
    if any(lab.sort == term.BATCH for lab in named):
        raise Unread("a move along the batch axis, which is numbered at extent 1")
    pinned = 1 if all(lab.sort == term.FEATURE for lab in named) else None
    source = _axes(layout, dims, ctx, positions, pinned)
    held = [d for r, _ in source if r not in ("batch", "positions") for d in r]
    if len(_held(source, "positions")) != 1 or len(_held(source, "batch")) != 1 or sorted(
            d.name for d in held) != sorted(d.name for d in dims):
        raise Unread(f"{x.name}'s executed axes are not a batch, one position axis and its dims")
    shape = [n for _, n in source]
    if math.prod(shape) > ENTRIES:
        raise Unread(f"{x.name} has more than {ENTRIES} entries to number")
    ids = torch.arange(1, math.prod(shape) + 1, dtype=torch.float64).reshape(shape)
    try:
        moved = interpret(term.Defn(move, None), op, [ids], None, ctx)
    except (ValueError, IndexError) as e:
        raise Unread(f"the moves do not execute on numbered entries ({e})") from e
    sink = _axes(term.placement(y), y.dims, ctx, None, pinned)
    if not _held(sink, "positions") and len(_held(sink, "batch")) == 1:
        at = _held(sink, "batch")[0] + 1        # an integer index removed the position axis: one position remains
        sink.insert(at, ("positions", 1))
        moved = moved.unsqueeze(at)
    others = math.prod(n for r, n in sink if r != "positions" and n is not None)
    sink = [(r, moved.numel() // others if n is None else n) for r, n in sink]
    sides = [k for k, (r, _) in enumerate(sink) if r not in ("batch", "positions")]
    if ([n for _, n in sink] != list(moved.shape) or len(_held(sink, "positions")) != 1
            or len(_held(sink, "batch")) != 1 or any(len(sink[k][0]) != 1 for k in sides)
            or sorted(d.name for k in sides for d in sink[k][0]) != sorted(d.name for d in y.dims)):
        raise Unread(f"{y.name}'s executed axes are not a batch, one position axis and one axis per dim that hold the "
                     "moved entries")
    entries = moved.round().long().numpy() - 1
    if (entries < 0).any():
        raise Unread("a move fills entries outside its input (padding)")
    at = _coordinates(entries, shape)
    position = at[_held(source, "positions")[0]]
    feature = np.zeros(entries.shape, dtype=np.int64)
    for d in dims:
        k = next(k for k, (r, _) in enumerate(source) if r not in ("batch", "positions") and d in r)
        parts = source[k][0]
        part = np.unravel_index(at[k].ravel(), [ctx.size(p) for p in parts])[parts.index(d)].reshape(entries.shape)
        feature = feature * ctx.size(d) + part
    order = [_held(sink, "batch")[0], _held(sink, "positions")[0],
             *(next(k for k in sides if sink[k][0][0].name == d.name) for d in y.dims)]

    def table(a):
        a = np.transpose(a, order)
        return a.reshape(a.shape[1], -1)
    p_in, f_in = table(position), table(feature)
    if not ((p_in == p_in[:, :1]).all() and (f_in == f_in[:1]).all()):
        raise Unread("an output entry's input position or feature depends on the output's other coordinates")
    p, f = p_in[:, 0], f_in[0]
    sizes_in = tuple(ctx.size(d) for d in dims)
    return EntryMap(None if pinned or (len(p) == positions and (p == np.arange(positions)).all()) else p,
                    None if len(f) == math.prod(sizes_in) and (f == np.arange(len(f))).all() else f,
                    sizes_in, tuple(ctx.size(d) for d in y.dims))
