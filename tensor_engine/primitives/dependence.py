"""Shared helpers of the structural-constants rules (`Primitive.constants`; `liveness`).

A rule sees one executed op (`Step`): its executed shapes and attributes and its inputs' structural constants (a float
tensor of each input's executed shape: the constant value of an entry that is one, 0 for an exact zero or -inf for a
masked score, NaN for an entry that varies). It never reads the model's values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import torch

LABEL = 2.0 ** 32       # copy labels start here: exact in float64, far from any constant an op inserts


@dataclass(frozen=True)
class Step:
    op: object
    ctx: object
    shapes: list            # the inputs' executed shapes
    out_shape: tuple
    w_shape: tuple | None   # the parameter's stored shape (None: no parameter)
    constants: list         # the inputs' structural constants (float64 tensors of their shapes; NaN: varies)
    run: Callable           # (inputs, parameter) -> the op's output, the executor's own function
    sources: tuple          # per input: the tape entry that computed its executed tensor (None: a graph input)

    def same(self, i: int, j: int) -> bool:
        """Whether inputs ``i`` and ``j`` are one executed tensor (so their difference is an exact zero)."""
        return self.sources[i] == self.sources[j] and self.sources[i] is not None

    def nonzero(self, slot: int) -> torch.Tensor:
        """Input ``slot``'s entries that are not an exact structural zero."""
        return self.constants[slot] != 0


def varying(shape) -> torch.Tensor:
    """Structural constants of a tensor none of whose entries is one."""
    import torch
    return torch.full(tuple(shape), float("nan"), dtype=torch.float64)



def copies(fn: Callable, shapes: list) -> tuple[list, torch.Tensor]:
    """For a map each of whose output entries is a copy of one entry of its inputs or a constant it inserts (a gather:
    reshape, permute, select, concatenate, pad, crop, nearest resize, broadcast): run ``fn`` (inputs -> output) on
    distinct integer labels. Returns per input the flat index of the entry each output entry copies (-1: another
    input's or none) and the output's inserted constants (NaN where an entry is a copy). A second run on permuted
    labels must decode to the same copies, which rejects a map that combines entries (a mean, a difference)."""
    import torch
    sizes = [int(torch.Size(shape).numel()) for shape in shapes]
    order = torch.arange(sum(sizes))
    first = _decode(fn(_labels(order, shapes)), sizes)
    shuffled = torch.randperm(len(order), generator=torch.Generator().manual_seed(0))
    index, inserted = _decode(fn(_labels(shuffled, shapes)), sizes, shuffled)
    same = torch.equal(inserted.nan_to_num(LABEL), first[1].nan_to_num(LABEL))
    if not same or not all(torch.equal(a, b) for a, b in zip(first[0], index)):
        raise ValueError("liveness: a gather rule's op does not copy its entries (it combines them)")
    return index, inserted


def _labels(order: torch.Tensor, shapes: list) -> list:
    """Each input's entries labelled LABEL + their position in ``order`` (all inputs' entries numbered in turn)."""
    import torch
    labels, start = [], 0
    for shape in shapes:
        n = int(torch.Size(shape).numel())
        labels.append((order[start:start + n].to(torch.float64) + LABEL).reshape(shape))
        start += n
    return labels


def _decode(out: torch.Tensor, sizes: list, order: torch.Tensor | None = None) -> tuple[list, torch.Tensor]:
    """Per input, the flat index each output entry copies (-1: none), and the inserted constants (`copies`)."""
    import torch
    is_label = out >= LABEL
    number = out[is_label] - LABEL
    if not (number == number.round()).all() or (number >= sum(sizes)).any():
        raise ValueError("liveness: a gather rule's op does not copy its entries (it combines them)")
    flat = torch.full(out.shape, -1, dtype=torch.long)
    flat[is_label] = number.long() if order is None else order.argsort()[number.long()]
    index, start = [], 0
    for n in sizes:
        index.append(torch.where((flat >= start) & (flat < start + n), flat - start, -1))
        start += n
    return index, torch.where(is_label, float("nan"), out)


def gather_constants(index: list, inserted: torch.Tensor, constants: list) -> torch.Tensor:
    """The output's structural constants: a copied entry's source's, an inserted entry's own value."""
    out = inserted.clone()
    for idx, c in zip(index, constants):
        hit = idx >= 0
        out[hit] = c.reshape(-1)[idx[hit]]
    return out


class Gather:
    """The liveness rules of an op without a parameter whose executed function is a gather (`copies`); a mixin listed
    before `Primitive`."""
    flip_sum = True             # each output entry is a sum of input entries (`Primitive.flip_sum`)
