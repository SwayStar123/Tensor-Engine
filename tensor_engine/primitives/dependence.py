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


def einsum(spec: str, *masks) -> torch.Tensor:
    """The boolean einsum: an output entry is set iff some term of the sum has every factor set (exact counts)."""
    import torch
    return torch.einsum(spec, *(m.to(torch.float64) for m in masks)) > 0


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
    """The liveness rules and init law of an op without a parameter whose executed function is a gather (`copies`); a
    mixin listed before `Primitive`."""
    flip_sum = True             # each output entry is a sum of input entries (`Primitive.flip_sum`)

    def law(self, op, ins, sweep):
        """Its entries copied, at most rearranged: the law its inputs share, if they are parts of one tensor (read the
        same sources); `Primitive.law`'s when it is a scalar function at every place."""
        if self.scalar_function(op) is not None:
            return super().law(op, ins, sweep)
        parts = {frozenset(sweep.out.lineage[t.name]) for t in op.inputs}
        return ins[0] if len(set(ins)) == 1 and len(parts) == 1 else None

    def constants(self, op, step):
        index, inserted = copies(lambda xs: step.run(xs, None), step.shapes)
        return gather_constants(index, inserted, step.constants)

def windows(n_in: int, n_out: int, kernel: int = 1, stride: int = 1, padding: int = 0, dilation: int = 1,
            adaptive: bool = False) -> torch.Tensor:
    """Along one spatial axis: which input index each output index's window reads at each tap, (n_out, taps, n_in)
    (an adaptive window, PyTorch's [floor(o n_in / n_out), ceil((o + 1) n_in / n_out)), is its own taps)."""
    import torch
    o = torch.arange(n_out)[:, None]
    if adaptive:
        start, stop = (o * n_in) // n_out, -((-(o + 1) * n_in) // n_out)
        position = start + torch.arange(-(-n_in // n_out) + 1)[None]
        position = torch.where(position < stop, position, -1)
    else:
        position = o * stride - padding + torch.arange(kernel)[None] * dilation
    return position[..., None] == torch.arange(n_in)


def softmax_constants(finite: torch.Tensor, axis: int, sink: bool = False) -> torch.Tensor:
    """Structural constants of a softmax's weights: 0 at a -inf logit, 1 at a row's lone finite logit (no sink)."""
    import torch
    out = torch.where(finite, float("nan"), 0.0).to(torch.float64)
    if not sink:
        out[finite & (finite.sum(axis, keepdim=True) == 1).expand_as(finite)] = 1.0
    return out


def _windows(step: Step, out_shape, kernel_size, stride=1, padding=0, dilation=1, groups: int = 1,
             padding_mode: str = "zeros", pre_padding=None):
    """`torch_ops.convolution`'s structure: the (pre-padded) input's nonzero mask, each spatial axis's `windows`, the
    pre-padding's gather (None: zeros) and the channels per group (out, in)."""
    import torch.nn.functional as F
    nonzero, index = step.nonzero(0), None
    rank = len(kernel_size)
    if padding_mode != "zeros":            # the pre-padding is a gather of the input (reflect, replicate, circular)
        (index,), _ = copies(lambda xs: F.pad(xs[0], pre_padding, mode=padding_mode), [step.shapes[0]])
        nonzero, padding = nonzero.reshape(-1)[index], 0
    stride, dilation = ((value,) * rank if isinstance(value, int) else value for value in (stride, dilation))
    if isinstance(padding, str):
        padding = (0,) * rank if padding == "valid" else tuple(d * (k - 1) // 2 for k, d in zip(kernel_size, dilation))
    elif isinstance(padding, int):
        padding = (padding,) * rank
    axes = tuple(windows(nonzero.shape[2 + i], out_shape[2 + i], kernel_size[i], stride[i], padding[i], dilation[i])
                 for i in range(rank))
    return nonzero, axes, index, (out_shape[1] // groups, nonzero.shape[1] // groups)


def _window_letters(rank: int) -> tuple[str, str, str, str]:
    """Einsum letters of a convolution's output positions, taps and input positions (one per spatial axis) and the
    spec of its per-axis `windows` operands."""
    positions, taps, inputs = "pqr"[:rank], "tsu"[:rank], "ijk"[:rank]
    return positions, taps, inputs, ",".join(f"{p}{t}{i}" for p, t, i in zip(positions, taps, inputs))


def convolution_constants(step: Step, **spatial) -> torch.Tensor:
    """A convolution's output is an exact zero where every input entry its window reads in its group is."""
    import torch
    nonzero, axes, _, (per_out, per_in) = _windows(step, step.out_shape, **spatial)
    positions, _, inputs, windows_spec = _window_letters(len(axes))
    spec = f"{windows_spec},bc{inputs}->b{positions}"
    groups = step.out_shape[1] // per_out
    reached = [einsum(spec, *axes, nonzero[:, g * per_in:(g + 1) * per_in]) for g in range(groups)]
    return zero_unless(torch.stack(reached, 1).repeat_interleave(per_out, 1), step.out_shape)


def reduced_constants(step: Step, axes, keepdim: bool) -> torch.Tensor:
    """A reduction's output is an exact zero where every reduced entry is."""
    n = len(step.shapes[0])
    axes = tuple(a % n for a in ((axes,) if isinstance(axes, int) else axes))
    return zero_unless((step.constants[0] != 0).any(axes, keepdim=keepdim), step.out_shape)


def zero_unless(reached: torch.Tensor, shape) -> torch.Tensor:
    """Structural constants of an output that is an exact zero where no term reaches it (``reached`` False)."""
    import torch
    return torch.where(reached, float("nan"), 0.0).to(torch.float64).expand(tuple(shape))
