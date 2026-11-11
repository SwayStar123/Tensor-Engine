"""Shared helpers of the index-dependence rules (`Primitive.demand`, `Primitive.constants`; `liveness`).

A rule sees one executed op (`Step`): its executed shapes and attributes and its inputs' structural constants (a float
tensor of each input's executed shape: the constant value of an entry that is one, 0 for an exact zero or -inf for a
masked score, NaN for an entry that varies). It never reads the model's values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from .. import executed_axes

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

    def none(self, slot: int) -> torch.Tensor:
        """No entry of input ``slot`` demanded."""
        import torch
        return torch.zeros(self.shapes[slot], dtype=torch.bool)


def varying(shape) -> torch.Tensor:
    """Structural constants of a tensor none of whose entries is one."""
    import torch
    return torch.full(tuple(shape), float("nan"), dtype=torch.float64)


def einsum(spec: str, *masks) -> torch.Tensor:
    """The boolean einsum: an output entry is set iff some term of the sum has every factor set (exact counts)."""
    import torch
    return torch.einsum(spec, *(m.to(torch.float64) for m in masks)) > 0


def reduce_to(mask: torch.Tensor, shape) -> torch.Tensor:
    """``mask`` folded onto an operand that broadcasts to it (numpy alignment): an operand entry is set iff some entry
    it is broadcast to is."""
    shape = tuple(shape)
    lead = mask.dim() - len(shape)
    if lead < 0 or any(n not in (1, m) for n, m in zip(shape, mask.shape[lead:])):
        raise ValueError(f"liveness: shape {shape} does not broadcast to {tuple(mask.shape)}")
    folded = mask.any(dim=tuple(range(lead))) if lead else mask
    axes = tuple(a for a, (n, m) in enumerate(zip(shape, folded.shape)) if n != m)
    return folded.any(dim=axes, keepdim=True) if axes else folded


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


def gather_demand(index: list, out: torch.Tensor, shapes: list) -> list:
    """Each input's entries some demanded output entry copies (`copies`)."""
    import torch
    ins = []
    for idx, shape in zip(index, shapes):
        mask = torch.zeros(int(torch.Size(shape).numel()), dtype=torch.bool)
        mask[idx[out & (idx >= 0)]] = True
        ins.append(mask.reshape(shape))
    return ins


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

    def constants(self, op, step):
        index, inserted = copies(lambda xs: step.run(xs, None), step.shapes)
        return gather_constants(index, inserted, step.constants)

    def demand(self, op, step, out):
        index, _ = copies(lambda xs: step.run(xs, None), step.shapes)
        return gather_demand(index, out, step.shapes), None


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


def pointwise(step: Step, out: torch.Tensor, product: tuple[int, ...] = ()) -> list:
    """Each output entry reads the same (broadcast) entry of every input; the inputs in ``product`` are factors of one
    product, so one is read only where the other factors are not exact zeros."""
    import torch
    ins = []
    for slot, shape in enumerate(step.shapes):
        m = out
        for other in product:
            if slot in product and other != slot:
                m = m & torch.broadcast_to(step.nonzero(other), out.shape)
        ins.append(reduce_to(m, shape))
    return ins


def param_copies(step: Step, out: torch.Tensor, inputs: list, guard: torch.Tensor | None = None) -> torch.Tensor:
    """The parameter entries some demanded output entry reads (where ``guard`` holds), for an op that copies a
    parameter entry into each output entry when its inputs are ``inputs`` (a broadcast bias at zero input, a gain at
    unit input)."""
    (index,), _ = copies(lambda ws: step.run(inputs, ws[0]), [step.w_shape])
    return gather_demand([index], out if guard is None else out & guard, [step.w_shape])[0]


def summed_product(out: torch.Tensor, a: torch.Tensor, b: torch.Tensor, axes) -> tuple:
    """For ``(a * b).sum(axes)`` with a, b broadcast-compatible nonzero masks: which entries of each factor some
    demanded output entry reads (a term counts where the other factor is not an exact zero)."""
    import torch
    full = torch.broadcast_shapes(a.shape, b.shape)
    wide = out
    for axis in sorted(ax % len(full) for ax in axes):
        wide = wide.unsqueeze(axis)
    wide = torch.broadcast_to(wide, full)
    return (reduce_to(wide & torch.broadcast_to(b, full), a.shape),
            reduce_to(wide & torch.broadcast_to(a, full), b.shape))


def softmax_rows(out: torch.Tensor, finite: torch.Tensor, axis: int, read: torch.Tensor | None = None,
                 sink: bool = False) -> torch.Tensor:
    """The logits a softmax along ``axis`` reads for its demanded outputs (``out``; ``read``: where the weights
    multiply something not an exact zero, for a weighted sum): every finite logit of a row with a demanded finite
    entry, unless the row has a single finite logit and no ``sink`` (its weight is the constant 1)."""
    hit = out & finite if read is None else out & finite & read
    rows = hit.any(axis, keepdim=True)
    several = finite.sum(axis, keepdim=True) > (0 if sink else 1)
    return finite & rows & several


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


def convolution(step: Step, out: torch.Tensor, **spatial) -> tuple[torch.Tensor, torch.Tensor]:
    """`torch_ops.convolution`'s demand: each output pixel reads, at each tap, the input pixel its window places there
    (`windows`), over the input channels of its group. Returns the input's and the (out, in / groups, taps) kernel's."""
    import math
    import torch
    nonzero, axes, index, (per_out, per_in) = _windows(step, out.shape, **spatial)
    positions, taps, inputs, windows_spec = _window_letters(len(axes))
    x = torch.zeros(nonzero.shape, dtype=torch.bool)
    w = torch.zeros((out.shape[1], per_in, math.prod(a.shape[1] for a in axes)), dtype=torch.bool)
    for g in range(out.shape[1] // per_out):
        o, c = out[:, g * per_out:(g + 1) * per_out], slice(g * per_in, (g + 1) * per_in)
        x[:, c] = einsum(f"b{positions},{windows_spec}->b{inputs}", o.any(1), *axes)[:, None]
        reach = einsum(f"{windows_spec},bc{inputs}->bc{positions}{taps}", *axes, nonzero[:, c])
        w[g * per_out:(g + 1) * per_out] = einsum(f"bo{positions},bc{positions}{taps}->oc{taps}", o, reach).flatten(2)
    return (x if index is None else gather_demand([index], x, step.shapes[:1])[0]), w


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
    axes = executed_axes.at((axes,) if isinstance(axes, int) else axes, len(step.shapes[0]))
    return zero_unless((step.constants[0] != 0).any(axes, keepdim=keepdim), step.out_shape)


def reduction(step: Step, out: torch.Tensor, axes, keepdim: bool) -> list:
    """A reduction (sum, mean) over ``axes``: every reduced entry is read by its output entry."""
    axes = sorted(executed_axes.at((axes,) if isinstance(axes, int) else axes, len(step.shapes[0])))
    if not keepdim:
        for a in axes:
            out = out.unsqueeze(a)
    return [out.expand(step.shapes[0]).clone()]


def zero_unless(reached: torch.Tensor, shape) -> torch.Tensor:
    """Structural constants of an output that is an exact zero where no term reaches it (``reached`` False)."""
    import torch
    return torch.where(reached, float("nan"), 0.0).to(torch.float64).expand(tuple(shape))
