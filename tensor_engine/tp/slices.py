"""Slices of one tensor along its fixed dims as views of one shared weight (`Series` parts, `Tape` splits)."""

from __future__ import annotations

import functools
import weakref

import torch
from torch._C._functorch import is_functorch_wrapped_tensor
from torch.utils._pytree import tree_map

from ..errors import LimitRefusal

HELD = "a map of a row-held init's entries beyond its gathers and permutations reads rows it does not hold"


class Slices:
    """The slices of one tensor along its fixed dims ``dims`` (`program.LimitModel._slices`): ``value`` and each entry's
    slice (``index``, row-major over ``dims``, broadcasting to ``value``). Its parts are `SliceView`s sharing it.
    ``held``: (peaks, live) of every slice where ``value`` holds only some (a row-held parameter's,
    `LimitModel.rows`): what would read the others' entries (`HELD`) refuses."""

    def __init__(self, value: torch.Tensor, index: torch.Tensor, count: int, dims: tuple, held: tuple | None = None):
        self.value, self.index, self.count, self.dims = value, index, count, dims
        self.held = held is not None
        if held is not None:
            self.peaks, self.live = held
        self.derived: dict = {}     # pointwise maps, permutations: (Slices or None, weakrefs to its key's other id()s)
        self.gathered: tuple | None = None      # (indices, its gather): the last gather only (a batch's, `_gathered`)

    def per_slice(self, x: torch.Tensor, reduce: str) -> torch.Tensor:
        """``x`` (``value``'s shape) reduced per slice ("amax" or an integer "sum"), first along the dims ``index`` broadcasts."""
        assert self.index.ndim in (0, x.ndim)       # the index is full rank (`_coordinates`)
        spread = tuple(k for k, n in enumerate(self.index.shape) if n == 1 and x.shape[k] > 1)
        if spread:
            x = x.amax(spread, keepdim=True) if reduce == "amax" else x.sum(spread, keepdim=True)
        return x.new_zeros(self.count).scatter_reduce(0, self.index.expand(x.shape).reshape(-1), x.reshape(-1), reduce)

    @functools.cached_property
    def peaks(self) -> torch.Tensor:
        """Each slice's largest |entry| (`_peak`): max(max x, -min x) along the dims ``index`` broadcasts first (no
        full-size |x|)."""
        x = self.value
        spread = tuple(k for k, n in enumerate(self.index.shape) if n == 1 and x.shape[k] > 1)
        x = torch.maximum(x.amax(spread, keepdim=True), -x.amin(spread, keepdim=True)) if spread else x.abs()
        return self.per_slice(x, "amax")

    @functools.cached_property
    def live(self) -> torch.Tensor:
        """Whether each slice has a nonzero entry."""
        return self.per_slice((self.value != 0).to(torch.uint8), "amax") > 0

    @functools.cached_property
    def totals(self) -> torch.Tensor:
        """Each slice's sum of an integer ``value``."""
        return self.per_slice(self.value.long(), "sum")

    @functools.cached_property
    def _live_list(self) -> list[bool]:
        return self.live.tolist()

    @functools.cached_property
    def _peaks_list(self) -> list[float]:
        return self.peaks.tolist()

    def views(self) -> list["SliceView"]:
        return [SliceView(self, (i,)) for i in range(self.count)]

    def index_on(self, axes: tuple, shape: tuple) -> torch.Tensor | None:
        """Each entry's slice in a tensor of ``axes`` holding each of the slices' dims once at full size; else None."""
        if self.held:
            raise LimitRefusal(HELD)
        if any(axes.count(d) != 1 for d in self.dims):
            return None
        index = _coordinates(tuple(axes.index(d) for d in self.dims), tuple(shape))
        return index if index.numel() == self.count else None

    def aligned(self, other: "Slices") -> bool:
        return self.count == other.count and self.value.shape == other.value.shape and (
            self.index is other.index or torch.equal(self.index, other.index))


@functools.lru_cache(maxsize=64)
def _coordinates(dims: tuple, shape: tuple) -> torch.Tensor:
    """Row-major coordinates over the dims at positions ``dims`` of ``shape``, broadcasting to it (one tensor per
    layout, so views indexed alike are aligned by identity, `Slices.aligned`)."""
    index = torch.zeros((), dtype=torch.long)
    for k in dims:
        index = index * shape[k] + torch.arange(shape[k]).reshape([-1 if j == k else 1 for j in range(len(shape))])
    return index


class SliceView(torch.Tensor):
    """The entries of the slices ``ids`` of a `Slices` (zero elsewhere), never stored: ``any``, ``detach``, an integer
    ``sum``, a permutation of dims (`_permuted`), a gather (``index``) and a zero-preserving pointwise map of views of aligned slices
    (`_pointwise`) read the slices' structure; every other op runs on `dense`."""

    @staticmethod
    def __new__(cls, slices: Slices, ids: tuple):
        view = torch.Tensor._make_wrapper_subclass(cls, slices.value.shape, dtype=slices.value.dtype,
                                                   device=slices.value.device)
        view.slices, view.ids = slices, ids
        return view

    def member(self) -> torch.Tensor:
        """Whether each entry is in the view's slices, at the index's (broadcasting) shape."""
        index = self.slices.index
        if len(self.ids) == 1:
            return index == self.ids[0]
        mask = torch.zeros(self.slices.count, dtype=torch.bool)
        mask[list(self.ids)] = True
        return mask[index]

    def dense(self) -> torch.Tensor:
        """The entries as a tensor; for all ids the shared init itself (no copy: coefficients are never written in place)."""
        if len(self.ids) == self.slices.count:
            return self.slices.value
        return self.slices.value * self.member().to(self.dtype)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.detach.default:
            return args[0]
        if func._schema.is_mutable:         # would write into a temporary dense copy
            raise TypeError(f"{func} writes into a SliceView, which holds no storage")
        if func is torch.ops.aten.any.default:
            ids = args[0].ids
            live = args[0].slices.live
            return live[ids[0]] if len(ids) == 1 else live[list(ids)].any()
        if func is torch.ops.aten.sum.default and not (args[0].dtype.is_floating_point or args[0].dtype.is_complex):
            ids = args[0].ids
            totals = args[0].slices.totals
            return totals[ids[0]] if len(ids) == 1 else totals[list(ids)].sum()
        if func in PERMUTES:
            return _permuted(func, args[0], args[1:])
        if func is torch.ops.aten.index.Tensor and isinstance(args[0], SliceView):
            return _gathered(args[0], args[1])
        if torch.Tag.pointwise in func.tags:
            out = _pointwise(func, args, kwargs or {})
            if out is not None:
                return out
        if any(isinstance(x, SliceView) and x.slices.held for x in (*args, *(kwargs or {}).values())):
            raise LimitRefusal(HELD)
        return func(*tree_map(dense, args), **tree_map(dense, kwargs or {}))


PERMUTES = (torch.ops.aten.t.default, torch.ops.aten.transpose.int, torch.ops.aten.permute.default)


def _permuted(func, view: SliceView, dims: tuple) -> SliceView:
    """A permutation of a view's dims (`PERMUTES`): the view of its slices with value and index permuted alike (a full
    rank index; a 0-dim one broadcasts as it is), one per permutation and slices (`Slices.derived`)."""
    slices = view.slices
    key = (func, tuple(tuple(d) if isinstance(d, list) else d for d in dims))     # permute's dims come as a list
    if key not in slices.derived:
        index = slices.index if slices.index.ndim == 0 else func(slices.index, *dims)
        permuted = Slices(func(slices.value, *dims), index, slices.count, slices.dims)
        permuted.__dict__.update({k: v for k, v in slices.__dict__.items()
                                  if k in ("peaks", "live", "totals", "held", "_live_list", "_peaks_list")})
        slices.derived[key] = (permuted, [])
    return SliceView(slices.derived[key][0], view.ids)


def _gathered(view: SliceView, indices: list) -> SliceView:
    """A gather (``x[indices]``, a lookup's) of a view: the view of its slices' value and index gathered alike (each
    entry read keeps its slice), shared by the views gathered at the same index tensors (`Slices.gathered`)."""
    slices = view.slices
    held = slices.gathered
    if held is None or len(held[0]) != len(indices) or any(a is not b for a, b in zip(held[0], indices)):
        index = slices.index
        if index.ndim and any(i is not None and index.shape[k] != slices.value.shape[k] for k, i in enumerate(indices)):
            index = index.expand(slices.value.shape)        # a broadcast dim the gather reads
        gather = torch.ops.aten.index.Tensor
        index = gather(index, indices) if index.ndim else index
        slices.gathered = (tuple(indices), Slices(gather(slices.value, indices), index, slices.count, slices.dims))
    return SliceView(slices.gathered[1], view.ids)


def _pointwise(func, args, kwargs) -> SliceView | None:
    """A pointwise map of views of the same slices of aligned `Slices`, scalars and tensors broadcasting into them
    (a per-class scale), zero where the views are all zero: the view of the map of their whole values (computed once
    per map, operands and slices, `Slices.derived`); else None. A tensor carrying a tangent or grad raises."""
    leaves = list(args) + list(kwargs.values())
    views = [x for x in leaves if isinstance(x, SliceView)]
    if not views:
        return None
    first = views[0].slices
    if any(isinstance(x, torch.Tensor) and not isinstance(x, SliceView) and (x.requires_grad or is_functorch_wrapped_tensor(x))
           for x in leaves):        # keyed by entries alone: a tangent has no key, and a masked copy per slice is not made
        raise TypeError(f"{func} of a SliceView and a tensor carrying a tangent or grad: densify the view first (`dense`)")
    if any(x.ids != views[0].ids or not first.aligned(x.slices) for x in views) or any(
            isinstance(x, (list, tuple, dict)) or isinstance(x, torch.Tensor) and not isinstance(x, SliceView) and
            torch.broadcast_shapes(x.shape, first.value.shape) != first.value.shape for x in leaves):
        return None
    key = (func, tuple(kwargs)) + tuple(_leaf_key(x) for x in leaves)

    def call(of):
        values = [of(x) if isinstance(x, SliceView) else x for x in leaves]
        return func(*values[:len(args)], **dict(zip(kwargs, values[len(args):])))
    if first.held:
        raise LimitRefusal(HELD)
    found = first.derived.get(key)
    if found is None or any(ref() is None for ref in found[1]):     # a dead operand's id() may name another now
        first.derived = {k: v for k, v in first.derived.items() if all(ref() is not None for ref in v[1])}
        at_zero = call(lambda x: torch.zeros((), dtype=x.dtype))
        found = first.derived[key] = (
            None if not isinstance(at_zero, torch.Tensor) or bool(at_zero.any()) else
            Slices(call(lambda x: x.slices.value), first.index, first.count, first.dims),
            [weakref.ref(x.slices) for x in views if x.slices is not first])    # weak: no cycle
    return None if found[0] is None else SliceView(found[0], views[0].ids)


def _leaf_key(x) -> tuple:
    """An argument of a pointwise map as a cache key: a view by its slices, a scalar by type and repr (2, 2.0 and True,
    or 0.0 and -0.0, are equal but map differently), a tensor by its entries."""
    if isinstance(x, SliceView):
        return "view", id(x.slices)
    if isinstance(x, torch.Tensor):
        if x.dim():
            return "tensor", x.dtype, tuple(x.shape), x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return "tensor", x.dtype, repr(x.item())
    return type(x).__name__, repr(x)


def dense(c):
    return c.dense() if isinstance(c, SliceView) else c
