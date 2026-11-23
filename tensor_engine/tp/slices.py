"""Slices of one tensor along its fixed dims as views of one shared weight (`Series` parts, `Tape` splits)."""

from __future__ import annotations

import functools
import weakref

import torch
from torch.utils._pytree import tree_map


class Slices:
    """The slices of one tensor along its fixed dims ``dims`` (`program.LimitModel._slices`): ``value`` and each entry's
    slice (``index``, row-major over ``dims``, broadcasting to ``value``). Its parts are `SliceView`s sharing it."""

    def __init__(self, value: torch.Tensor, index: torch.Tensor, count: int, dims: tuple):
        self.value, self.index, self.count, self.dims = value, index, count, dims
        self.derived: dict = {}     # its pointwise maps (`_pointwise`): one weight each, per map and live array operand

    def per_slice(self, x: torch.Tensor, reduce: str) -> torch.Tensor:
        """``x`` (``value``'s shape) reduced per slice ("amax" or an integer "sum"), first along the dims ``index`` broadcasts."""
        assert self.index.ndim in (0, x.ndim)       # the index is full rank (`_coordinates`)
        spread = tuple(k for k, n in enumerate(self.index.shape) if n == 1 and x.shape[k] > 1)
        if spread:
            x = x.amax(spread, keepdim=True) if reduce == "amax" else x.sum(spread, keepdim=True)
        return x.new_zeros(self.count).scatter_reduce(0, self.index.expand(x.shape).reshape(-1), x.reshape(-1), reduce)

    @functools.cached_property
    def peaks(self) -> torch.Tensor:
        """Each slice's largest |entry| (`_peak`)."""
        return self.per_slice(self.value.abs(), "amax")

    @functools.cached_property
    def live(self) -> torch.Tensor:
        """Whether each slice has a nonzero entry."""
        return self.per_slice((self.value != 0).to(torch.uint8), "amax") > 0

    @functools.cached_property
    def totals(self) -> torch.Tensor:
        """Each slice's sum of an integer ``value``."""
        return self.per_slice(self.value.long(), "sum")

    def views(self) -> list["SliceView"]:
        return [SliceView(self, (i,)) for i in range(self.count)]

    def index_on(self, axes: tuple, shape: tuple) -> torch.Tensor | None:
        """Each entry's slice in a tensor of ``axes`` holding each of the slices' dims once at full size; else None."""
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
    ``sum`` and a zero-preserving pointwise map of views of aligned slices (`_pointwise`) read the slices' structure;
    every other op runs on `dense`."""

    @staticmethod
    def __new__(cls, slices: Slices, ids: tuple):
        view = torch.Tensor._make_wrapper_subclass(cls, slices.value.shape, dtype=slices.value.dtype,
                                                   device=slices.value.device)
        view.slices, view.ids = slices, ids
        return view

    def dense(self) -> torch.Tensor:
        """The entries as a tensor; for all ids the shared init itself (no copy; `series._owned` copies it)."""
        if len(self.ids) == self.slices.count:
            return self.slices.value
        index = self.slices.index
        if len(self.ids) == 1:
            mask = index == self.ids[0]
        else:
            mask = torch.zeros(self.slices.count, dtype=torch.bool)
            mask[list(self.ids)] = True
            mask = mask[index]
        return self.slices.value * mask.to(self.dtype)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.detach.default:
            return args[0]
        if func._schema.is_mutable:         # would write into a temporary dense copy
            raise TypeError(f"{func} writes into a SliceView, which holds no storage")
        if func is torch.ops.aten.any.default:
            return args[0].slices.live[list(args[0].ids)].any()
        if func is torch.ops.aten.sum.default and not (args[0].dtype.is_floating_point or args[0].dtype.is_complex):
            return args[0].slices.totals[list(args[0].ids)].sum()
        if torch.Tag.pointwise in func.tags:
            out = _pointwise(func, args, kwargs or {})
            if out is not None:
                return out
        return func(*tree_map(dense, args), **tree_map(dense, kwargs or {}))


def _pointwise(func, args, kwargs) -> SliceView | None:
    """A pointwise map of views of the same slices of aligned `Slices`, scalars and arrays broadcasting into their shape,
    zero where the views are all zero whatever the arrays hold there: the view of the map of their whole values
    (computed once per map, slices and live array, `Slices.derived`); else None."""
    leaves = list(args) + list(kwargs.values())
    views = [x for x in leaves if isinstance(x, SliceView)]
    if not views:
        return None
    first = views[0].slices
    shape = first.value.shape
    if any(x.ids != views[0].ids or not first.aligned(x.slices) for x in views) or any(
            isinstance(x, (list, tuple, dict)) or isinstance(x, torch.Tensor) and not isinstance(x, SliceView)
            and torch.broadcast_shapes(x.shape, shape) != shape for x in leaves):
        return None
    key = (func, tuple(kwargs)) + tuple(_leaf_key(x) for x in leaves)

    def call(of):
        values = [of(x) if isinstance(x, SliceView) else x for x in leaves]
        return func(*values[:len(args)], **dict(zip(kwargs, values[len(args):])))
    if key not in first.derived:
        at_zero = call(lambda x: torch.zeros((), dtype=x.dtype))
        derived = None if not isinstance(at_zero, torch.Tensor) or bool(at_zero.any()) else Slices(
            call(lambda x: x.slices.value), first.index, first.count, first.dims)
        # the key reads id()s: the other slices are held (not ``first``: no cycle), an array's entry dies with the array
        owner = weakref.ref(first)
        first.derived[key] = (derived, [x.slices for x in views if x.slices is not first], [
            weakref.ref(x, lambda _, key=key: _forget(owner, key)) for x in leaves
            if isinstance(x, torch.Tensor) and not isinstance(x, SliceView) and x.dim()])
    found = first.derived[key][0]
    return None if found is None else SliceView(found, views[0].ids)


def _forget(owner, key) -> None:
    """Drop ``key``'s map from its slices (``owner``, a weak reference) if they are still alive."""
    slices = owner()
    if slices is not None:
        slices.derived.pop(key, None)


def _leaf_key(x) -> tuple:
    """An argument of a pointwise map as a cache key: a view by its slices, an array by identity, a scalar by type and
    repr (2, 2.0 and True, or 0.0 and -0.0, are equal but map differently)."""
    if isinstance(x, SliceView):
        return "view", id(x.slices)
    if isinstance(x, torch.Tensor) and x.dim():
        return "array", id(x), x._version      # a write in place is another array
    if isinstance(x, torch.Tensor):
        return "tensor", x.dtype, repr(x.item())
    return type(x).__name__, repr(x)


def dense(c):
    return c.dense() if isinstance(c, SliceView) else c
