"""Concrete soundness oracle: a fact a primitive declares about an op, probed on the op's own `run`.

A `Site` is one executed op of a `GraphModel`. A check runs it on perturbed float64 inputs and returns the refutations
it found (empty: not refuted, which is no proof), None where the op declares nothing it probes, or `Skipped` where it
declares something the probe cannot reach. Gradient facts are probed on autograd of `run`, the executed backward.
"""
from __future__ import annotations

import contextlib
import itertools
import math
from fractions import Fraction
from dataclasses import dataclass, replace
from typing import NamedTuple
from unittest import mock

import numpy as np
import torch

from . import kinks, rule_memo
from .counts import position_axes
from .errors import DerivationError
from .exponents import ONE
from .graph import Dim
from .lipschitz import feature_axes, feature_entries
from .physical_layout import holds_features
from .primitives import of
from .primitives.base import (HELD, HOLDS, KEPT, NONNEGATIVE, PARAM, RELEASED, backward_cuts, entry_ceiling,
                              entry_floor, kept_inputs, laid_out_pairwise, visible_keys)
from .uniform_value import DTYPES, Uniform
from .checks import Guarded, guard

# float64 identities hold to rounding: an entry may differ by TOL of its own size, floored at FLOOR of the largest
# entry (rounding of a sum is relative to its terms, which a cancelling entry is below); calibrated in the tests
TOL, FLOOR = 1e-9, 1e-3
EPS_TOL = 1e-6      # unit L2 "up to an epsilon": eps / |x|^2 below it at the corpus' 1e-12 eps and O(1) entries
DRAWS = 3           # random draws per check (positions, entries, directions)


class Skipped(NamedTuple):
    """A declared fact the probe cannot reach at this site, and why."""
    why: str


@dataclass
class Site:
    """One executed op: ``model`` (a `GraphModel`), the op at ``layer``, its recorded inputs ``xs`` and used parameter
    ``w`` (float64, detached), the sequence length its model ran at (None: no input on the sequence) and the kinds
    the inputs' producers prove of their varying entries (`Known.kind`; None: a graph input's)."""
    model: object
    op: object
    layer: int
    xs: tuple
    w: object
    seq: int | None = None
    kinds: tuple = ()

    def ctx(self, dtype=None):
        """The op's execution context, at ``dtype`` (default: the model's)."""
        model, layer = self.model, self.layer
        if dtype is None:
            return replace(model.ctx, buffer=lambda name: model.fixed_buffer(name, layer))
        return replace(model.ctx, dtype=dtype, buffer=lambda name: model.fixed_buffer(name, layer).to(dtype))

    def run(self, xs=None, w=..., seed: int = 0, dtype=None):
        """The op's output on ``xs`` and ``w`` (default: the recorded ones), its randomness drawn from ``seed``, at
        ``dtype`` (default: the model's)."""
        xs = self.xs if xs is None else xs
        w = self.w if w is ... else w
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return of(self.op).run(self.op, list(xs), w, self.ctx(dtype))

    @property
    def free(self) -> list[int]:
        """The inputs a check may perturb: the floating ones (ids are not)."""
        return [i for i, x in enumerate(self.xs) if x.is_floating_point()]

    def slot(self, s):
        return self.w if s == PARAM else self.xs[s]

    def with_slot(self, s, value):
        """(xs, w) with slot ``s`` replaced."""
        if s == PARAM:
            return self.xs, value
        return tuple(value if i == s else x for i, x in enumerate(self.xs)), self.w


def sites(model, tape) -> list[Site]:
    """A `Site` per execution recorded on a `GraphModel` ``tape``: every op at every layer it runs at (the sequence
    read off an input executed with its (batch, sequence) lead, not one executed without its positions)."""
    seq = next((x.shape[1] for op, _, xs, _ in tape for t, x in zip(op.inputs, xs) if t.producer is None
                and tuple((t.physical_layout or ())[:2]) == ("batch", model.graph.counts.seq)
                and len(t.physical_layout) == x.dim()), None)
    from .liveness import forward_constants
    steps, _ = forward_constants(model, tape)
    return [Site(model, op, layer, tuple(x.detach() for x in xs),
                 None if op.param is None else model.used_parameter(op, layer).detach(), seq, step.kinds)
            for (op, layer, xs, _), step in zip(tape, steps)]


# ----- comparisons ---------------------------------------------------------------------------------------------------
def scale_of(*values) -> float:
    finite = [v[torch.isfinite(v)].abs().max().item() for v in values if torch.isfinite(v).any()]
    return max(finite, default=0.0) or 1.0


def moved(a, b, tol: float = TOL):
    """Where ``a`` and ``b`` differ beyond rounding, entry by entry (equal infinities agree; NaN differs)."""
    size = torch.maximum(a.abs(), b.abs()).nan_to_num(0.0, 0.0, 0.0).clamp(min=FLOOR * scale_of(a, b))
    return ~((a == b) | ((a - b).abs() <= tol * size))


def same(a, b, tol: float = TOL) -> bool:
    return a.shape == b.shape and not moved(a, b, tol).any()


def noise_like(x, generator=None):
    """A random direction of ``x``'s scale (unit where ``x`` is zero)."""
    finite = x[torch.isfinite(x)]
    rms = finite.pow(2).mean().sqrt().item() if finite.numel() else 0.0
    return torch.randn(x.shape, dtype=x.dtype, generator=generator) * (rms or 1.0)


def other_point(site: Site, generator) -> tuple:
    """The recorded inputs moved by a random direction of their scale (ids kept)."""
    return tuple(x + noise_like(x, generator) if x.is_floating_point() else x for x in site.xs)


def feature_axis(t, x, k: int) -> int:
    """The executed axis of feature dim ``k`` of tensor ``t`` whose value is ``x``."""
    return x.dim() + feature_axes(t)[k]


def lead(t, x) -> int | None:
    """The number of leading non-feature axes (batch, positions), None where a feature axis precedes one."""
    features = {x.dim() + a for a in feature_entries(t)}
    count = x.dim() - len(features)
    return count if features == set(range(count, x.dim())) else None


def positions(t, x) -> int | None:
    """The number of position axes (batch included): a recorded layout's lead, else `GraphModel`'s (batch, sequence),
    the axes after them (keys, a depth stack's entries) not positions."""
    count = lead(t, x)
    return count if t.physical_layout is not None or count is None else min(count, 2)


def position_axis(t, x) -> int | None:
    """The executed axis `check_extents` compares with ``t``'s extent (0: none past the batch): a layout's (one axis per
    executed one) one count expression besides its features, else 1 after the batch, else a channels-first layout's
    recorded entry (`index_maps.recorded_index`); None: neither."""
    from .index_maps import recorded_index
    layout = t.physical_layout
    if layout is not None and layout[0] != "batch":
        return None
    if layout is not None and len(layout) == x.dim() and len(counted := [
            a for a, entry in enumerate(layout) if isinstance(entry, tuple) and not holds_features(entry)]) == 1:
        return counted[0]       # past a singleton axis (``x[:, None]``) too
    count = positions(t, x)
    if count is not None:
        return 1 if count >= 2 else 0
    return recorded_index(t) if layout is not None and len(layout) == x.dim() else None


def grid_axes(t, x) -> tuple[int, ...] | None:
    """The executed axes of ``t``'s positions past the batch, read as one row-major axis: 1 after the batch, else a
    layout's (one axis per executed one, the batch first) `counts.position_axes`; None: neither, or a pairwise layout
    (`_key_reads` probes it)."""
    if positions(t, x) == 2:
        return (1,)
    layout = t.physical_layout
    if layout is None or laid_out_pairwise(t) or len(layout) != x.dim() or layout[0] != "batch":
        return None
    return position_axes(layout) or None


def flat(x, axes: tuple[int, ...]):
    """``x`` with its ``axes`` moved after the batch and flattened into axis 1, in order."""
    return x.movedim(axes, tuple(range(1, len(axes) + 1))).flatten(1, len(axes))


def prefix(site: Site, out) -> int | None:
    """The leading (example, position) axes the op's floating inputs and output share: the shortest lead."""
    leads = [lead(site.op.output, out)] + [lead(site.op.inputs[i], site.xs[i]) for i in site.free]
    return None if None in leads else min(leads)


def refute(site: Site, fact: str, detail: str) -> str:
    return f"{fact}: {site.op.kind} {site.op.output.name!r}: {detail}"


# ----- index structure -----------------------------------------------------------------------------------------------
@guard(Guarded.COEFFICIENT)
def check_elementwise(site: Site):
    """`Primitive.elementwise`: moving one input entry moves only the output entries it broadcasts to."""
    if not of(site.op).elementwise(site.op):
        return None
    out, found, g = site.run(), [], torch.Generator().manual_seed(1)
    for i in site.free:
        x = site.xs[i]
        if not _broadcasts(x.shape, out.shape):
            found.append(refute(site, "elementwise", f"input {i} {tuple(x.shape)} does not broadcast to "
                                                     f"{tuple(out.shape)}"))
            continue
        for _ in range(DRAWS):
            k = int(torch.randint(x.numel(), (1,), generator=g))
            hit = torch.zeros(x.numel(), dtype=torch.bool)
            hit[k] = True
            bumped = x.flatten().clone()
            bumped[k] += 1.0 + abs(bumped[k].item())
            xs, w = site.with_slot(i, bumped.reshape(x.shape))
            stray = moved(site.run(xs, w), out) & ~hit.reshape(x.shape).expand(out.shape)
            if stray.any():
                found.append(refute(site, "elementwise", f"input {i} entry {k} moves {int(stray.sum())} output "
                                                         "entries elsewhere"))
    return found


def _broadcasts(shape, target) -> bool:
    return len(shape) <= len(target) and all(n in (1, m) for n, m in zip(shape[::-1], target[::-1]))


def _positions(shape: tuple) -> list[tuple]:
    return list(itertools.product(*(range(n) for n in shape)))


def _at(x, p: int, position: tuple):
    """The entries of ``x`` at ``position`` of its first ``p`` axes (a broadcast axis at 0)."""
    return tuple(min(q, n - 1) for q, n in zip(position, x.shape[:p]))


def _moved_positions(a, b, p: int) -> set[tuple]:
    m = moved(a, b)
    return {tuple(ix[:p]) for ix in m.nonzero().tolist()}


def _hit(grad, position_axis: int):
    """The positions (on ``position_axis``) where a gradient is nonzero."""
    other = tuple(a for a in range(grad.dim()) if a != position_axis)
    return set((grad != 0).any(dim=other).nonzero().flatten().tolist()) if other else set()


def _within(index: int, extent: int, read) -> bool:
    """Whether executed position ``index`` of ``extent`` is one of the anchored positions ``read`` (None: every one)."""
    return read is None or index in read or index - extent in read


def _supported_key_rows(x, m):
    """Queries satisfying the map's key-support premise on all batch and feature slices; None if unconditional."""
    if m.key_support is None:
        return None
    if x.ndim < 3:
        return set()
    visible = x.isfinite()
    if m.keys == "prefix":
        allowed = torch.arange(x.shape[2], device=x.device) <= torch.arange(x.shape[1], device=x.device)[:, None]
        visible = visible & allowed.reshape(1, *allowed.shape, *([1] * (x.ndim - 3)))
    supported = (visible.sum(2) >= m.key_support[0]).movedim(1, 0).flatten(1).all(1)
    return set(supported.nonzero().flatten().tolist())


def _strict(op) -> bool:
    """Whether single entries and every coordinate of a read are probed: no pointwise dead region
    (`Primitive.scalar_function`) and no dropout (its dropped entries read none)."""
    from .assumptions import DROPOUT_EVAL_SUPPORT
    return of(op).scalar_function(op) is None and not any(
        DROPOUT_EVAL_SUPPORT in m.assumes for m in of(op).index_map(op).inputs)


def _queries(op, out, out_axes) -> list[tuple]:
    """The cotangents `check_index_map` probes, each (position, feature parts, key coordinate, batch row): first, last or
    every position; the halves of the last feature dim, and where `_strict` single coordinates and joint ones with the
    dim before it; the first and last key or slot; the first and last batch row."""
    dims, lead_count = op.output.dims, lead(op.output, out)
    once = [d for d in dims if dims.count(d) == 1]
    last = dims[-1] if dims and dims[-1] in once and out.shape[-1] >= 2 and lead_count is not None else None
    size = out.shape[-1] if last is not None else 0

    def at(dim, lo, hi):
        return (dim, ((Fraction(lo), Fraction(hi)),))
    parts = [(at(last, lo, lo + Fraction(1, 2)),) for lo in (0, Fraction(1, 2))] if last else []
    entries = _strict(op)
    if entries and last:
        parts += [(at(last, Fraction(j, size), Fraction(j + 1, size)),) for j in sorted({0, size - 1})]
        before = dims[-2] if len(dims) > 1 and dims[-2] in once and out.shape[-2] >= 2 else None
        if before is not None:
            parts += [(at(before, Fraction(j, out.shape[-2]), Fraction(j + 1, out.shape[-2])),
                       at(last, Fraction(i, size), Fraction(i + 1, size))) for j in (0, out.shape[-2] - 1)
                      for i in (0, size - 1)]
    maps = of(op).index_map(op)
    joined = any(m.keys == "part" for m in maps.inputs) or (
        all(m.keys in ("identity", "prefix") for m in maps.inputs) and laid_out_pairwise(op.output))
    keys = sorted({0, out.shape[2] - 1}) if entries and joined and out_axes == (1,) and (lead_count or 0) > 2 else []
    rows = sorted({0, out.shape[0] - 1}) if entries and maps.mask is None and out.shape[0] > 1 and all(
        m.keys in ("identity", "part") for m in maps.inputs) else []
    positions = (None,) if not out_axes else (0, -1, None)
    return ([(k, None, None, None) for k in positions]
            + [(k, part, None, None) for k in positions[:2] for part in parts]
            + [(k, None, j, None) for k in positions[:2] for j in keys]
            + [(k, None, None, r) for k in positions[:2] for r in rows])


def _cotangent(y, out_axes, k, g):
    """A random cotangent of ``y`` at position ``k`` of its ``out_axes`` read as one (None: every one, and the one an
    output without position axes has)."""
    if not out_axes:
        return torch.randn(y.shape, dtype=y.dtype, generator=g)
    read_at = torch.zeros_like(flat(y, out_axes))
    at = slice(None) if k is None else k
    read_at[:, at] = torch.randn(read_at[:, at].shape, dtype=y.dtype, generator=g)
    return read_at.unflatten(1, [y.shape[a] for a in out_axes]).movedim(
        tuple(range(1, len(out_axes) + 1)), out_axes).contiguous()


@rule_memo.scope()
@guard(Guarded.COEFFICIENT)
def check_index_map(site: Site):
    """`Primitive.index_map` (`index_maps.pulled`): with the loss reading one output position (its first or last in
    row-major order over `grid_axes`; either half or one coordinate of its last feature dim there; one coordinate of the
    other lead axes) or every one, the executed backward (autograd of `run`, at finite inputs except detached controls,
    whose masks govern selection) reaches inputs only at positions the pulled read ``may`` hold, at every one it
    ``must`` (every one but its ``missing``, where it reads every one), and only within the feature parts it reads; a
    read that is not ``every`` is reached at some entry of them, an ``every`` one at each coordinate of them at each
    such position. All-key and causal relations are also probed, one output key at a time when keys are kept."""
    from . import core
    from .index_maps import Reads, exactly, pulled
    if not core.available():        # without the core every read is TOP: nothing to refute
        return None
    op, out = site.op, site.run()
    g = torch.Generator().manual_seed(23)
    w = None if site.w is None else site.w + noise_like(site.w, g)     # a zero-initialised matrix reaches nothing
    out_axes = grid_axes(op.output, out)
    if out_axes is None and lead(op.output, out) == 1:
        out_axes = ()       # an output with a batch and features only: one position
    if out_axes is None:
        return _key_reads(site, w, g, out) or None
    found, through = [], False
    cut, _ = backward_cuts(op)
    # A detached row map can depend on the actual mask (a single visible class).
    fixed = [stop or m.detached for stop, m in zip(cut, of(op).index_map(op).inputs)]
    for k, half, key, row in _queries(op, out, out_axes):
        read = exactly(None if k is None else frozenset({k}))
        query = read if half is None else Reads(read.must, read.may, True, half)
        expected = pulled(site.model.graph, op, query, whole_row=True)
        with torch.enable_grad():
            xs = tuple((x.clone() if stopped else torch.where(x.isfinite(), x, noise_like(x, g))).requires_grad_()
                       if x.is_floating_point() else x.clone() for x, stopped in zip(site.xs, fixed))
            y = site.run(xs, w)
            cotangent, where = _cotangent(y, out_axes, k, g), "every" if k is None else k
            for dim, ((lo, hi),) in half or ():     # each dim read in that part only (an odd middle in neither)
                axis = lead(op.output, y) + op.output.dims.index(dim)
                size = y.shape[axis]
                inside = torch.zeros(size, dtype=torch.bool)
                inside[[j for j in range(size) if lo * size <= j and (j + 1) <= hi * size]] = True
                cotangent = cotangent.movedim(axis, 0)
                cotangent[~inside] = 0
                cotangent = cotangent.movedim(0, axis)
            if key is not None:         # one coordinate of the first axis after the positions (a key, a stack's slot)
                kept = torch.zeros(y.shape[2], dtype=torch.bool)
                kept[key] = True
                cotangent = cotangent.movedim(2, 0)
                cotangent[~kept] = 0
                cotangent = cotangent.movedim(0, 2)
                where = f"{where} key {key}"
            if row is not None:         # one batch row
                cotangent[torch.arange(y.shape[0]) != row] = 0
                where = f"{where} row {row}"
            floating = [i for i, x in enumerate(xs) if x.requires_grad]
            grads = (torch.autograd.grad(y, [xs[i] for i in floating], cotangent, allow_unused=True)
                     if y.requires_grad else [None] * len(floating))       # a detached output reaches none
        for i, grad in zip(floating, grads):
            read, x = expected[i], site.xs[i]
            if (axes := grid_axes(op.inputs[i], x)) is None:
                continue
            m = of(op).index_map(op).inputs[i]
            # a masked entry reads nothing: a key probe of a mask or a causal row checks only what may be reached
            lower = key is None or not (of(op).index_map(op).mask is not None or any(
                n.keys == "prefix" for n in of(op).index_map(op).inputs))
            if m.through:     # its read is the graph's, not this op's run
                through = True
                continue
            hit = set() if grad is None else _hit(flat(grad, axes), 1)
            extent = flat(x, axes).shape[1]
            if read.unread:
                if hit:
                    found.append(refute(site, "index_map", f"input {i}, read at none, reached at {sorted(hit)}"))
                continue
            if any(not _within(j, extent, read.may) for j in hit):
                found.append(refute(site, "index_map", f"output position {where} reaches input {i} at {sorted(hit)}, "
                                                       f"outside {read.may}"))
            supported = _supported_key_rows(x, m)
            rows = range(extent) if supported is None else sorted(supported)
            if read.must is None:
                missed = [j for j in rows if j not in hit and not _within(j, extent, read.missing)]
            else:
                missed = [k for k in sorted(read.must)
                          if (supported is None or any(_within(j, extent, {k}) for j in supported))
                          and not any(_within(j, extent, {k}) for j in hit)]
            if missed and lower:
                found.append(refute(site, "index_map", f"output position {where} misses input {i} at {missed}"))
            # A `some` witness has no pinned row, unlike the individually required rows above.
            must = supported is None or all(j in supported for j in range(extent) if _within(j, extent, read.may))
            if lower and must and read.some and not hit:
                found.append(refute(site, "index_map", f"output position {where} reaches no position of input {i}"))
            features = lead(op.inputs[i], x)
            listed = dict(read.features)
            dims = [d for d in op.inputs[i].dims if op.inputs[i].dims.count(d) == 1 and (d in listed or read.every)]
            for dim in dims if features is not None else ():
                parts = listed.get(dim, ((Fraction(0), Fraction(1)),))
                axis = features + op.inputs[i].dims.index(dim)
                size = x.shape[axis]
                inside = [j for j in range(size) if any(lo * size <= j and (j + 1) <= hi * size for lo, hi in parts)]
                outside = sorted(set(range(size)) - set(inside))
                if grad is not None and outside and (grad.index_select(axis, torch.tensor(outside)) != 0).any():
                    found.append(refute(site, "index_map", f"input {i} reached outside parts {parts} of {dim.name}"))
                if not (lower and must and read.some and inside):
                    continue
                at_axis = grad.index_select(axis, torch.tensor(inside)) if grad is not None else None
                if at_axis is None or not (at_axis != 0).any():
                    found.append(refute(site, "index_map", f"input {i} not reached in its parts {parts} of {dim.name}"))
                elif read.every and _strict(op):
                    required = [j for j in rows if not _within(j, extent, read.missing)] if read.must is None else [
                        q % extent for q in read.must if -extent <= q < extent]
                    gaps = [(q, j) for q in required for j in inside if not _reaches(grad, axes, q, {axis: j})]
                    if gaps:
                        found.append(refute(site, "index_map", f"input {i}, read at every point, not reached at "
                                                               f"(position, {dim.name} coordinate) {gaps[:4]}"))
            if read.every and _strict(op) and must and read.some and features is not None and grad is not None:
                found += _joint_gaps(site, i, grad, axes, read, features, rows, extent)
    found += _key_reads(site, w, g, out) + _covers(site, w, g)
    if through and not found:
        return Skipped("an input read through other ops of the graph (`Map.through`), not this op's run")
    return found


def _hidden(t, value) -> list[int]:
    """The axes the transfer's points leave out: the batch and, past the positions, the keys or slots."""
    count = lead(t, value)
    return [0, 2] if count is not None and count > 2 else [0]


def _covers(site: Site, w, g) -> list[str]:
    """`Map.covers`, point by point (the batch and key axes are hidden coordinates): each input point lies in some
    output point every hidden coordinate's entry at which reads it."""
    op, found = site.op, []
    for i, m in enumerate(of(op).index_map(op).inputs):
        if not m.covers or i not in site.free:
            continue
        x = torch.where(site.xs[i].isfinite(), site.xs[i], noise_like(site.xs[i], g))

        def run(v, i=i):
            return site.run(tuple(v if j == i else t for j, t in enumerate(site.xs)), w)
        y, support = run(x), torch.func.jacrev(run)(x) != 0           # (output axes, input axes)
        hy, hx = _hidden(op.output, y), _hidden(op.inputs[i], x)
        support = support.any(dim=tuple(y.dim() + a for a in hx))        # an input point: some hidden coordinate reads
        support = support.movedim(hy, list(range(len(hy)))).flatten(0, len(hy) - 1).all(0)    # every output hidden one
        reached = support.flatten(0, y.dim() - len(hy) - 1).any(0) if y.dim() > len(hy) else support
        if not reached.all():
            found.append(refute(site, "index_map", f"input {i} declared covered: {int((~reached).sum())} points are "
                                                   "in no output point every hidden coordinate's entry of which "
                                                   "reads them"))
    return found


def _reaches(grad, axes: tuple[int, ...], position: int, coordinates: dict[int, int]) -> bool:
    """Whether ``grad`` is nonzero at ``position`` (of its ``axes`` read as one, `flat`) and, on each feature axis of
    ``coordinates``, at its coordinate."""
    at = flat(grad, axes)[:, position]
    others = [a for a in range(1, grad.dim()) if a not in axes]
    for axis in sorted(coordinates, key=others.index, reverse=True):
        at = at.select(1 + others.index(axis), coordinates[axis])
    return bool((at != 0).any())


def _joint_gaps(site: Site, i: int, grad, axes, read, features: int, rows, extent: int) -> list[str]:
    """An every read's input coordinates of two neighbouring feature dims, jointly: a read of the diagonal only is no
    read of the box."""
    op, listed, found = site.op, dict(read.features), []
    dims = [d for d in op.inputs[i].dims if op.inputs[i].dims.count(d) == 1]
    required = [j for j in rows if not _within(j, extent, read.missing)] if read.must is None else [
        q % extent for q in read.must if -extent <= q < extent]

    def inside(dim):
        axis = features + op.inputs[i].dims.index(dim)
        size = site.xs[i].shape[axis]
        parts = listed.get(dim, ((Fraction(0), Fraction(1)),))
        return axis, [j for j in range(size) if any(lo * size <= j and (j + 1) <= hi * size for lo, hi in parts)]
    for d1, d2 in zip(dims, dims[1:]):
        (a1, in1), (a2, in2) = inside(d1), inside(d2)
        gaps = [(q, j1, j2) for q in required for j1 in in1 for j2 in in2
                if not _reaches(grad, axes, q, {a1: j1, a2: j2})]
        if gaps:
            found.append(refute(site, "index_map", f"input {i}, read at every point, not reached jointly at (position, "
                                                   f"{d1.name}, {d2.name} coordinates) {gaps[:4]}"))
    return found


def _key_reads(site: Site, w, g, out) -> list[str]:
    """Probe key support at the first live and last queries; require lower bounds only under their premises."""
    op, found = site.op, []
    pairwise = lead(op.output, out) == 3 and laid_out_pairwise(op.output)
    for i, m in enumerate(of(op).index_map(op).inputs):
        x = site.xs[i]
        if m.keys not in ("all", "prefix") or i not in site.free or lead(op.inputs[i], x) != 3:
            continue
        end = min(x.shape[1], out.shape[1])
        if m.lag >= end or not out.numel():
            continue
        supported = _supported_key_rows(x, m)
        for q in sorted({m.lag, end - 1}):
            must = not m.detached and not m.unsure and (supported is None or q in supported)
            expected = set(range(x.shape[2] if m.keys == "all" else min(q + 1, x.shape[2])))
            # Causal outputs beyond the prefix are constants, not reads.
            probes = [(q,)]
            if pairwise:
                last = out.shape[2] - 1 if m.keys == "all" else min(q, out.shape[2] - 1)
                probes = [(q, k) for k in sorted({0, last})]
            with torch.enable_grad():
                xs = tuple(torch.where(t.isfinite(), t, noise_like(t, g)).requires_grad_() if j == i else t
                           for j, t in enumerate(site.xs))
                y = site.run(xs, w)
                for j, at in enumerate(probes):
                    cotangent = torch.zeros_like(y)
                    selected = cotangent[(slice(None), *at)]
                    selected.copy_(torch.randn(selected.shape, dtype=y.dtype, generator=g))
                    grad = (torch.autograd.grad(y, xs[i], cotangent, allow_unused=True,
                                                retain_graph=j < len(probes) - 1)[0] if y.requires_grad else None)
                    reached = set() if grad is None else _hit(grad[:, q].unsqueeze(1), 2)
                    if not reached <= expected or must and reached != expected:
                        where = f"query {q}, output key {at[1]}" if pairwise else f"query {q}"
                        found.append(refute(site, "index_map", f"{where} of input {i} reaches keys {sorted(reached)[:6]}, "
                                                               f"declared {m.keys} ({sorted(expected)[:6]})"))
    return found


def _evaluable(expr, graph, ctx) -> bool:
    """Whether a count expression has a value at ``ctx``: its leaves numbers, dims, the sequence or recorded axes."""
    from .exponents import is_mono
    if isinstance(expr, (int, Dim)):
        return True
    if is_mono(expr):
        return expr == graph.counts.seq and ctx.seq_len is not None
    if isinstance(expr, tuple) and expr[0] == "input":
        return expr[1:] in ctx.position_extents
    return isinstance(expr, tuple) and all(arg is None or _evaluable(arg, graph, ctx) for arg in expr[1:])


@guard(Guarded.EXTENT)
def unchecked_extent(site: Site, t, x) -> str | None:
    """Why `check_extents` cannot compare tensor ``t``'s (executed ``x``) derived extent at ``site``; None: it can."""
    from .index_maps import FREE, extents
    axis = extents(site.model.graph)[t].axis
    if axis is None:
        return "not derived"
    if position_axis(t, x) is None:
        return "a feature axis or no batch axis leads"
    if axis is not FREE and not _evaluable(axis, site.model.graph, replace(site.model.ctx, seq_len=site.seq)):
        return "no executed value at this shape"
    return None


def extent_tensors(site: Site, out) -> list:
    """The (tensor, executed value) pairs whose extents `check_extents` compares at ``site`` (output ``out``): the
    output and the free inputs, those `unchecked_extent` names aside."""
    pairs = [(site.op.output, out)] + [(site.op.inputs[i], site.xs[i]) for i in site.free]
    return [(t, x) for t, x in pairs if unchecked_extent(site, t, x) is None]


@guard(Guarded.EXTENT)
def check_extents(site: Site):
    """The extents `index_maps.extents` derives from `Primitive.index_map`: each tensor's position axis (`count_value`
    at the site's executed sizes) is its executed one (`position_axis`), `FREE` none (tensors `unchecked_extent` names
    aside); and the position structure it states (`index_maps.position_map`): ``rows`` (the output at a position reads
    the inputs at that position only), ``keeps`` / ``of`` (the output has every input's / input ``of``'s positions: each
    of their lead axes, none dropped), ``gathers`` (each output position is a fixed map of one input's value at one
    position)."""
    from .exponents import is_mono
    from .graph import count_value
    from .index_maps import FREE, extents, position_map
    op, out, graph = site.op, site.run(), site.model.graph
    found = []
    spans, ctx = extents(graph), replace(site.model.ctx, seq_len=site.seq)

    def leaf(expr):
        return ctx.position_count(None if is_mono(expr) else expr)     # a Mono: the sequence
    for t, x in extent_tensors(site, out):
        axis = spans[t].axis
        expected = 0 if axis is FREE else count_value(axis, leaf)
        executed = x.shape[k] if (k := position_axis(t, x)) else 0
        if expected != executed:
            found.append(refute(site, "extents", f"{t.name}'s position axis is {executed}, derived {axis!r} = "
                                                 f"{expected}"))
    pm = position_map(op)
    p, out_positions = prefix(site, out), positions(op.output, out)
    if found or not (pm.rows is not None or pm.keeps or pm.gathers or pm.of is not None):
        return found
    if p is None or out_positions is None:
        return Skipped("a feature axis precedes a position axis")
    if any((op.inputs[i].physical_layout or ("batch",))[0] != "batch" for i in site.free):
        return Skipped("an input without a batch axis broadcasts over it")
    ours = _held_positions(op.output, out)
    for i in site.free:
        theirs = _held_positions(op.inputs[i], site.xs[i])
        claimed = pm.keeps or pm.rows is not None or pm.of == i
        if claimed and (len(theirs) > len(ours) or any(n not in (1, m) for n, m in zip(theirs, ours))):
            fact = "rows" if pm.rows is not None else "keeps" if pm.keeps else "of"
            found.append(refute(site, "extents", f"{fact}: input {i} positions {theirs}, output's {ours}"))
    if found:
        return found
    if pm.rows is not None:
        g = torch.Generator().manual_seed(2)
        grid = _positions(tuple(out.shape[:p]))
        for i in site.free:
            for _ in range(DRAWS):
                position = grid[int(torch.randint(len(grid), (1,), generator=g))]
                x = site.xs[i].clone()
                where = _at(x, p, position)
                x[where] = x[where] + noise_like(x[where], g) + 1.0
                xs, w = site.with_slot(i, x)
                stray = {q for q in _moved_positions(site.run(xs, w), out, p)
                         if any(a != b and n != 1 for a, b, n in zip(q, position, site.xs[i].shape))}
                if stray:
                    found.append(refute(site, "extents", f"rows: input {i} at {position} moves the output at "
                                                         f"{sorted(stray)[:3]}"))
    if pm.gathers:
        sources: dict[tuple, set] = {}
        for i in site.free:
            x = site.xs[i]
            for position in _positions(tuple(x.shape[:p])):
                bumped = x.clone()
                bumped[position] = bumped[position] + 1.0 + bumped[position].abs()
                xs, w = site.with_slot(i, bumped)
                for q in _moved_positions(site.run(xs, w), out, p):
                    sources.setdefault(q, set()).add((i, position))
        many = {q: s for q, s in sources.items() if len(s) > 1}
        if many:
            q, s = next(iter(many.items()))
            found.append(refute(site, "extents", f"gathers: output position {q} reads {len(s)} input positions "
                                                 f"(e.g. {sorted(s)[:3]})"))
    return found


def _held_positions(t, x) -> tuple:
    """``x``'s lead extents (`positions`) without the axes ``t``'s layout (one entry per executed one) fixes at 1:
    an inserted axis (``x[:, None]``'s), but also any position the trace saw at 1 without a lineage, unchecked."""
    layout = t.physical_layout
    unit = {a for a, entry in enumerate(layout) if a and entry == 1} if layout and len(layout) == x.dim() else set()
    return tuple(n for a, n in enumerate(x.shape[:positions(t, x)]) if a not in unit)


@guard(Guarded.COEFFICIENT)
def check_local_along(site: Site):
    """`Primitive.local_along` True: an input entry at coordinate c of a dim moves only output entries at c (`DRAWS`
    random entries), and one at the first position reaches a fixed window of positions: never every one of a position
    axis it does not broadcast over, of more than two."""
    prim, op, out, found = of(site.op), site.op, site.run(), []
    g, checked, p = torch.Generator().manual_seed(3), False, positions(site.op.output, out)
    for i in site.free:
        for dim in dict.fromkeys(op.output.dims):
            ins, outs = op.inputs[i].dims, op.output.dims
            if dim not in ins or prim.local_along(op, dim, i) is not True:
                continue
            if ins.count(dim) != 1 or outs.count(dim) != 1:
                return Skipped(f"{dim.name} names several axes")
            checked = True
            x = site.xs[i]
            a_in, a_out = feature_axis(op.inputs[i], x, ins.index(dim)), feature_axis(op.output, out, outs.index(dim))
            kept = [a for a in range(min(p or 0, positions(op.inputs[i], x) or 0)) if x.shape[a] > 1]
            draws = [np.unravel_index(int(torch.randint(x.numel(), (1,), generator=g)), tuple(x.shape))
                     for _ in range(DRAWS + 1)]
            first = tuple(0 if a in kept else int(n) for a, n in enumerate(draws.pop()))
            for index in [tuple(map(int, d)) for d in draws] + [first]:
                bumped = x.clone()
                bumped[index] += 1.0 + abs(bumped[index].item())
                hit = moved(site.run(*site.with_slot(i, bumped)), out).nonzero()
                coords = hit[:, a_out]
                if (coords != index[a_in]).any():
                    found.append(refute(site, "local_along", f"input {i} at {dim.name}={index[a_in]} moves output "
                                                             f"{dim.name}={sorted(set(coords.tolist()))[:4]}"))
                every = [a for a in kept if out.shape[a] > 2 and len(set(hit[:, a].tolist())) == out.shape[a]]
                if index == first and every:
                    found.append(refute(site, "local_along", f"input {i} at position {index[:p]} moves every "
                                                             f"position of output axis {every[0]}"))
    return found if checked else None


@guard(Guarded.COEFFICIENT)
def check_copy_axes(site: Site):
    """`Primitive.copy_axes`: the output is one slice repeated along each declared axis; and (the default's claim) along
    no other feature axis at a moved point (inputs and parameter moved, so no input copy carries through)."""
    op, out = site.op, site.run()
    declared = set(of(op).copy_axes(op, repeated=True))
    found = [refute(site, "copy_axes", f"output axis {k} ({op.output.dims[k].name}) varies")
             for k in of(op).copy_axes(op)
             if not same(out, out.narrow(feature_axis(op.output, out, k), 0, 1).expand_as(out))]
    w = None if site.w is None else site.w + noise_like(site.w, torch.Generator().manual_seed(19))
    moved_out = site.run(other_point(site, torch.Generator().manual_seed(19)), w)
    if same(moved_out, moved_out.flatten()[:1].expand_as(moved_out).reshape(moved_out.shape)):
        return found or None                                   # a constant output: `forward_value`'s, not a copy
    for k, d in enumerate(op.output.dims):
        a = feature_axis(op.output, moved_out, k)
        copy = moved_out.narrow(a, 0, 1).expand_as(moved_out)
        if k not in declared and moved_out.shape[a] > 1 and same(moved_out, copy):
            found.append(refute(site, "copy_axes", f"output axis {k} ({d.name}) is a copy, undeclared"))
    return found


def _copied(t, x, axes) -> object:
    """``x`` made identical along ``axes`` by its mean there, which keeps every affine constraint on it (a stochastic
    matrix's sums), so the copies stay in the op's input domain."""
    for k in axes:
        x = x.mean(feature_axis(t, x, k), keepdim=True).expand_as(x).clone()
    return x


@guard(Guarded.COEFFICIENT)
def check_copy_flow(site: Site):
    """`Primitive.copy_flow`: inputs identical along their copy axes give an output identical along the axes the rule
    returns (a shared parameter: one constant)."""
    prim, op, found, checked = of(site.op), site.op, [], False
    g = torch.Generator().manual_seed(4)
    axes = [(i, k) for i in site.free for k in range(len(op.inputs[i].dims))]
    picks = (itertools.product((False, True), repeat=len(axes)) if len(axes) <= 6 else
             [[bool(torch.rand((), generator=g) < 0.5) for _ in axes] for _ in range(2 ** 6)])
    for shared, pick in itertools.product((False, True) if op.param is not None else (False,), list(picks)):
        copies = [frozenset(k for (j, k), on in zip(axes, pick) if on and j == i) for i in range(len(op.inputs))]
        claimed = prim.copy_flow(op, copies, shared)
        if not claimed:
            continue
        checked = True
        xs = tuple(_copied(t, x, c) for t, x, c in zip(op.inputs, site.xs, copies))
        w = torch.full_like(site.w, 0.37) if shared else site.w
        out = site.run(xs, w)
        for k in claimed:
            a = feature_axis(op.output, out, k)
            if not same(out, out.narrow(a, 0, 1).expand_as(out)):
                found.append(refute(site, "copy_flow", f"copies {[sorted(c) for c in copies]} (shared={shared}) "
                                                       f"claim output axis {k}, which varies"))
    return found if checked else None


# ----- algebra -------------------------------------------------------------------------------------------------------
def _finite_same(a, b, tol: float = TOL) -> bool:
    """Equal non-finite patterns (NaN where NaN, the same infinities) and finite entries alike, some of them."""
    if a.shape != b.shape:
        return False
    finite = torch.isfinite(a)
    return (bool(finite.any()) and torch.equal(finite, torch.isfinite(b))
            and torch.equal(a.isnan(), b.isnan()) and not moved(a[finite], b[finite], tol).any()
            and torch.equal(a[~finite & ~a.isnan()], b[~finite & ~b.isnan()]))


def _linear_in(site: Site, s, g) -> bool:
    x = site.slot(s)
    y = noise_like(x, g)
    a, b = 0.7, -1.3
    combined = site.run(*site.with_slot(s, a * x + b * y))
    return _finite_same(combined, a * site.run() + b * site.run(*site.with_slot(s, y)))


def _usable(site: Site, s) -> bool:
    return s == PARAM and site.w is not None or s != PARAM and s in site.free


@guard(Guarded.COEFFICIENT)
def check_linear_inputs(site: Site):
    """`Primitive.linear_inputs`: f(a x + b y) = a f(x) + b f(y) in each declared slot, the rest fixed."""
    declared = [s for s in of(site.op).linear_inputs(site.op) if _usable(site, s)]
    if not declared:
        return None
    g = torch.Generator().manual_seed(5)
    return [refute(site, "linear_inputs", f"not linear in slot {s}") for s in declared if not _linear_in(site, s, g)]


@guard(Guarded.COEFFICIENT)
def check_applies_matrix(site: Site):
    """`Primitive.applies_matrix` (derived from `param_roles`): W x, bilinear in input 0 and the parameter, one input
    entry reaching several rows (`axis_links`: output axes on a parameter side, not its members') of one member."""
    op = site.op
    if site.w is None or 0 not in site.free:
        return None
    roles = of(op).param_roles(op)
    if len(roles) != site.w.dim():
        return Skipped("the used parameter's axes are not its stored roles'")
    rows = [n for n, r in zip(site.w.shape, roles) if r == "out"]
    if rows and math.prod(rows) < 2:
        return Skipped("one output row per member: reach cannot tell a matrix from a per-entry map")
    g = torch.Generator().manual_seed(21)
    w = site.w + noise_like(site.w, g)                       # a zero-initialised matrix reaches nothing as stored
    x, out = site.xs[0], site.run(w=w)
    p = lead(op.output, out)
    if p is None:
        return Skipped("a feature axis precedes a position axis")
    if out[(0,) * p].numel() < 2:
        return Skipped("one output entry per position: no matrix reach to probe")
    first, bumped = (0,) * x.dim(), x.clone()
    bumped[first] += 1.0 + bumped[first].abs()
    hit = moved(site.run((bumped, *site.xs[1:]), w), out)[(0,) * p]     # the output features at the bumped position
    rows = sorted({slot[1] for link in of(op).axis_links(op) for slot in link if slot[0] == "out"
                   and any(other[0] == "param" and other[1] != "group_dims" for other in link)})
    reached = int(hit.sum(rows).max()) if rows else int(hit.any())     # within one member: summed over its rows
    applies = _linear_in(site, 0, g) and _linear_in(site, PARAM, g) and reached > 1
    if applies != of(op).applies_matrix(op):
        return [refute(site, "applies_matrix", f"declared {of(op).applies_matrix(op)}, executed {applies}")]
    return []


@guard(Guarded.COEFFICIENT)
def check_bilinear_score(site: Site):
    """`Primitive.bilinear_score`: linear in each of its two activation inputs."""
    if not of(site.op).bilinear_score(site.op):
        return None
    g = torch.Generator().manual_seed(6)
    if len(site.op.inputs) != 2 or site.free != [0, 1]:
        return [refute(site, "bilinear_score", f"{len(site.op.inputs)} inputs, floating {site.free}")]
    return [refute(site, "bilinear_score", f"not linear in input {s}") for s in (0, 1) if not _linear_in(site, s, g)]


@guard(Guarded.COEFFICIENT)
def check_odd_slots(site: Site):
    """`Primitive.odd_slots`: f(.., -s, ..) = -f(.., s, ..) in each declared slot."""
    declared = [s for s in of(site.op).odd_slots(site.op) if _usable(site, s)]
    if not declared:
        return None
    out = site.run()
    return [refute(site, "odd_slots", f"not odd in slot {s}") for s in declared
            if not _finite_same(site.run(*site.with_slot(s, -site.slot(s))), -out)]


@guard(Guarded.COEFFICIENT)
def check_affine(site: Site):
    """`Primitive.affine`: f(x + d) - f(x) does not depend on x (the parameter fixed)."""
    if not of(site.op).affine(site.op):
        return None
    g = torch.Generator().manual_seed(7)
    step = tuple(noise_like(x, g) if x.is_floating_point() else 0 for x in site.xs)
    there = other_point(site, g)

    def difference(xs):
        return site.run(tuple(x + d for x, d in zip(xs, step))) - site.run(xs)

    return [] if _finite_same(difference(site.xs), difference(there)) else [
        refute(site, "affine", "its increment depends on the point")]


@guard(Guarded.COEFFICIENT)
def check_rescaling(site: Site):
    """`Primitive.rescaling`: f(c . x) = prod c_s^degree_s f(x) for positive c whose logs satisfy every tie (a slot
    whose identity rests on a stated premise, or an id input, held fixed)."""
    op = site.op
    r = of(op).rescaling(op)
    slots = [*range(len(op.inputs))] + ([PARAM] if op.param is not None else [])
    ties = [dict(t) for t in r.ties] + [{s: 1} for s in slots if r.stated.get(s) or not _usable(site, s)]
    matrix = np.array([[float(t.get(s, 0)) for s in slots] for t in ties]).reshape(len(ties), len(slots))
    _, sv, vt = np.linalg.svd(matrix) if len(ties) else (None, np.zeros(0), np.eye(len(slots)))
    null = vt[int((sv > 1e-12).sum()):]
    if not len(null):
        return None
    g = np.random.default_rng(8)
    found = []
    for _ in range(DRAWS):
        logs = dict(zip(slots, null.T @ g.normal(size=len(null)) * 0.7))
        xs = tuple(x * math.exp(logs[i]) if i in site.free else x for i, x in enumerate(site.xs))
        w = None if site.w is None else site.w * math.exp(logs[PARAM])
        factor = math.exp(sum(float(a) * logs[s] for s, a in r.degrees.items()))
        if not _finite_same(site.run(xs, w), factor * site.run()):
            found.append(refute(site, "rescaling", f"log factors {({s: round(v, 3) for s, v in logs.items()})}, "
                                                   f"degrees {dict(r.degrees)}"))
    return found


@guard(Guarded.COEFFICIENT)
def check_exchangeable_inputs(site: Site):
    """`Primitive.exchangeable_inputs`: permuting the declared operands leaves the output's entries (as a multiset: the
    rules do not read a relabelling of its coordinates, e.g. a concatenation's order) unchanged."""
    declared = of(site.op).exchangeable_inputs(site.op)
    if len(declared) < 2:
        return None
    xs = list(site.xs)
    for a, b in zip(declared, declared[1:] + declared[:1]):
        xs[a] = site.xs[b]
    try:
        swapped = site.run(tuple(xs))
    except (RuntimeError, ValueError) as e:
        return [refute(site, "exchangeable_inputs", f"permuting {declared} does not execute: {e}")]
    out = site.run()
    return [] if _finite_same(out.flatten().sort().values, swapped.flatten().sort().values) else [
        refute(site, "exchangeable_inputs", f"permuting {declared} changes the output")]


@guard(Guarded.COEFFICIENT)
def check_scalar_function(site: Site):
    """`Primitive.scalar_function`: one scalar map at every place, so permuting every input's entries alike permutes
    the output's."""
    if of(site.op).scalar_function(site.op) is None:
        return None
    out = site.run()
    try:
        xs = tuple(x.expand(out.shape) if x.is_floating_point() else x for x in site.xs)
    except RuntimeError:
        return [refute(site, "scalar_function", "an input does not broadcast to the output")]
    perm = torch.randperm(out.numel(), generator=torch.Generator().manual_seed(9))
    shuffled = tuple(x.reshape(-1)[perm].reshape(out.shape) if x.is_floating_point() else x for x in xs)
    return [] if _finite_same(site.run(shuffled), out.reshape(-1)[perm].reshape(out.shape)) else [
        refute(site, "scalar_function", "the output is not one map of the entries at each place")]


def _input_grads(site: Site, xs, cotangent):
    """The executed gradients (autograd of `run`) of the free inputs at ``xs`` for ``cotangent`` (None: none reached)."""
    with torch.enable_grad():
        xs = tuple(x.clone().requires_grad_(x.is_floating_point()) for x in xs)
        out = site.run(xs)
        if not out.requires_grad:
            return None
        return torch.autograd.grad(out, [xs[i] for i in site.free], cotangent.masked_fill(~torch.isfinite(out), 0),
                                   allow_unused=True)


@guard(Guarded.COEFFICIENT)
def check_dead_entries(site: Site):
    """`Primitive.dead_entries` (default: none): at one random output gradient no nonzero input entry's executed
    gradient is exactly 0 at the recorded inputs and nonzero once that input alone moves, or the reverse."""
    if of(site.op).dead_entries(site.op):
        return None
    g = torch.Generator().manual_seed(19)
    cotangent = noise_like(site.run(), g)
    before = _input_grads(site, site.xs, cotangent)
    if before is None:
        return None
    for k, i in enumerate(site.free):
        x0, x1 = site.xs[i], site.xs[i] + noise_like(site.xs[i], g)
        after = _input_grads(site, site.with_slot(i, x1)[0], cotangent)
        g0, g1 = before[k], None if after is None else after[k]
        if g0 is None or g1 is None:
            continue
        live = torch.isfinite(g0) & torch.isfinite(g1) & (x0 != 0) & (x1 != 0)
        if ((g0 == 0) != (g1 == 0))[live].any():
            return [refute(site, "dead_entries", f"input {i}'s gradient is exactly 0 on a set its values leave")]
    return []


@guard(Guarded.COEFFICIENT)
def check_kinked(site: Site):
    """`Primitive.kinked` of a scalar function: moving each free input at one place (the others held at their recorded
    values there), phi and phi' jump only at the declared values, and at each of them (`kinks.check_kinks`)."""
    declared = of(site.op).scalar_function(site.op)
    if declared is None:
        return None
    if len(site.free) < len(site.xs):
        return Skipped("an id input has no place to hold")
    out = site.run()
    try:
        place = [x.expand(out.shape).reshape(-1)[:1] for x in site.xs]
    except RuntimeError:
        return Skipped("an input does not broadcast to the output (`check_scalar_function` refutes it)")
    found = []
    for i in site.free:
        def moved(t, i=i):
            return site.run(tuple(t if j == i else x.expand(t.shape) for j, x in enumerate(place)))
        found += [refute(site, "kinked", f"input {i}: {fault}") for fault in kinks.check_kinks(moved, declared)]
    return found


@guard(Guarded.COEFFICIENT)
def check_projects_backward(site: Site):
    """`Primitive.projects_backward` (default: none): along each axis of at least 8, the output gradient on one index
    (every other index 0) reaches, through the executed backward, at most half that axis of each carried input of the
    output's shape."""
    if of(site.op).projects_backward(site.op):
        return None
    out = site.run()
    kept = of(site.op).carried(site.op)
    carried = [i for i in site.free if site.op.inputs[i] in kept and site.xs[i].shape == out.shape]
    axes = [a for a in range(out.dim()) if out.shape[a] >= 8]
    if not carried or not axes:
        return None
    for axis in axes:
        cotangent = torch.zeros_like(out)
        line = cotangent.select(axis, 0)
        line.copy_(noise_like(line, torch.Generator().manual_seed(20)))
        grads = _input_grads(site, site.xs, cotangent)
        if grads is None:
            return None
        for k, i in enumerate(site.free):
            if i in carried and grads[k] is not None:
                hit = (grads[k].nan_to_num() != 0).movedim(axis, 0)
                reached = hit.reshape(hit.shape[0], -1).any(1).sum().item()
                if reached > out.shape[axis] // 2:
                    return [refute(site, "projects_backward", f"one index's gradient reaches {reached} of input "
                                                              f"{i}'s axis {axis} ({out.shape[axis]})")]
    return []


# ----- products: gates --------------------------------------------------------------------------------------------
def _part(site: Site, v: int, xs=None, w=...):
    """The output's part through input ``v``: the output less its value at ``v`` = 0."""
    xs = site.xs if xs is None else xs
    return site.run(xs, w) - site.run(tuple(torch.zeros_like(x) if i == v else x for i, x in enumerate(xs)), w)


def _linear_part(site: Site, v: int, g) -> bool:
    x = site.xs[v]
    y = noise_like(x, g)

    def at(value):
        return _part(site, v, site.with_slot(v, value)[0])
    return _finite_same(at(0.7 * x - 1.3 * y), 0.7 * at(x) - 1.3 * at(y))


def _modulates(site: Site, v: int, s, g) -> bool:
    """Whether moving slot ``s`` (an input or `PARAM`) moves input ``v``'s part, at some of `DRAWS` draws (a selection
    moves only where a draw reorders it)."""
    part = _part(site, v)
    return any(not _finite_same(_part(site, v, *site.with_slot(s, site.slot(s) + noise_like(site.slot(s), g))), part)
               for _ in range(DRAWS))


@guard(Guarded.COEFFICIENT)
def check_multiplicative_inputs(site: Site):
    """`Primitive.multiplicative_inputs`: each declared value enters linearly and its part moves with its factor; and
    (the default's claim) an input entering linearly with a part another input moves is in a declared pair, unless
    the op is a symmetric `bilinear_score` (no operand a factor)."""
    prim, op = of(site.op), site.op
    if len(site.free) < 2:
        return None
    g = torch.Generator().manual_seed(15)
    pairs = prim.multiplicative_inputs(op)
    found = [refute(site, "multiplicative_inputs", f"input {v} is not linear with a part input {f} moves")
             for v, f in pairs if not (_linear_part(site, v, g) and _modulates(site, v, f, g))]
    if prim.bilinear_score(op):
        return found
    paired = {i for pair in pairs for i in pair}
    for v in [v for v in site.free if v not in paired and _linear_part(site, v, g)]:
        if moving := [f for f in site.free if f != v and _modulates(site, v, f, g)]:
            found.append(refute(site, "multiplicative_inputs", f"input {v} is linear, {moving} move it, unpaired"))
    return found


@guard(Guarded.COEFFICIENT)
def check_parameter_multiplied_inputs(site: Site):
    """`Primitive.parameter_multiplied_inputs`: each declared input's part moves with the parameter; and (the default's
    claim) a parameter applied entrywise (every `param_roles` axis "diag") scaling an input's part declares it."""
    if site.w is None:
        return None
    prim, op = of(site.op), site.op
    g = torch.Generator().manual_seed(16)
    declared = prim.parameter_multiplied_inputs(op)
    found = [refute(site, "parameter_multiplied_inputs", f"input {i}'s part does not move with the parameter")
             for i in declared if i in site.free and not _modulates(site, i, PARAM, g)]
    if set(prim.param_roles(op)) == {"diag"}:
        found += [refute(site, "parameter_multiplied_inputs", f"the parameter scales input {i}'s part, undeclared")
                  for i in site.free if i not in declared and _part(site, i).abs().max() > 0
                  and _finite_same(_part(site, i, w=1.7 * site.w), 1.7 * _part(site, i))]
    return found


# ----- values, signs, zeros -------------------------------------------------------------------------------------------
@guard(Guarded.COEFFICIENT)
def check_noncancelling(site: Site):
    """`Primitive.noncancelling`: entries one-signed and nonzero."""
    if not of(site.op).noncancelling(site.op):
        return None
    g, found = torch.Generator().manual_seed(10), []
    for xs in (site.xs, other_point(site, g)):
        out = site.run(xs)
        out = out[torch.isfinite(out)]
        if out.numel() and not ((out > 0).all() or (out < 0).all()):
            found.append(refute(site, "noncancelling", f"entries in [{out.min().item():.3g}, {out.max().item():.3g}]"))
    return found


@guard(Guarded.COEFFICIENT)
def check_entry_floor(site: Site):
    """`base.entry_floor` of the output (the graph's structural floor analysis) against its executed entries."""
    floor = entry_floor(site.op.output)
    if floor is None:
        return None
    out = site.run()
    out = out[~out.isnan()]
    if out.numel() == 0:
        return None
    low = out.min().item()
    bad = low < 0 if floor == NONNEGATIVE else low <= 0
    return [refute(site, "entry_floor", f"{floor}, but an entry is {low:.3g}")] if bad else []


@guard(Guarded.COEFFICIENT)
def check_entry_ceiling(site: Site):
    """`base.entry_ceiling` of the output (the graph's structural ceiling analysis) against its executed entries."""
    if entry_ceiling(site.op.output) is None:
        return None
    out = site.run()
    out = out[~out.isnan()]
    if out.numel() == 0:
        return None
    high = out.max().item()
    return [refute(site, "entry_ceiling", f"nonpositive, but an entry is {high:.3g}")] if high > 0 else []


@guard(Guarded.COEFFICIENT)
def check_unit_l2_over(site: Site):
    """`Primitive.unit_l2_over`: unit L2 norm over the declared extents, up to an epsilon (its premises are not
    checked here)."""
    declared = of(site.op).unit_l2_over(site.op)
    if declared is None:
        return _undeclared_unit_norm(site)
    extents, _ = declared
    out, dims = site.run(), site.op.output.dims
    if not all(isinstance(e, Dim) for e in extents):
        return [refute(site, "unit_l2_over", f"extents {extents} are not output dims")]
    if any(dims.count(e) != 1 for e in extents):
        return Skipped("a repeated dim names no one axis")
    norm = out.pow(2).sum([feature_axis(site.op.output, out, dims.index(e)) for e in extents]).sqrt()
    return [] if same(norm, torch.ones_like(norm), EPS_TOL) else [
        refute(site, "unit_l2_over", f"norms in [{norm.min().item():.4g}, {norm.max().item():.4g}]")]


def _undeclared_unit_norm(site: Site):
    """The default's claim: no trailing run of feature axes (of more than one entry) has unit L2 norm at a moved
    point."""
    if not site.op.output.dims:
        return None
    w = None if site.w is None else site.w + noise_like(site.w, torch.Generator().manual_seed(20))
    out = site.run(other_point(site, torch.Generator().manual_seed(20)), w)
    axes = sorted(feature_axis(site.op.output, out, k) for k in range(len(site.op.output.dims)))
    for start in range(len(axes)):
        run = axes[start:]
        if math.prod(out.shape[a] for a in run) > 1 and same(out.pow(2).sum(run), torch.ones_like(out.pow(2).sum(run)),
                                                             EPS_TOL):
            return [refute(site, "unit_l2_over", f"unit L2 norm over axes {run}, undeclared")]
    return []


VALUE_FACTS = ("value_bounds", "contraction_certificate", "unit_l2_over")      # facts on a producer's executed values


@guard(Guarded.COEFFICIENT)
def check_fact_producers(site: Site):
    """`Primitive.fact_producers`: blanking the value facts of a producer upstream along held values (`kept_inputs`)
    that the rules do not record leaves the op's forward sums and issues unchanged (neither is cached)."""
    op, primitive = site.op, of(site.op)
    assumptions = site.model.derivation.assumptions
    listed, reached, stack = set(primitive.fact_producers(op, assumptions)), set(), list(op.inputs)
    while stack:
        producer = stack.pop().producer
        if producer is not None and producer not in reached:
            reached.add(producer)
            stack.extend(producer.inputs[j] for j in kept_inputs(producer))
    declaring = [producer for producer in reached - listed
                 if any(getattr(of(producer), f)(producer) is not None for f in VALUE_FACTS)]
    if not declaring:
        return None

    def rules():
        return primitive.forward_sums(op), primitive.issues(op, assumptions)
    before, refuted = rules(), []
    for producer in declaring:
        cls = type(of(producer))
        with contextlib.ExitStack() as blanked:
            for f in VALUE_FACTS:
                blanked.enter_context(mock.patch.object(
                    cls, f, lambda self, at, original=getattr(cls, f), producer=producer:
                    None if at is producer else original(self, at)))
            if rules() != before:
                refuted.append(refute(site, "fact_producers", f"reads {producer.output.name}'s value facts, unlisted"))
    return refuted


@guard(Guarded.COEFFICIENT)
def check_fixed_sums(site: Site):
    """`Primitive.fixed_sums`: one constant across inputs and all slices, up to summation roundoff."""
    axes = of(site.op).fixed_sums(site.op)
    if not axes:
        return None
    outs = [site.run(xs) for xs in (site.xs, other_point(site, torch.Generator().manual_seed(11)))]

    def moves(k):       # beyond the rounding of a sum of its summands' scale (a centred norm's sums are 0)
        axis = feature_axis(site.op.output, outs[0], k)
        sums = torch.stack([out.sum(axis) for out in outs])
        return sums.numel() and not (sums.max() - sums.min() <= TOL * scale_of(*outs) * outs[0].shape[axis])
    return [refute(site, "fixed_sums", f"the sum over output axis {k} varies with the input or slice")
            for k in sorted(axes) if moves(k)]


@guard(Guarded.COEFFICIENT)
def check_order_preserving(site: Site):
    """`Primitive.order_preserving`: along the dim, the output's order is input 0's, kept or reversed."""
    op, prim, found, checked = site.op, of(site.op), [], False
    if 0 not in site.free:
        return None
    x, out = site.xs[0], site.run()
    for dim in dict.fromkeys(op.output.dims):
        if op.inputs[0].dims.count(dim) != 1 or op.output.dims.count(dim) != 1 or not prim.order_preserving(op, dim):
            continue
        checked = True
        a_in, a_out = feature_axis(op.inputs[0], x, op.inputs[0].dims.index(dim)), feature_axis(
            op.output, out, op.output.dims.index(dim))
        order = x.argsort(a_in).movedim(a_in, a_out).expand(out.shape) if x.shape == out.shape else None
        if order is None:
            found.append(refute(site, "order_preserving", f"input 0 and output differ in shape along {dim.name}"))
            continue
        steps = out.gather(a_out, order).diff(dim=a_out)
        steps = steps[torch.isfinite(steps)]
        if not ((steps > 0).all() or (steps < 0).all()):
            found.append(refute(site, "order_preserving", f"not strictly monotone along {dim.name}"))
    return found if checked else None


@guard(Guarded.COEFFICIENT)
def check_value_preserving_inputs(site: Site):
    """`Primitive.value_preserving_inputs`: every output entry is one of the input's entries."""
    declared = [i for i in of(site.op).value_preserving_inputs(site.op) if i in site.free]
    if not declared:
        return None
    out = site.run()
    return [refute(site, "value_preserving_inputs", f"input {i}: an output entry is none of its entries")
            for i in declared if not torch.isin(out, site.xs[i]).all()]


def _zero_patterns(site: Site):
    """Zero flags per input (ids never zero) and for the parameter (None without one)."""
    free = site.free
    params = (False, True) if site.w is not None else (None,)
    g = torch.Generator().manual_seed(14)
    for bits in (itertools.product((False, True), repeat=len(free)) if len(free) <= 6 else
                 [[bool(torch.rand((), generator=g) < 0.5) for _ in free] for _ in range(2 ** 6)]):
        z = [False] * len(site.xs)
        for i, bit in zip(free, bits):
            z[i] = bit
        for pz in params:
            yield z, pz


def _zeroed(site: Site, z, pz):
    xs = tuple(torch.zeros_like(x) if flag else x for x, flag in zip(site.xs, z))
    return xs, (torch.zeros_like(site.w) if pz else site.w)


@guard(Guarded.COEFFICIENT)
def check_forward_zero(site: Site):
    """`Primitive.forward_zero`: where it says the output is identically zero, it is (every other input as recorded)."""
    prim, found, checked = of(site.op), [], False
    scale = scale_of(site.run())
    for z, pz in _zero_patterns(site):
        try:
            if not prim.forward_zero(site.op, z, pz):
                continue
        except DerivationError:         # refused: the top
            continue
        checked = True
        out = site.run(*_zeroed(site, z, pz))
        if not (out.abs() <= TOL * scale).all():
            found.append(refute(site, "forward_zero", f"zeros {z} (param {pz}): |output| up to "
                                                      f"{out.abs().max().item():.3g}"))
    return found if checked else None


@guard(Guarded.COEFFICIENT)
def check_backward_zero(site: Site):
    """`Primitive.backward_zero`: where it says an input's (or the parameter's) gradient is identically zero, the
    executed backward (autograd of `run`) gives zero for a random output gradient."""
    prim, found, checked = of(site.op), [], False
    g = torch.Generator().manual_seed(12)
    for z, pz in _zero_patterns(site):
        try:
            zx, zp = prim.backward_zero(site.op, z, pz)
        except DerivationError:         # refused: the top
            continue
        targets = [i for i in site.free if zx[i]] + ([PARAM] if zp else [])
        if not targets:
            continue
        xs, w = _zeroed(site, z, pz)
        with torch.enable_grad():
            xs = tuple(x.clone().requires_grad_(x.is_floating_point()) for x in xs)
            w = None if w is None else w.clone().requires_grad_(True)
            out = site.run(xs, w)
            leaves = [w if s == PARAM else xs[s] for s in targets]
            if not out.requires_grad:
                continue
            cotangent = torch.randn(out.shape, dtype=out.dtype, generator=g).masked_fill(~torch.isfinite(out), 0)
            grads = torch.autograd.grad(out, leaves, cotangent, allow_unused=True)
        checked = True
        for s, grad in zip(targets, grads):
            if grad is not None and (grad != 0).any():
                found.append(refute(site, "backward_zero", f"zeros {z} (param {pz}): slot {s}'s gradient is nonzero"))
    return found if checked else None


def _uniform(c: float) -> Uniform:
    return Uniform(Fraction(c), (c,) * len(DTYPES))


@guard(Guarded.COEFFICIENT)
def check_flat_at(site: Site):
    """`Primitive.flat_at` (with `backward_zero`'s zero flags): at an input set to one value c, the executed backward
    (autograd of `run`) gives it a zero gradient exactly where declared flat (the default: nowhere); a parameter
    declared flat at unknown inputs has a zero gradient at the recorded ones."""
    prim, op, found, graph = of(site.op), site.op, [], site.model.graph
    g = torch.Generator().manual_seed(17)
    for i in site.free:
        for c in (0.0, 1.0, -1.0):
            z, values = [j == i and c == 0 for j in range(len(site.xs))], [None] * len(site.xs)
            values[i] = _uniform(c)
            pz = None if site.w is None else bool((site.w == 0).all())
            flat = prim.backward_zero(op, z, pz)[0][i] or prim.flat_at(op, values, graph)[0][i]
            with torch.enable_grad():
                x = torch.full_like(site.xs[i], c).requires_grad_(True)
                out = site.run(site.with_slot(i, x)[0])
                if not out.requires_grad:
                    continue
                cotangent = torch.randn(out.shape, dtype=out.dtype, generator=g).masked_fill(~torch.isfinite(out), 0)
                grad, = torch.autograd.grad(out, x, cotangent, allow_unused=True)
            zero = grad is None or bool((grad == 0).all())
            if zero != flat:
                found.append(refute(site, "flat_at", f"input {i} at {c}: declared {'flat' if flat else 'not flat'}, "
                                                     f"its gradient {'is' if zero else 'is not'} zero"))
    if site.w is not None and prim.flat_at(op, [None] * len(site.xs), graph)[1]:
        with torch.enable_grad():
            w = site.w.clone().requires_grad_(True)
            out = site.run(w=w)
            cotangent = torch.randn(out.shape, dtype=out.dtype, generator=g).masked_fill(~torch.isfinite(out), 0)
            grad, = torch.autograd.grad(out, w, cotangent, allow_unused=True)
        if grad is not None and not bool((grad == 0).all()):
            found.append(refute(site, "flat_at", "its parameter: declared flat, its gradient is not zero"))
    return found


def _constant_patterns(site: Site):
    """(label, inputs, parameter): each zero pattern's, and each floating input masked alone (all -inf, a fully padded
    row's logits)."""
    for z, pz in _zero_patterns(site):
        yield f"zeros {z} (param {pz})", *_zeroed(site, z, pz)
    for i in site.free:
        yield f"input {i} masked", site.with_slot(i, torch.full_like(site.xs[i], float("-inf")))[0], site.w


# per input entry: the odds it is unknown, a known zero, a known -inf, or known as recorded
_KNOWLEDGE = ((1.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.15, 0.15), (0.15, 0.15, 0.1), (0.2, 0.0, 0.7))
_DRAWS = ((None, 1.0), (torch.float32, 1.0), (torch.float32, 0.0))      # (dtype: None the model's, draw scale)


def _partly_known(site: Site, g):
    """Each floating input's constants with some entries unknown (NaN): mixtures of unknown, zero, -inf and recorded
    entries, and each input unknown alone among inputs all -inf, all zero and all recorded."""
    free = site.free
    for unknown, zero, ninf in _KNOWLEDGE:
        consts = [x.double() for x in site.xs]
        for i in free:
            r = torch.rand(site.xs[i].shape, generator=g)
            consts[i] = torch.where(r < unknown, float("nan"), torch.where(
                r < unknown + zero, 0.0, torch.where(r < unknown + zero + ninf, float("-inf"), consts[i])))
        yield consts
    for fill in (float("-inf"), 0.0, None):
        for alone in free:
            yield [torch.full(x.shape, float("nan"), dtype=torch.float64) if i == alone else x.double() if fill is None
                   or i not in free else torch.full(x.shape, fill, dtype=torch.float64) for i, x in enumerate(site.xs)]


def _kind_broken(out: torch.Tensor, known, certified: torch.Tensor) -> bool:
    """Whether an uncertified entry executes outside the kind (`Known.kind`) the rule proves of it."""
    from .primitives.dependence import ANY, LOW, NONNEG, POSITIVE
    kinds = known.kind.expand(out.shape)
    plain = (kinds != ANY) & (kinds != LOW)
    return bool((~certified & (plain & ~out.isfinite() | (kinds == LOW) & (out.isnan() | (out == torch.inf))
                               | (kinds == POSITIVE) & ~(out > 0) | (kinds == NONNEG) & ~(out >= 0))).any())


def _inside(draw: torch.Tensor, kinds, g) -> torch.Tensor:
    """``draw`` made to lie in the kind its producer proved: nonnegative with zeros, positive above a small floor,
    finite or -inf with some -inf, anything with some infinities and NaN."""
    from .primitives.dependence import ANY, LOW, NONNEG, POSITIVE
    if kinds is None:
        return draw
    r = torch.rand(draw.shape, generator=g)
    nonneg = torch.where(r < 0.3, 0.0, draw.abs())
    positive = torch.where(r < 0.3, 1e-6, draw.abs().clamp(min=1e-6))
    low = torch.where(r < 0.3, -torch.inf, draw)
    anything = torch.where(r < 0.1, torch.inf, torch.where(r < 0.2, -torch.inf, torch.where(r < 0.25, torch.nan, draw)))
    return torch.where(kinds == NONNEG, nonneg, torch.where(kinds == POSITIVE, positive, torch.where(
        kinds == LOW, low, torch.where(kinds == ANY, anything, draw))))


@guard(Guarded.COEFFICIENT)
def check_constants(site: Site):
    """`Primitive.constants`: given its inputs' values as known (each `_constant_patterns`'), or some entries known
    and the rest unknown (any finite draw, in the model's dtype and in float32), every entry it certifies is the
    executed output's."""
    from .primitives.dependence import Step, viewed
    prim, found, checked = of(site.op), [], False
    g = torch.Generator().manual_seed(17)
    key = None if site.w is None else site.model._key(site.op, site.layer)
    stored = None if key is None else tuple(site.model.params[key].shape)
    cases = [(label, [x.double() for x in xs], [(None, xs, w)]) for label, xs, w in _constant_patterns(site)]
    for k, consts in enumerate(_partly_known(site, g)):
        draws = []
        for dtype, scale in _DRAWS:
            kinds = site.kinds or (None,) * len(consts)
            noise = [torch.randn(c.shape, generator=g, dtype=torch.float64) * scale for c in consts]
            xs = tuple(torch.where(c.isnan(), _inside(n, k, g), c).to(dtype if dtype and x.is_floating_point() else
                                                                      x.dtype)
                       for c, n, x, k in zip(consts, noise, site.xs, kinds))
            draws.append((dtype, xs, None if site.w is None else noise_like(site.w, g).to(dtype or site.w.dtype)))
        cases.append((f"partly known {k}", consts, draws))
    for label, consts, draws in cases:
        for dtype, xs, w in draws:
            out = site.run(xs, w, dtype=dtype)
            step = Step(site.op, site.ctx(dtype), [tuple(x.shape) for x in xs], tuple(out.shape), stored, consts,
                        lambda values, weight: site.run(tuple(values), viewed(site.op, weight), dtype=dtype),
                        (None,) * len(xs), site.kinds)
            try:
                known = prim.constants(site.op, step)
            except DerivationError:
                continue
            if known is None:
                continue
            checked = True
            certified = ~known.value.isnan()
            tol = TOL if dtype is None else 64 * torch.finfo(dtype).eps / FLOOR      # rounding at the scale's FLOOR
            if certified.any() and moved(out.double()[certified], known.value.expand(out.shape)[certified], tol).any():
                found.append(refute(site, "constants", f"{label} ({dtype or 'model dtype'}): a certified entry is not "
                                                       "executed"))
            if _kind_broken(out.double(), known, certified.expand(out.shape)):
                found.append(refute(site, "constants", f"{label} ({dtype or 'model dtype'}): an entry is not of its "
                                                       "kind"))
    return found if checked else None


@guard(Guarded.COEFFICIENT)
def check_changes(site: Site):
    """`Primitive.changes`: where it says the output does not change as one input (or the parameter) moves from a
    zero pattern, the executed outputs at both ends agree."""
    prim, found, checked = of(site.op), [], False
    g = torch.Generator().manual_seed(16)
    for z0, pz0 in _zero_patterns(site):
        xs, w = _zeroed(site, z0, pz0)
        for moved_slot in site.free + ([PARAM] if w is not None else []):
            d = [i == moved_slot for i in range(len(xs))]
            z1 = [flag and not moved for flag, moved in zip(z0, d)]
            try:
                if prim.changes(site.op, d, z0, z1, moved_slot == PARAM, pz0):
                    continue
            except DerivationError:
                continue
            checked = True
            if moved_slot == PARAM:
                xs1, w1 = xs, w + noise_like(w, g)
            else:
                xs1, w1 = tuple(x + noise_like(x, g) if i == moved_slot else x for i, x in enumerate(xs)), w
            if not _finite_same(site.run(xs, w), site.run(xs1, w1)):
                found.append(refute(site, "changes", f"zeros {z0} (param {pz0}): moving {moved_slot} changes it"))
    return found if checked else None


# ----- the defaults' own claims ---------------------------------------------------------------------------------------
@guard(Guarded.COEFFICIENT)
def check_eps_moment(site: Site):
    """`Primitive.eps_moment`: an op declaring a fixed epsilon has its output move with its own numeric ``eps``
    attribute, and (the default's claim) one declaring none does not. An epsilon held elsewhere is not probed."""
    op = site.op
    eps = op.attrs.get("eps")
    if not isinstance(eps, (int, float)) or eps == 0:
        return None
    declared = of(op).eps_moment(op, [ONE] * len(op.inputs), [None] * len(op.inputs)) is not None
    out = site.run()
    op.attrs["eps"] = max(10 * eps, 0.1)
    try:
        moves = not _finite_same(out, site.run())
    finally:
        op.attrs["eps"] = eps
    return [] if moves == declared else [refute(site, "eps_moment", f"its output {'moves' if moves else 'stays'} "
                                                f"as its eps {eps} moves, {'un' if moves else ''}declared")]


@guard(Guarded.COEFFICIENT)
def check_added_table(site: Site):
    """`Primitive.added_table` None, read of an op keeping entries in place (`keeps_entries`; the default's claim: it
    adds no table): at zero inputs and a moved parameter its entries are one constant."""
    op = site.op
    if not of(op).keeps_entries(op) or of(op).added_table(op) is not None:
        return None
    w = None if site.w is None else site.w + noise_like(site.w, torch.Generator().manual_seed(21))
    out = site.run(tuple(torch.zeros_like(x) if i in site.free else x for i, x in enumerate(site.xs)), w)
    return [] if same(out, out.flatten()[:1].expand_as(out.flatten()).reshape(out.shape)) else [
        refute(site, "added_table", "at zero inputs its entries differ, an added table undeclared")]


@guard(Guarded.COEFFICIENT)
def check_noise_channel(site: Site):
    """`Primitive.noise_channel` None (deterministic): the output does not depend on the random state."""
    if of(site.op).noise_channel(site.op) is not None:
        return None
    return [] if torch.allclose(site.run(seed=1), site.run(seed=2), rtol=0, atol=0, equal_nan=True) else [
        refute(site, "noise_channel", "the output depends on the random state")]


def _axes_sum_to_one(out) -> list[int]:
    """The axes of size > 1 along which ``out``'s entries are nonnegative and sum to one at every other index."""
    finite = torch.isfinite(out).all()
    return [a for a in range(out.dim()) if finite and out.shape[a] > 1 and (out >= 0).all()
            and same(out.sum(a), torch.ones_like(out.sum(a)))]


def _shared_divisor_axes(site: Site, xs, w, out) -> list[int]:
    """The axes along which ``out`` is a distribution less a hidden mass (a sink's): nonnegative, summing to at most
    one, and divided by one shared sum, so raising an input entry (of the output's shape) of the row with the most
    positive entries rescales its row's other positive entries alike. Logits of another shape are not probed."""
    if not torch.isfinite(out).all() or (out < 0).any():
        return []
    found = []
    for a in [a for a in range(out.dim()) if out.shape[a] > 1]:
        if moved(out.sum(a).clamp(min=1.0), torch.ones_like(out.sum(a))).any():
            continue
        rows = (out > 0).movedim(a, -1)
        flat = rows.reshape(-1, rows.shape[-1])
        best = int(flat.sum(-1).argmax())
        live = flat[best].nonzero().flatten()
        if len(live) < 2:
            continue
        index = [int(i) for i in torch.unravel_index(torch.tensor(best), rows.shape[:-1])]
        at = index[:a] + [int(live[0])] + index[a:]
        row = tuple(live[1:] if k == a else at[k] for k in range(out.dim()))
        for i in [i for i in site.free if xs[i].shape == out.shape]:
            bumped = xs[i].clone()
            bumped[tuple(at)] += 1.0 + bumped[tuple(at)].abs()
            ratio = site.run(tuple(bumped if j == i else x for j, x in enumerate(xs)), w)[row] / out[row]
            if same(ratio, ratio[:1].expand_as(ratio)) and moved(ratio[:1], torch.ones_like(ratio[:1])).all():
                found.append(a)
                break
    return found


@guard(Guarded.COEFFICIENT)
def check_normalises(site: Site):
    """`Primitive.normalises` (default None): an op whose output is a distribution along some axis at a moved point,
    summing to one or less a hidden mass (a sink's, `_shared_divisor_axes`), declares the normalisation it is (a
    declared one is not probed: its count and logits are theory's)."""
    if of(site.op).normalisation(site.op) is not None or not site.free:
        return None
    w = None if site.w is None else site.w + noise_like(site.w, torch.Generator().manual_seed(18))
    xs = other_point(site, torch.Generator().manual_seed(18))
    out = site.run(xs, w)
    axes = sorted(set(_axes_sum_to_one(out)) | set(_shared_divisor_axes(site, xs, w, out)))
    return [refute(site, "normalises", f"its output is a distribution along axes {axes}, undeclared")] if axes else []


@guard(Guarded.COEFFICIENT)
def check_contracts_pairs(site: Site):
    """`Primitive.contracts_pairs`: the output has a (query, key) axis beyond its inputs' positions, a query's row
    reading every key; the default (False): an output gaining a lead axis whose entries one input position spreads
    over is declared."""
    op, out = site.op, site.run()
    leads = [lead(op.inputs[i], site.xs[i]) for i in site.free]
    gained = lead(op.output, out) is not None and None not in leads and leads and lead(op.output, out) > max(leads)
    declared = of(op).contracts_pairs(op)
    if not (declared or gained):
        return None
    if not gained:
        return [refute(site, "contracts_pairs", "its output gains no pair axis")]
    k = lead(op.output, out) - 1                              # the key axis, after the queries
    x = site.xs[site.free[0]]
    bumped = x.clone()
    bumped[(0, 0)] = bumped[(0, 0)] + 1.0 + bumped[(0, 0)].abs()
    keys = {q[k] for q in _moved_positions(site.run(*site.with_slot(site.free[0], bumped)), out, k + 1)}
    if (len(keys) > 1) != declared:
        return [refute(site, "contracts_pairs", f"declared {declared}, one input position reaches {len(keys)} keys")]
    return []


# ----- key restrictions ----------------------------------------------------------------------------------------------
def _held(x, hidden: str):
    return x == HOLDS[hidden]


@guard(Guarded.COEFFICIENT)
def check_hidden_after(site: Site):
    """`Primitive.hidden_after`, the op run with an input wholly held at -inf or 0 (the others as recorded, finite):
    where it keeps (`KEPT`) or narrows (`NARROWED`) them, every output entry held, and, the input read at the output's
    positions and keys (an identity `index_map`), its first key held at every query holds the output's (kept: exactly
    those join the held entries); where it releases them (`RELEASED`) with the key axis kept, every row an entry off it."""
    op, found, checked = site.op, [], False
    maps = of(op).index_map(op).inputs
    for i, hidden in itertools.product(site.free, HOLDS):
        state = of(op).hidden_after(op, hidden)
        if state is None or not all(site.xs[j].isfinite().all() for j in site.free if j != i):
            continue
        x = site.xs[i]
        out = _held(site.run(*site.with_slot(i, torch.full_like(x, HOLDS[hidden]))), hidden)
        if state == RELEASED:
            if laid_out_pairwise(op.output):
                checked = True
                g = torch.Generator().manual_seed(0)   # zero co-inputs or weights hold rows for a releasing op too
                xs = tuple(torch.full_like(y, HOLDS[hidden]) if j == i else
                           y + noise_like(y, g) if j in site.free and y.is_floating_point() else y
                           for j, y in enumerate(site.xs))
                w = None if site.w is None else site.w + noise_like(site.w, g)
                if (rows := int(_held(site.run(xs, w), hidden).all(2).sum())):
                    found.append(refute(site, "hidden_after", f"input {i} held at {HELD[hidden]} holds {rows} output "
                                                              "rows, declared released"))
            continue
        checked = True
        if not out.all():
            found.append(refute(site, "hidden_after", f"input {i} held at {HELD[hidden]} leaves "
                                                      f"{int((~out).sum())} output entries off it"))
            continue
        base, m = site.run(), maps[i]
        if not (m.kind == "identity" and m.keys == "identity" and not m.features and not m.lag
                and laid_out_pairwise(op.inputs[i]) and laid_out_pairwise(op.output) and x.shape == base.shape):
            continue
        one = x.clone()
        one[:, :, 0] = HOLDS[hidden]
        held, expected = _held(site.run(*site.with_slot(i, one)), hidden), _held(base, hidden)
        expected[:, :, 0] = True
        if not (torch.equal(held, expected) if state == KEPT else held[expected].all()):
            found.append(refute(site, "hidden_after", f"input {i}'s first key held at {HELD[hidden]} is not "
                                                      f"{'exactly ' * (state == KEPT)}the output's first held"))
    return found if checked else None


@guard(Guarded.COEFFICIENT)
def check_visible_keys(site: Site):
    """`Primitive.visible_keys`: a pairwise output whose derived restriction shows every row a key (not ``empty``)
    shows each (batch, query, ...) row a finite logit (masked) or a nonzero finite weight (zero)."""
    r = visible_keys(site.op.output)
    if r is None or r.pairs is None or r.empty or not laid_out_pairwise(site.op.output):
        return None
    out = site.run()
    shown = (out.isfinite() & ~_held(out, r.hidden)).any(2)
    return [] if shown.all() else [refute(site, "visible_keys", f"{int((~shown).sum())} rows show no key, "
                                                                "declared none empty")]


CHECKS = {f.__name__.removeprefix("check_"): f for f in (
    check_elementwise, check_index_map, check_extents, check_local_along, check_copy_axes, check_copy_flow,
    check_linear_inputs, check_applies_matrix, check_bilinear_score, check_odd_slots, check_affine, check_rescaling,
    check_multiplicative_inputs, check_parameter_multiplied_inputs,
    check_exchangeable_inputs, check_scalar_function, check_noncancelling, check_entry_floor, check_entry_ceiling,
    check_unit_l2_over, check_fact_producers, check_fixed_sums, check_order_preserving,
    check_value_preserving_inputs, check_forward_zero,
    check_backward_zero, check_constants, check_changes, check_flat_at, check_normalises, check_contracts_pairs,
    check_noise_channel, check_eps_moment, check_added_table, check_dead_entries,
    check_projects_backward, check_kinked, check_hidden_after, check_visible_keys)}


@guard(Guarded.COEFFICIENT)
def check(site: Site, facts=None) -> dict[str, list[str] | Skipped]:
    """Fact -> its refutations (or `Skipped`) at ``site``, for every fact of ``facts`` (default: all) it declares."""
    with torch.no_grad():
        results = {name: CHECKS[name](site) for name in facts or CHECKS}
    return {name: found for name, found in results.items() if found is not None}
