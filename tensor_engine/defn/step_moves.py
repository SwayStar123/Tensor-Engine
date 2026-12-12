"""The adjoint of a coordinate read scatters a signal. Carry the corresponding feature powers
or position covariance; adding copies also needs their cross terms."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..along import ALONG_ENTRIES, INDEPENDENT, Along, fixed_size, structured
from ..assumptions import UNCORRELATED_COPY_GRADIENTS
from ..primitives.base import UnsupportedFirstStepError
from . import diff, term as t


def _scatter_path(d):
    edge = d.adjoint[0]
    while isinstance(edge, diff.Transpose):
        yield edge.source
        edge = edge.grad


def _sources(path):
    """Fixed-coordinate origins through a chain of inserted and repeated axes."""
    origin = {}
    for move in path:
        ix = move.ix
        if isinstance(ix, t.Bc):
            origin[ix.axis] = None
        elif isinstance(ix, t.Radix):
            source, _ = ix.axes
            origin[ix.outs[0]] = origin.get(source, source)
    source = path[0].args[0]
    return [None if origin.get(label, label) is None else source.labels.index(origin.get(label, label)) - 2
            for label in path[-1].labels[2:]]


def _projected(op, g, x, entries, repeats, size: int, coordinates: int, copies: float):
    """The input gradient of fixed entries c copied along growing axes, x = c (x) 1, under g = h - a (h . x^) x^ of
    radial share q = (1 - a)^2 (h of covariance C over the entries): N [C - a (C P + P C) + a^2 tr(C P) P] with
    P = E[c^ c^T] read at the ratio of expectations S_c / tr S_c (exact for a deterministic direction)."""
    if g.radial is None or g.along is None or x is None or x.mean is None or repeats or entries.shape[1] != 1:
        raise UnsupportedFirstStepError(op.kind, op, "a gradient orthogonal to copies along growing axes whose "
                                        "orthogonality, correlation or copied direction is not derived")
    order = np.argsort(entries[:, 0])               # the output entry each input entry is copied to
    cg = Along(0.0, g.along.cov).fluctuation_cov(size)[np.ix_(order, order)]
    second = x.second(size)
    p = second / np.trace(second)
    a = 1.0 - math.sqrt(g.radial)
    shared = float(np.trace(cg @ p))
    cov = cg - a * (cg @ p + p @ cg) + a * a * shared * p
    energy = coordinates / (coordinates - (2 * a - a * a) * shared)     # g's energy over h's
    per = float(np.mean(np.diag(cov)))
    if per <= 0.0:
        return replace(g, rms=0.0, along=Along(0.0))
    return replace(g, rms=g.rms * math.sqrt(copies * energy * per), along=Along(0.0, None if size == 1 else cov / per))


def _fixed_map(op, ctx, sources) -> np.ndarray | None:
    """(output fixed entry, index of the input fixed axes copied into growing output axes) -> the flattened input entry
    over its fixed axes (None: more entries than `along.ALONG_ENTRIES`)."""
    x, out = op.inputs[0].dims, op.output.dims
    out_fixed = [j for j, d in enumerate(out) if not d.size.powers]
    dropped = [i for i, d in enumerate(x) if not d.size.powers and sources.index(i) not in out_fixed]
    shape = [ctx.size(out[j]) for j in out_fixed] + [ctx.size(x[i]) for i in dropped]
    if math.prod(shape) > ALONG_ENTRIES:
        return None
    grid = np.indices(shape, dtype=np.int64)
    flat = np.zeros(grid.shape[1:], dtype=np.int64)
    for i, d in enumerate(x):
        if d.size.powers:
            continue
        j = sources.index(i)
        index = (grid[len(out_fixed) + dropped.index(i)] if i in dropped
                 else grid[out_fixed.index(j)] // (ctx.size(out[j]) // ctx.size(d)))
        flat = flat * ctx.size(d) + index
    return flat.reshape(math.prod(shape[:len(out_fixed)]), -1)


def broadcast(d):
    from ..step_constants import UNPROJECTED, StepRule, gaussian_read, varies
    op, xs, sc = d.op, d.xs, d.sc
    copies = sc.ctx.numel(op.output.dims) / sc.ctx.numel(op.inputs[0].dims)
    coherent = op.output.name in sc.coherent
    x, size = xs[0].along, fixed_size(op.inputs[0].dims, sc.ctx)
    entries = _fixed_map(op, sc.ctx, _sources(list(_scatter_path(d))))
    identity = entries is not None and np.array_equal(entries, np.arange(size)[:, None])
    # claim EXPAND_FORWARD: the same entries, so the copies' second moments along fixed axes are the input's, at
    # one coordinate of the growing axes (one index of an input fixed axis copied into a growing one: averaged)
    repeats = entries is None or any(len(np.unique(k)) < len(k) for k in entries.T)
    if x is None or identity or (x.cov is None and not repeats):
        along = x
    elif entries is None or x.mean is None:
        along = None
    else:
        second = x.second(size)
        along = Along(x.mean, np.mean([second[np.ix_(k, k)] for k in entries.T], axis=0) - x.mean ** 2)

    # an input of fixed axes only, copied along growing ones: the sum over the copies is the gradient's projection
    # on the copied direction, which a gradient orthogonal to the output loses (`_projected`)
    projects = copies > 1 and not any(d.size.powers for d in op.inputs[0].dims)
    # a growing output axis the input lacks (a fixed-ratio repeat of a growing axis counts, conservatively)
    copied = bool({d for d in op.output.dims if d.size.powers} - set(op.inputs[0].dims))

    def backward(g):
        # the gradient of a feature sums over its copies' gradients (claim BROADCAST_BACKWARD_SUM): read coherent,
        # K^2 s^2 (the derivation's `Assumptions.init_coherent`: identical copies, or an upper bound, `sc.bounded`),
        # else independent ones add in mean square, those along fixed axes as their covariance says, read Gaussian.
        # Its radial share follows from g_in . c = g . x: g's times K s^2 / out.rms^2, exactly g's (``kept``) where
        # the copies' gradients add in mean square, out.rms^2 = K s^2 (independent copies, or unrepeated entries)
        if copies == 1:
            return (g,)
        if g.along is None and repeats and not coherent:
            raise UnsupportedFirstStepError(op.kind, op, "copies along fixed axes whose gradients' correlation "
                                            "is not derived (a rule that derives none read a correlated gradient)")
        if sc.reads(op.inputs[0], g) and (not coherent or op.output.name in sc.bounded):
            sc.state(sc.bounded[op.output.name] if coherent else UNCORRELATED_COPY_GRADIENTS)
        if coherent:
            out, kept = replace(g, rms=g.rms * copies, along=None), False
        elif projects and g.projected:
            out, kept = _projected(op, g, x, entries, repeats, size, sc.ctx.numel(op.output.dims), copies), False
        elif g.along is None or g.along.cov is None:
            out = replace(g, rms=g.rms * copies ** 0.5, along=None if structured(g.along) else INDEPENDENT)
            kept = True
        else:
            kept = not repeats
            summed = np.zeros((size, size))
            for k in entries.T:                 # each index of the axes copied into growing ones: its own entries
                gathered = np.zeros((len(entries), size))
                gathered[np.arange(len(entries)), k] = 1.0
                summed += gathered.T @ g.along.second(len(entries)) @ gathered
            per = float(np.mean(np.diag(summed)))
            growing = copies * size / entries.size      # the copies along growing axes, independent
            # unrepeated entries: growing per = copies tr(S) / len(entries), S of unit mean diagonal (`Along`)
            ms = copies if kept else growing * per
            out = replace(g, rms=g.rms * math.sqrt(ms), along=Along(0.0, summed / per))
        if out.rms <= 0:
            out = replace(out, **UNPROJECTED)
        elif not kept:
            out = replace(out, radial=None if g.radial is None else g.radial * copies * g.rms ** 2 / out.rms ** 2,
                          projected=True)
        return (gaussian_read(sc, op.inputs[0], out),)
    # copies along growing axes repeat each varying entry in a group (fixed-size inputs: their per-use mean square
    # scales every copy), so its statistic does not concentrate (`Stat.gated`, conservatively)
    return StepRule(backward, abs_mean=xs[0].abs, kurt=xs[0].kurt, inherit=True, structured=True, along=along,
                    gated=True if copied and varies(xs[0]) else None, atom=xs[0].atom,
                    row_atom=xs[0].row_atom)


def concatenate(op, xs, sc, cat):
    from ..step_constants import StepRule, restrict_gradient
    from ..use_kernels import Uses
    if cat.ix.out.sort == t.FEATURE:
        axes = [label for label in cat.labels if label.sort == t.FEATURE]
        return _feature_parts(op, xs, sc, axes.index(cat.ix.out))
    extents = [x.positions for x in xs]
    if any(n is None for n in extents):
        raise UnsupportedFirstStepError(op.kind, op, "position concat needs every input's position extent")
    total = sum(extents)
    energy = [n * x.rms ** 2 for n, x in zip(extents, xs)]
    if sum(e > 1e-12 for e in energy) > 1:
        raise UnsupportedFirstStepError(
            op.kind, op, "position axis with several parts carrying signal: their uses' cross-part correlation is "
                           "a joint law of the parts that their statistics (`Stat`, one per tensor) do not carry")
    within = np.zeros((total, total))
    across = np.zeros_like(within)
    offset = 0
    for x, n, e in zip(xs, extents, energy):
        if e > 1e-12:
            u = sc.uses_of(x)
            factor = total / n
            within[offset:offset + n, offset:offset + n] = factor * u.within
            across[offset:offset + n, offset:offset + n] = factor * u.across_matrix
        offset += n
    uses = Uses(within, across)

    def backward(g):
        starts = np.cumsum([0, *extents[:-1]])
        return tuple(restrict_gradient(sc, g, lambda m, s=int(start), n=n: m[s:s + n, s:s + n], n)
                     for start, n in zip(starts, extents))
    rms = (sum(energy) / total) ** 0.5
    return StepRule(backward, uses=uses, positions=total, rms=rms)


def _feature_parts(op, xs, sc, axis):
    """Parts of one mean square side by side: their size-weighted mixture; the backward hands each part its
    coordinates of the gradient (`Stat.profile`)."""
    from ..step_constants import StepRule, with_profile
    from ..use_kernels import Uses
    from ..primitives.concat import CONCAT_PARTS
    dims = op.output.dims
    ms = [x.rms ** 2 for x in xs]
    if any(not math.isclose(m, ms[0], rel_tol=1e-9) for m in ms):
        raise UnsupportedFirstStepError(op.kind, op, f"feature parts of mean squares {ms}, not equal to rel_tol "
                                                       "1e-9: its features differ in scale at every use, a law per "
                                                       "feature (column) not derived")
    if len({x.positions for x in xs}) > 1 or any(x.score_classes is not None for x in xs):
        raise UnsupportedFirstStepError(op.kind, op, "feature parts with different position extents or score "
                                                       "classes")
    sizes = [sc.ctx.numel(t.dims) for t in op.inputs]
    w = [n / sum(sizes) for n in sizes]

    def mean(values):
        return sum(wi * v for wi, v in zip(w, values))
    uses = [sc.uses_of(x) for x in xs]
    spreads = [np.zeros_like(u.within) if u.spread_within is None else u.spread_within for u in uses]
    laws = [(x.abs, x.kurt, u.within, u.across_matrix, spread, u.spread_across_matrix)
            for x, u, spread in zip(xs, uses, spreads)]
    if any(not np.allclose(a, b) for law in laws[1:] for a, b in zip(law, laws[0])):
        sc.state(CONCAT_PARTS)
    # the parts' correlations are one draw of their inputs (`CONCAT_PARTS`): their spreads' roots add
    mixed = Uses(mean(u.within for u in uses), mean(u.across_matrix for u in uses),
                 None if all(u.spread_within is None for u in uses) else mean(map(np.sqrt, spreads)) ** 2,
                 mean(np.sqrt(u.spread_across_matrix) for u in uses) ** 2)
    grid = np.arange(sc.ctx.numel(dims)).reshape([sc.ctx.size(d) for d in dims])
    starts = np.cumsum([0, *(sc.ctx.size(t.dims[axis]) for t in op.inputs)])
    parts = [np.take(grid, np.arange(a, b), axis=axis).reshape(-1) for a, b in zip(starts[:-1], starts[1:])]

    def backward(g):
        if g.score_rows is not None:
            raise UnsupportedFirstStepError(op.kind, op, "a score gradient's row moments split over feature parts")
        coordinates = np.ones(grid.size) if g.profile is None else g.profile
        return tuple(with_profile(g, coordinates[part]) for part in parts)
    # the size-weighted mean square (claims.CONCAT_FORWARD), and so of every per-coordinate moment
    return StepRule(backward, abs_mean=mean(x.abs for x in xs), kurt=mean(x.kurt for x in xs), uses=mixed,
                    positions=xs[0].positions, rms=math.sqrt(mean(ms)))


def _unsupported(op, reason):
    return UnsupportedFirstStepError(op.kind, op, f"{op.output.name}: {reason}")


def gather(d):
    """A regroup keeps its entries in order; a feature selection keeps its features' laws and pads the gradient
    with zeros (`Stat.profile`); a position selection restricts the uses and scatters the signals back."""

    from ..along import INDEPENDENT, structured
    from ..step_constants import GAUSSIAN_ROWS, StepRule, restrict_gradient, with_profile
    from ..use_kernels import Uses
    op, sc = d.op, d.sc
    source = d.xs[0]
    path = list(_scatter_path(d))
    moved = {"order", "physical_shape", "physical_identity"} & set(op.attrs)     # `run` reads these first
    kept = None if moved else _kept_features(op, sc, path)

    def features(g):
        if kept is None:
            if moved and g.profile is not None:
                raise _unsupported(op, f"a gradient's coordinate profile through {sorted(moved)}: its map of "
                                            "features is not derived")
            return g                    # a row-major regroup: the profile's order is the output's
        if g.score_rows is not None:
            raise _unsupported(op, "a score gradient's row moments under a feature selection")
        ms = np.zeros(kept.size)        # the scatter: n ms(input) = m ms(output) (claims.RESHAPE_BACKWARD_SCATTER)
        ms[kept] = 1.0 if g.profile is None else g.profile
        return with_profile(g, ms)
    if "position_index" not in op.attrs:
        # independent entries of one mean stay so, selected or regrouped (their order along fixed axes is not
        # composed: a covariance is not derived); g . x = g_out . y keeps the radial share; a regroup or selection
        # of i.i.d. Gaussian entries keeps them so, a fixed statistic's groups are not kept
        def backward(g):
            return (replace(features(g), along=None if structured(g.along) else INDEPENDENT),)
        return StepRule(backward, abs_mean=source.abs, kurt=source.kurt, inherit=True, structured=True,
                        along=None if structured(source.along) else source.along,
                        row=GAUSSIAN_ROWS if source.row == GAUSSIAN_ROWS else None)
    axis = op.attrs["position_index"][0]
    index = next(m.ix.ids for m in path if isinstance(m.ix, t.Gat))
    if isinstance(index, tuple):
        index = list(index)
    if axis != 1:
        raise _unsupported(op, f"selection on axis {axis}, not the position axis")
    if np.asarray(index).dtype == bool:
        raise _unsupported(op, "boolean position masks have no first-step law")
    if source.positions is None:
        raise _unsupported(op, "position selection needs first-step statistics with a concrete extent")
    selected = np.atleast_1d(np.arange(source.positions)[index])
    selection = np.zeros((len(selected), source.positions))
    selection[np.arange(len(selected)), selected] = 1.0
    uses = sc.uses_of(source)
    within = uses.within[np.ix_(selected, selected)]
    scale = float(np.diag(within).mean())       # the selected positions' mean variance: renormalised to unit
    if scale <= 0:
        raise _unsupported(op, "selected positions carry no variance")
    out_uses = Uses(within / scale, uses.across_matrix[np.ix_(selected, selected)] / scale)

    def backward(g):
        # a scatter of the selected positions' signals onto the source axis (repeated indices accumulate)
        return (restrict_gradient(sc, features(g), lambda m: selection.T @ m @ selection, source.positions),)
    return StepRule(backward, abs_mean=source.abs * math.sqrt(scale), kurt=source.kurt, uses=out_uses,
                    positions=len(selected), rms=source.rms * math.sqrt(scale))


def _kept_features(op, sc, path):
    """Which input features (row-major) a selection keeps, as `run` selects them; None: every one, in order."""
    from ..primitives.reshape import _feature_axis
    x = op.inputs[0]
    shape = [sc.ctx.size(d) for d in x.dims]
    kept = np.ones(shape, dtype=bool)
    if "physical_index" in op.attrs:
        axis = op.attrs["physical_index"][0]
        index = next(m.ix.ids for m in path if isinstance(m.ix, t.Gat))
        k = _feature_axis(x, axis)
        if k is None:
            raise _unsupported(op, f"an index on executed axis {axis}, which is not one of its features")
        mask = np.zeros(shape[k], dtype=bool)
        mask[index] = True
        kept &= mask.reshape([-1 if a == k else 1 for a in range(len(shape))])
    elif op.attrs.get("select"):
        layout = x.physical_layout
        if layout is not None and tuple(layout[len(layout) - len(x.dims):]) != x.dims:
            raise _unsupported(op, f"{x.name}'s features are not its trailing axes in {layout}")
        for move in path:
            ix = move.ix
            if not isinstance(ix, t.Aff):
                continue
            k = [l for l in move.args[0].labels if l.sort == t.FEATURE].index(ix.axis)
            start, stop = ix.lo[2][2], ix.hi[1][2]
            mask = np.zeros(shape[k], dtype=bool)
            mask[round(start * shape[k]):round(stop * shape[k])] = True        # `run`'s rounding
            kept &= mask.reshape([-1 if a == k else 1 for a in range(len(shape))])
    elif sc.ctx.numel(op.output.dims) != kept.size:
        raise _unsupported(op, f"{sc.ctx.numel(op.output.dims)} output features for {kept.size} input ones "
                                    "without a recorded selection (`select`): `run` does not execute it")
    if kept.all():
        return None
    if np.count_nonzero(kept) != sc.ctx.numel(op.output.dims):
        raise _unsupported(op, f"keeps {np.count_nonzero(kept)} features for an output of "
                                    f"{sc.ctx.numel(op.output.dims)}")
    return kept.reshape(-1)


def rotation(op, sc, axis):
    from dataclasses import replace

    from ..step_constants import StepRule, gaussian_read
    # a rotation preserves the sum of squares; it differs between positions, so a shared gradient does not stay shared
    def backward(g):
        # a pair (i, i + d/2) of one scale rotates into that scale exactly; two scales mix by position-dependent
        # angles, no fixed profile
        pairs = None if g.profile is None else g.profile.reshape(-1, 2, sc.ctx.size(axis.dim) // 2)
        if pairs is not None and not np.allclose(pairs[:, 0], pairs[:, 1]):
            raise UnsupportedFirstStepError(op.kind, op, "rotated pairs of different gradient scales "
                                                           "(`Stat.profile`): their mix varies with the position")
        return (gaussian_read(sc, op.inputs[0], replace(g, share=0.0)),)
    return StepRule(backward)


def rotated_axis(out):
    """Two orthogonal coordinates read by a sine and cosine of the same angle."""
    match out:
        case t.Co(fn="add" | "sub", args=(
                t.Co(fn="mul", args=(t.Input() as x, t.Co(fn="cos", args=(angle,)))),
                t.Co(fn="mul", args=(t.Move(ix=t.Mod(axis=axis, out=target, shift=shift), args=(other,)),
                                     t.Co(fn="where", args=(pred, neg, sine)))))):
            if (other is x and axis == target and shift == ("floordiv", axis, 2)
                    and isinstance(sine, t.Co) and sine.fn == "sin" and sine.args == (angle,)
                    and isinstance(neg, t.Co) and neg.fn == "neg" and neg.args == (sine,)
                    and isinstance(pred, t.Pred) and pred.pred == ("<", axis, ("floordiv", ("size", axis), 2))):
                return axis
    return None


def window_rows(defn, op, x, size):
    """Read the activation factor of the parameter adjoint, one row per window and group."""
    from types import SimpleNamespace
    from .run import interpret
    gradient = diff.adjoint(defn).get(None)
    # The parameter cotangent is the output signal contracted against the entire patch,
    # including the final radix combining tap axes into storage order.
    window = gradient.args[1] if isinstance(gradient, t.Ein) else None
    frames = [] if window is None else [a.ix for a in t.walk(window)
                                        if isinstance(a, t.Move) and isinstance(a.ix, t.Aff) and a.ix.tap]
    if not frames or any(f.axis == t.UNPLACED for f in frames):
        return f"{op.output.name}: no convolution's spatial attributes recorded"
    rank = len(frames)
    channels = math.prod(map(size, op.inputs[0].dims))
    if x.dim() != 2 + rank or x.shape[1] != channels:
        return (f"{op.output.name}: its recorded input {tuple(x.shape)} is not laid out (batch, {channels} channels, "
                f"*{rank} spatial axes)")
    if frames[0].mode == "zeros" and op.attrs["spatial"].get("padding") == "same":
        return "padding 'same' is not read"
    groups = math.prod(map(size, op.param.group_dims))
    if channels % groups:
        return f"{channels} channels do not split into {groups} groups"
    patches = interpret(t.Defn(window, None), op, [x.detach().double()], None, SimpleNamespace(size=size))
    # batch, [group], channel, positions, tap
    return patches.reshape(x.shape[0], groups, channels // groups, -1, patches.shape[-1]).permute(
        0, 3, 1, 2, 4).reshape(-1, groups, channels // groups * patches.shape[-1])
