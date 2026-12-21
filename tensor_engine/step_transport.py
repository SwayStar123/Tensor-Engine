"""First-step statistics through an index map (`defn.entry_map.EntryMap`): a regroup or permutation keeps the entries'
law, a selection keeps the selected entries' and pads the gradient with zeros (`Stat.profile`), a position selection
restricts the uses and scatters the signals back, a copy sums its copies' gradients (claims `EXPAND_FORWARD`,
`BROADCAST_BACKWARD_SUM`, `SELECT_BACKWARD_SCATTER`)."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .along import ALONG_ENTRIES, INDEPENDENT, Along, structured
from .assumptions import UNCORRELATED_COPY_GRADIENTS
from .defn.entry_map import EntryMap
from .step_constants import (GAUSSIAN_FIXED, GAUSSIAN_ROWS, UNPROJECTED, Stat, StepRule, gaussian_read, restrict_gradient, varies,
                             with_profile)
from .use_kernels import Uses


def refused(op, reason):
    from .primitives.base import UnsupportedFirstStepError
    return UnsupportedFirstStepError(op.kind, op, reason)


def _gather(index, columns: int) -> np.ndarray:
    """The 0/1 matrix of a map: row i has its one entry at column ``index[i]``."""
    m = np.zeros((len(index), columns))
    m[np.arange(len(index)), index] = 1.0
    return m


def _zero_mean(op, g: Stat):
    if g.along is not None and g.along.mean:
        raise refused(op, "a gradient of nonzero mean along the fixed axes, whose mean through the map is not derived")


def _gated(op, source: Stat):
    """Copies along growing axes repeat each varying entry in a group (fixed-size inputs: their per-use mean square
    scales every copy), so the statistic does not concentrate (`Stat.gated`, conservatively); a growing output axis the
    input lacks (a fixed-ratio repeat of a growing axis counts); only a broadcast of the op's term copies (a regroup
    that splits a growing axis does not)."""
    from .primitives import of
    if not of(op).copy_axes(op, repeated=True):
        return None
    copied = bool({d for d in op.output.dims if d.size.powers} - set(op.inputs[0].dims))
    return True if copied and varies(source) else None


def fixed_entries(emap: EntryMap, x_dims, y_dims) -> np.ndarray | None:
    """(output fixed entry, copy) -> the flattened input entry over its fixed axes, ``copy`` ranging over the distinct
    maps the growing output axes give (an input fixed axis copied into a growing one: one per index); None where the
    map does not factor into fixed and growing axes or has more entries than `along.ALONG_ENTRIES`."""
    grows_in, grows_out = [bool(d.size.powers) for d in x_dims], [bool(d.size.powers) for d in y_dims]
    flat = np.arange(math.prod(emap.inputs)) if emap.features is None else emap.features
    at = np.stack(np.unravel_index(flat, emap.inputs)).reshape(len(emap.inputs), *emap.outputs)
    out_fixed = [j for j, g in enumerate(grows_out) if not g]
    out_grow = [j for j, g in enumerate(grows_out) if g]
    ahead = np.transpose(at, [0, *(1 + j for j in out_fixed), *(1 + j for j in out_grow)])
    rows = math.prod(emap.outputs[j] for j in out_fixed)
    ahead = ahead.reshape(len(emap.inputs), rows, -1)
    if any((ahead[i] != ahead[i][:1]).any() for i, g in enumerate(grows_in) if g):
        return None             # a growing input axis read at a coordinate that depends on a fixed output one
    flat = np.zeros(ahead.shape[1:], dtype=np.int64)
    for i, g in enumerate(grows_in):
        if not g:
            flat = flat * emap.inputs[i] + ahead[i]
    columns = np.unique(flat, axis=1)
    return None if columns.size > ALONG_ENTRIES else columns


def _forward_along(x: Stat, entries, size: int, repeats: bool) -> Along | None:
    """The output's second moments along its fixed axes (claim EXPAND_FORWARD): the same entries, so the input's at the
    entries each output entry reads (those copied into growing axes: averaged over the axes' indices)."""
    identity = entries is not None and np.array_equal(entries, np.arange(size)[:, None])
    if x.along is None or identity or (x.along.cov is None and not repeats):
        return x.along
    if entries is None or x.along.mean is None:
        return None
    second = x.along.second(size)
    return Along(x.along.mean, np.mean([(m := _gather(k, size)) @ second @ m.T for k in entries.T], axis=0)
                 - x.along.mean ** 2)


def _projected(op, g, x, entries, repeats, size: int, coordinates: int, copies: float):
    """The input gradient of fixed entries c copied along growing axes, x = c (x) 1, under g = h - a (h . x^) x^ of
    radial share q = (1 - a)^2 (h of covariance C over the entries): N [C - a (C P + P C) + a^2 tr(C P) P] with
    P = E[c^ c^T] read at the ratio of expectations S_c / tr S_c (exact for a deterministic direction)."""
    if g.radial is None or g.along is None or x is None or x.mean is None or repeats or entries.shape[1] != 1:
        raise refused(op, "a gradient orthogonal to copies along growing axes whose orthogonality, correlation or "
                           "copied direction is not derived")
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


def _copies(sc, op, source: Stat, emap: EntryMap) -> StepRule:
    """Output entries that read input entries more than once: the gradient of an entry sums its copies' gradients
    (claim BROADCAST_BACKWARD_SUM): read coherent, K^2 s^2 (the derivation's `Assumptions.init_coherent`: identical
    copies, or an upper bound, `sc.bounded`), else independent ones add in mean square, those along fixed axes as their
    covariance says, read Gaussian. Its radial share follows from g_in . c = g . x: g's times K s^2 / out.rms^2, exactly
    g's (``kept``) where the copies' gradients add in mean square, out.rms^2 = K s^2 (independent copies, or unrepeated
    entries)."""
    x_dims, y_dims, to = op.inputs[0].dims, op.output.dims, op.inputs[0]
    copies = math.prod(emap.outputs) / math.prod(emap.inputs)
    coherent = op.output.name in sc.coherent
    entries = fixed_entries(emap, x_dims, y_dims)
    size = math.prod(n for n, d in zip(emap.inputs, x_dims) if not d.size.powers)
    repeats = entries is None or any(len(np.unique(k)) < len(k) for k in entries.T)
    along = _forward_along(source, entries, size, repeats)
    # an input of fixed axes only, copied along growing ones: the sum over the copies is the gradient's projection on
    # the copied direction, which a gradient orthogonal to the output loses (`_projected`)
    projects = not any(d.size.powers for d in x_dims)     # K > 1: a copy

    def backward(g):
        if sc.reads(to, g) and op.output.name not in sc.examined:
            raise refused(op, "copies at a site `provenance.copy_sums` did not examine, read by a trained gradient: "
                              "whether their gradients coincide is not derived")
        if g.along is None and repeats and not coherent:
            raise refused(op, "copies along fixed axes whose gradients' correlation is not derived (a rule that "
                               "derives none read a correlated gradient)")
        if sc.reads(to, g) and (not coherent or op.output.name in sc.bounded):
            sc.state(sc.bounded[op.output.name] if coherent else UNCORRELATED_COPY_GRADIENTS)
        if coherent:
            out, kept = replace(g, rms=g.rms * copies, along=None), False
        elif projects and g.projected:
            out, kept = _projected(op, g, source.along, entries, repeats, size, math.prod(emap.outputs), copies), False
        elif g.along is None or g.along.cov is None:
            _zero_mean(op, g)
            out = replace(g, rms=g.rms * copies ** 0.5, along=None if structured(g.along) else INDEPENDENT)
            kept = True
        else:
            if entries is None:
                raise refused(op, "a gradient covariance along copies whose map over the fixed axes is not a product")
            kept = not repeats
            second = g.along.second(len(entries))
            summed = sum((m := _gather(k, size)).T @ second @ m for k in entries.T)   # each index of the axes copied
            # into growing ones: its own entries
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
        return (gaussian_read(sc, to, out),)
    return StepRule(backward, abs_mean=source.abs, kurt=source.kurt, inherit=True, structured=True, along=along,
                    gated=_gated(op, source))


def _features(op, emap: EntryMap):
    """The gradient through a selection of features: the entries it keeps, the others padded with zeros (claim
    SELECT_BACKWARD_SCATTER), as the coordinates' mean squares (`Stat.profile`)."""
    f, entries = emap.features, math.prod(emap.inputs)

    def features(g):
        if f is None or (g.profile is None and len(f) == entries):
            return g                        # a regroup, or a permutation of entries of one law
        if g.score_rows is not None:
            raise refused(op, "a score gradient's row moments under a feature selection")
        ms = np.zeros(entries)              # the scatter: n ms(input) = m ms(output)
        ms[f] = 1.0 if g.profile is None else g.profile
        return with_profile(g, ms)
    return features


def _regroup(op, source: Stat, emap: EntryMap) -> StepRule:
    """Each output entry reads its own input entry. Independent entries of one mean stay so, selected or regrouped
    (their order along fixed axes is not composed: a covariance is not derived); g . x = g_out . y keeps the radial
    share; a regroup or selection of i.i.d. Gaussian entries keeps them so, a fixed statistic's groups are not kept."""
    features = _features(op, emap)

    def backward(g):
        _zero_mean(op, g)
        return (replace(features(g), along=None if structured(g.along) else INDEPENDENT),)
    return StepRule(backward, abs_mean=source.abs, kurt=source.kurt, inherit=True, structured=True,
                    along=None if structured(source.along) else source.along,
                    row=GAUSSIAN_ROWS if source.row == GAUSSIAN_ROWS else None, gated=_gated(op, source))


def _positions(sc, op, source: Stat, emap: EntryMap) -> StepRule:
    """A position selection (repeated indices allowed): the selected positions' uses renormalised to unit mean variance,
    the signals scattered back onto the source axis (repeated indices accumulate)."""
    if source.positions is None:
        raise refused(op, "position selection needs first-step statistics with a concrete extent")
    features, selected = _features(op, emap), emap.positions
    selection = np.zeros((len(selected), source.positions))
    selection[np.arange(len(selected)), selected] = 1.0
    uses = sc.uses_of(source)
    within = uses.within[np.ix_(selected, selected)]
    scale = float(np.diag(within).mean())       # the selected positions' mean variance: renormalised to unit
    if scale <= 0:
        raise refused(op, "selected positions carry no variance")
    out_uses = Uses(within / scale, uses.across_matrix[np.ix_(selected, selected)] / scale)

    def backward(g):
        return (restrict_gradient(sc, features(g), lambda m: selection.T @ m @ selection, source.positions),)
    return StepRule(backward, abs_mean=source.abs * math.sqrt(scale), kurt=source.kurt, uses=out_uses,
                    positions=len(selected), rms=source.rms * math.sqrt(scale))


def moved_rule(sc, op, source: Stat, emap: EntryMap) -> StepRule:
    """The `StepRule` of an op whose output entries are its input's, placed by ``emap``."""
    f = emap.features
    reads = None if f is None else np.bincount(f, minlength=math.prod(emap.inputs))
    if reads is not None and reads.max() > 1:
        if emap.positions is not None:
            raise refused(op, "copies of features among selected positions: their joint law is not derived")
        if (reads != reads[0]).any():
            raise refused(op, "copies of unequal multiplicity, or of some entries and not others")
        return _copies(sc, op, source, emap)
    return _regroup(op, source, emap) if emap.positions is None else _positions(sc, op, source, emap)


def summed_rule(sc, op, source: Stat, reduced: tuple[int, ...]) -> StepRule:
    """The `StepRule` of y = the sum over the input dims at positions ``reduced`` (each output entry sums one group of m
    entries, the groups disjoint): independent zero-mean Gaussian entries (`Along` without covariance) sum to
    independent zero-mean Gaussian ones of m times the mean square; the gradient of every summed entry is its group's,
    identical along the summed axes (claim BROADCAST_BACKWARD_SUM's transpose), so its fixed-axes covariance is the
    output's broadcast. A summed growing axis carries a gradient identical along it, which no `Stat` field holds."""
    dims, ctx = op.inputs[0].dims, sc.ctx
    if any(dims[i].size.powers for i in reduced):
        raise refused(op, "a sum over a growing axis broadcasts its gradient identically along it, which no `Stat` "
                          "field carries")
    along = source.along
    if along is None or along.mean != INDEPENDENT.mean or along.cov is not None:
        raise refused(op, "a sum of entries that are not independent of mean zero along their fixed axes (`Along`): "
                          "the law of their sums is not derived")
    # Matching moments alone do not establish the Gaussian row law. Reject inconsistent statistics too.
    if (source.row not in (GAUSSIAN_FIXED, GAUSSIAN_ROWS) or source.abs_mean is not None or source.kurt != Stat.kurt
            or source.atom is not None or source.row_atom is not None):
        raise refused(op, "a sum needs a Gaussian law over the fixed axes and consistent moments: entries with their own "
                          "mean absolute value, kurtosis or atom are unsupported")
    fixed = [i for i, d in enumerate(dims) if not d.size.powers]
    shape = [ctx.size(dims[i]) for i in fixed]
    group = np.arange(math.prod(shape)).reshape(shape)       # the fixed entry of each fixed coordinate
    kept = [k for k, i in enumerate(fixed) if i not in reduced]
    out = np.moveaxis(group, [k for k in range(len(fixed)) if k not in kept], range(len(kept), len(fixed)))
    sums = out.reshape(-1, math.prod(shape[k] for k in range(len(fixed)) if k not in kept))
    m = sums.shape[1]
    group_of = np.zeros(sums.size, dtype=np.int64)
    group_of[sums] = np.arange(len(sums))[:, None]
    gather = _gather(group_of, len(sums))

    def backward(g):
        if g.profile is not None or g.score_rows is not None:
            raise refused(op, "a gradient with coordinate or score-row statistics through a sum")
        if m == 1 or g.along is None or g.along.mean is None:
            return (g if m == 1 else replace(g, along=None),)
        return (replace(g, along=Along(g.along.mean, gather @ g.along.second(len(sums)) @ gather.T
                                       - g.along.mean ** 2)),)
    return StepRule(backward, inherit=True, structured=True, along=INDEPENDENT,
                    rms=source.rms * math.sqrt(m), atom=None, row_atom=None, row=GAUSSIAN_FIXED)
