"""expand: repeat x's features into more copies (e.g. grouped-query attention's shared key / value heads, a vector
broadcast over heads, a residual stream copied into n streams).

Which input dim each output dim copies is the op's ``sources`` (an input index, or None for a new axis of copies; an
output dim larger than its source repeats each feature, as torch.repeat_interleave), from the builder's ``new``: never
read from the dims, which may coincide (e.g. as many kv heads as copies of each)."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import lineage, rulelang
from ..errors import KernelRefused
from ..along import ALONG_ENTRIES, INDEPENDENT, Along, fixed_size, structured
from ..assumptions import UNCORRELATED_COPY_GRADIENTS
from ..graph import Dim, Graph, Tensor
from ..lipschitz import UNIT_BOUND, OpBound, extent
from ..rulelang import DX, G, X, Flag, Sub, Var, claim, pick, present
from .base import (ANY, FEATURES, KEPT, MOVES_COORDINATES, POSITION_WISE, Accumulation, Dependence, Primitive, Sums,
                   UnsupportedFirstStepError, backward_coherence, own_first, passes, rescaled)
from .dependence import Gather


class Expand(Gather, Primitive):
    kind = "expand"
    sums = Sums.DECLARED
    equivariant = True
    affine = True

    def axis_links(self, op):
        x, out = op.inputs[0].dims, op.output.dims      # an axis copying its input's own dim (a repeat is not)
        return [[("out", j), ("in", 0, i)] for j, i in enumerate(op.attrs["sources"])
                if i is not None and out[j] == x[i]]

    builders = ("expand",)

    def position_map(self, op):
        return POSITION_WISE  # copies features within a position

    def sum_rule(self, op, d):
        """The gradient's sum over the copies, as the backward rule reads it."""
        g = d.grad.get(op.output.name)
        if g is None:
            return ()
        x = op.inputs[0]
        copies = op.output.size - x.size        # exponents: the output's size over the input's
        summed, = self.backward(op, [d.trained(x.name)], g, None, None, d.assumptions)
        _, stated = backward_coherence(d)
        return (Accumulation("copies gradient", copies, summed - g, stated),)

    def local_along(self, op, dim, index):
        x = op.inputs[0]
        if dim not in x.dims or dim not in op.output.dims:
            return False
        return op.attrs["sources"][op.output.dims.index(dim)] == x.dims.index(dim)   # not repeated

    def output_layout(self, op):
        x = op.inputs[0]
        layout = x.physical_layout
        if layout is None or len(layout) < len(x.dims):
            return None
        if x.dims and layout[-len(x.dims):] != x.dims:
            return None
        prefix = layout[:-len(x.dims)] if x.dims else layout
        return (*prefix, *op.output.dims)

    @staticmethod
    def expand(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, *, new: tuple[int, ...]) -> Tensor:
        """Repeat x's features into more copies (e.g. key/value heads shared by several query heads
        in grouped-query attention). The gradient then sums over the copies. ``new``: the output axes that are new axes
        of copies, the others repeating x's in order."""
        return graph._op(Expand.kind, (x,), dims, name, sources=tuple(placed_sources(len(x.dims), len(dims), new)))

    def capture_law(self, op, laws, scales):
        return laws[0]

    def lineage(self, op, ins, sweep):
        # x's pieces, the new axes copies of them; an axis larger than its source repeats it
        linked = {link[0][1] for link in self.axis_links(op)}
        sources = op.attrs["sources"]
        return lineage.copied(ins[0], sources, frozenset(j for j, i in enumerate(sources) if i is not None) - linked)

    # ----- theory --------------------------------------------------------------------------------------------------
    # the gradient of a repeated feature sums over its copies (claims.BROADCAST_BACKWARD_SUM): coherently where it is
    # read so at init (`Assumptions.init_coherent`: identical copies, or an upper bound, `provenance.CopySum.bound`) or
    # their gradients have a common part at training scale, else a CLT sum of uncorrelated copies
    rule_set = rulelang.RuleSet(
        "expand", forward=claim("EXPAND_FORWARD", x=X), delta=present("EXPAND_FORWARD", x=DX),
        backward=(pick(claim("BROADCAST_BACKWARD_SUM", copies=Sub(Var("output_size"), Var("input_size")), mean=G,
                             noise=G), Flag("copy_common"), (UNCORRELATED_COPY_GRADIENTS,),
                       Sub(Var("output_size"), Var("input_size"))),))
    claims = rule_set.claims()

    def invariance(self, op, out, copies):
        # a copied shift stays the same at every feature; with one input entry per position every change is one
        single = FEATURES in out and all(d.extent == 1 for d in op.inputs[0].dims)
        return [passes(out, {FEATURES}) | ({ANY} if single else set())]

    def hidden_after(self, op, hidden):
        return KEPT                         # copies feature entries only: each (query, key) keeps its entries

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # copies

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its input's entries copied

    def own_gains(self, op):
        return own_first(MOVES_COORDINATES)

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def copy_flow(self, op, copies, shared):
        """The new axes the input is copied along, and those copying (or repeating: groups of equal slices) an input
        axis it is a copy along."""
        return frozenset(j for j, i in enumerate(op.attrs["sources"])
                         if i is None or i in copies[0])

    def exact_quantities(self, op):
        return ("forward", "delta")     # copies; the gradient sums over them

    def copy_axes(self, op, repeated=False):
        ins, outs = op.inputs[0].dims, op.output.dims
        return tuple(j for j, src in enumerate(op.attrs["sources"])
                     if src is None or (repeated and outs[j] is not ins[src]))

    def lipschitz(self, op, xs, weight, ctx):
        # every feature copied equally often: a slot's RMS, largest entry and key sums are kept, its l1 norm multiplied
        x = xs[0]
        copies = extent(ctx, op.output.dims) / extent(ctx, op.inputs[0].dims)
        k = {n: copies if n == "l1" else UNIT_BOUND for n in (x.norm, *x.also)}
        return OpBound((x.norm,), (k[x.norm],), k[x.norm] * x.size, x.norm, keys=x.keys,
                       also={n: k[n] * b for n, b in x.also.items()})

    def run(self, op, xs, w, ctx):
        return expand_copies(xs[0], op.attrs["sources"], op.output.dims, ctx.size)

    def predict(self, op, xs, ctx):
        return xs[0]

    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule, gaussian_read, varies
        copies = sc.ctx.numel(op.output.dims) / sc.ctx.numel(op.inputs[0].dims)
        coherent = op.output.name in sc.coherent
        x, size = xs[0].along, fixed_size(op.inputs[0].dims, sc.ctx)
        entries = _fixed_map(op, sc.ctx)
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
            # else independent ones add in mean square, those along fixed axes as their covariance says, read Gaussian;
            # its radial share follows from g_in . c = g . x
            if copies == 1:
                return (g,)
            if g.along is None and repeats and not coherent:
                raise UnsupportedFirstStepError(self.kind, op, "copies along fixed axes whose gradients' correlation "
                                                "is not derived (a rule that derives none read a correlated gradient)")
            if sc.reads(op.inputs[0], g) and (not coherent or op.output.name in sc.bounded):
                sc.state(sc.bounded[op.output.name] if coherent else UNCORRELATED_COPY_GRADIENTS)
            if coherent:
                out = replace(g, rms=g.rms * copies, along=None)
            elif projects and g.radial != 1.0:
                out = _projected(op, g, x, entries, repeats, size, sc.ctx.numel(op.output.dims), copies)
            elif g.along is None or g.along.cov is None:
                out = replace(g, rms=g.rms * copies ** 0.5, along=None if structured(g.along) else INDEPENDENT)
            else:
                summed = np.zeros((size, size))
                for k in entries.T:                 # each index of the axes copied into growing ones: its own entries
                    gathered = np.zeros((len(entries), size))
                    gathered[np.arange(len(entries)), k] = 1.0
                    summed += gathered.T @ g.along.second(len(entries)) @ gathered
                per = float(np.mean(np.diag(summed)))
                growing = copies * size / entries.size      # the copies along growing axes, independent
                out = replace(g, rms=g.rms * math.sqrt(growing * per), along=Along(0.0, summed / per))
            if g.radial is None:
                radial = None
            elif out.rms > 0:
                radial = g.radial * copies * g.rms ** 2 / out.rms ** 2
            else:
                radial = 1.0
            return (gaussian_read(sc, op.inputs[0], replace(out, radial=radial)),)
        # copies along growing axes repeat each varying entry in a group (fixed-size inputs: their per-use mean square
        # scales every copy), so its statistic does not concentrate (`Stat.gated`, conservatively)
        return StepRule(backward, abs_mean=xs[0].abs, kurt=xs[0].kurt, inherit=True, structured=True, along=along,
                        gated=True if copied and varies(xs[0]) else None, atom=xs[0].atom,
                        row_atom=xs[0].row_atom)

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        # a fixed linear map (new axes of copies, repeated entries); a growing axis repeated by a fixed ratio repeats
        # particles, and the backward sum over those copies is the array's own. A growing axis of copies of fixed-size
        # features (shared key heads copied to every query head, whether a new axis or a repeat of a fixed kv dim) is
        # summed over its n coordinates in the backward: base * mean for an even gradient, sqrt(n) x rms for one that is
        # odd under a source (`Tape._summed`). A growing axis repeating another growing one carries its entries: their
        # sources vary along it (a segment, as a regroup's, `Layout.regrouped`), not a drop
        dims_in, grows = op.inputs[0].dims, model.layout.grows
        pairs = list(zip(op.output.dims, op.attrs["sources"]))
        copies = tuple(d for d, src in pairs if src is None or (grows(d) and not grows(dims_in[src])))
        repeats = tuple((frozenset({dims_in[src].name}), frozenset({d.name})) for d, src in pairs
                        if src is not None and grows(d) and grows(dims_in[src]) and d.name != dims_in[src].name)
        fn = model.fn(op)
        if op.inputs[0].physical_layout is None and xs[0].pairwise:
            axes, expected = ("B", "P", "K", *op.output.dims), ("B", "P", "K", *dims_in)
        else:
            axes, expected = model.map_axes(op, xs[0], name), None
        out = model.fixed_map(xs[0], fn, axes, name, sums=copies, expected_axes=expected, segments=repeats)
        if xs[0].mask is not None:
            out.mask = fn(xs[0].mask)
        return out

    def kernel(self, op, model, xs, layer, name):
        """The input's rows copied (a fixed repeat gathers rows; a growing axis repeated by a fixed ratio repeats
        particles, its coordinates' law unchanged and its families lifted: `Recursion.repeated`); a random tensor
        along a new growing axis is refused (its coordinates would be identical, not i.i.d.)."""
        x, plan = xs[0], Copies(op, model, name)
        if x.exp is None:
            return model.zero(plan.out_axes)
        if x.grow is not None and plan.new_grow:
            raise KernelRefused(f"{name}: a random tensor copied along the new growing axis {plan.new_grow[0].name}: "
                                "its coordinates there are identical, not independent")
        if x.grow is None and model.shaped(plan.in_axes)[0] is not None:
            raise KernelRefused(f"{name}: a deterministic tensor over a growing axis: no kernel map")
        grow, sizes = model.shaped(plan.out_axes)
        out = x.gather(plan.row_maps(model)[0], plan.out_axes, sizes, grow)
        if plan.repeat_grow and plan.repeat_grow[1] > 1 and x.grow is not None:
            return model.repeated(out, x.grow, plan.repeat_grow[1])
        return out

    def kernel_backward(self, op, model, xs, g, layer):
        """The gradient summed over the copies: a new growing axis by its mean, a repeated growing axis by the sum of
        its repeats' independent coordinates, fixed copies exactly."""
        name = f"{op.output.name}@{layer}"
        plan = Copies(op, model, name)
        grow_in, sizes = model.shaped(plan.in_axes)
        if g.exp is None:
            return [None if op.inputs[0].producer is None else model.zero(plan.in_axes)]
        if g.grow is None and model.shaped(plan.out_axes)[0] is not None:
            raise KernelRefused(f"{name}: a deterministic gradient over a growing axis: no kernel map")
        if plan.new_grow:
            g = model.reduce(g, tuple(a for a in g.axes if a != plan.new_grow[0]))
        if plan.repeat_grow:
            out_dim, copies = plan.repeat_grow
            axes = tuple(grow_in if a == out_dim else a for a in g.axes)
            g = model.summed_copies(g, axes, copies) if copies > 1 else replace(g, axes=axes, grow=grow_in)
        summed = plan.row_maps(model)[1]
        back = None
        for column in summed:
            part = g.gather(column, plan.in_axes, sizes, grow_in)
            back = part if back is None else back + part
        return [None if op.inputs[0].producer is None else back]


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


def _fixed_map(op, ctx) -> np.ndarray | None:
    """(output fixed entry, index of the input fixed axes copied into growing output axes) -> the flattened input entry
    over its fixed axes (None: more entries than `along.ALONG_ENTRIES`)."""
    x, out, sources = op.inputs[0].dims, op.output.dims, op.attrs["sources"]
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


def placed_sources(n_in: int, n_out: int, new: tuple[int, ...]) -> list:
    """The sources of an expand whose new axes of copies are the output axes ``new``: the others repeat the input's
    axes in order."""
    if n_out - len(set(new)) != n_in or any(not 0 <= j < n_out for j in new):
        raise ValueError(f"expand: new axes {new} do not take {n_in} input axes to {n_out}")
    kept = iter(range(n_in))
    return [None if j in new else next(kept) for j in range(n_out)]


def expand_copies(x, sources: tuple, out_dims: tuple, size):
    """The executed expand of x (batch, positions, *input dims) to (batch, positions, *out_dims) (``sources``: each
    output dim's input index, None for a new axis): new axes are inserted and every axis repeated
    (torch.repeat_interleave) up to its output size (``size``: a dim's executed size)."""
    lead = x.dim() - sum(src is not None for src in sources)
    for j, src in enumerate(sources):
        if src is None:
            x = x.unsqueeze(lead + j)
    for j, d in enumerate(out_dims):
        have, want = x.shape[lead + j], size(d)
        if have != want:
            if want % have:
                raise ValueError(f"expand: {out_dims[j]} ({want}) is not a multiple of its input's size ({have})")
            x = x.repeat_interleave(want // have, dim=lead + j)
    return x


class Copies:
    """An expand's copying on the tape: its axes, what is new or repeated (a fixed ratio each), and the row maps."""

    def __init__(self, op, model, name: str):
        self.sources = op.attrs["sources"]
        self.in_dims, self.out_dims = op.inputs[0].dims, op.output.dims
        self.in_axes, self.out_axes = model.axes(op.inputs[0]), model.axes(op.output)
        if self.in_axes != ("B", "P", *self.in_dims) or self.out_axes != ("B", "P", *self.out_dims):
            raise KernelRefused(f"{name}: copies of a tensor in a non-canonical physical layout: no kernel map")
        self.new_grow, self.repeat_grow, self.ratio = [], None, {}
        for j, (d, src) in enumerate(zip(self.out_dims, self.sources)):
            if src is None:
                if model.grows(d):
                    self.new_grow.append(d)
                continue
            have, want = self.in_dims[src], d
            if model.grows(have) != model.grows(want):
                raise KernelRefused(f"{name}: the axis {have.name} repeated into {want.name}, "
                                    f"{'growing' if model.grows(want) else 'fixed'} from "
                                    f"{'growing' if model.grows(have) else 'fixed'}: no kernel map")
            sizes = [model.size(a) for a in (have, want)]
            if sizes[1] % sizes[0]:
                raise KernelRefused(f"{name}: {want.name} ({sizes[1]}) is not a multiple of {have.name} ({sizes[0]}) "
                                    "at the base shape: the expand does not run there")
            self.ratio[j] = sizes[1] // sizes[0]
            if model.grows(want):
                self.repeat_grow = (want, self.ratio[j])

    def row_maps(self, model) -> tuple:
        """(per output row, the input row it copies; per input row, the output rows summed into it) over the rows
        left by each side's growing axis."""
        out_grow, in_grow = model.shaped(self.out_axes)[0], model.shaped(self.in_axes)[0]
        out_rows = [a for a in self.out_axes if a != out_grow]
        in_rows = [a for a in self.in_axes if a != in_grow]
        grid = np.indices([model.size(a) for a in out_rows]).reshape(len(out_rows), -1)
        coords = {}
        for a, index in zip(out_rows, grid):
            if isinstance(a, str):
                coords[a] = index
            elif self.sources[self.out_dims.index(a)] is not None:
                j = self.out_dims.index(a)
                coords[self.in_dims[self.sources[j]]] = index // self.ratio[j]
        in_sizes = [model.size(a) for a in in_rows]
        target = np.ravel_multi_index([coords[a] for a in in_rows], in_sizes)
        return target, np.argsort(target, kind="stable").reshape(math.prod(in_sizes), -1).T
