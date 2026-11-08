"""expand: repeat x's features into more copies (e.g. grouped-query attention's shared key / value heads, a vector
broadcast over heads, a residual stream copied into n streams).

Which input dim each output dim copies is the op's ``sources`` (an input index, or None for a new axis of copies; an
output dim larger than its source repeats each feature, as torch.repeat_interleave): given by the builder's ``new``
(the frontend's axis provenance), else read from the dims (`copy_map`)."""
from __future__ import annotations

from .. import rulelang
from ..graph import Dim, Graph, Tensor
from ..lipschitz import UNIT_BOUND, OpBound, extent
from ..rulelang import DX, G, X, Flag, Sub, Var, claim, pick, present
from .base import (KEPT, MOVES_COORDINATES, POSITION_WISE, Accumulation, Dependence, Primitive, Sums,
                   backward_coherence, own_first, rescaled)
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
    def expand(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, new: tuple[int, ...] | None = None) -> Tensor:
        """Repeat x's features into more copies (e.g. key/value heads shared by several query heads
        in grouped-query attention). The gradient then sums over the copies. ``new``: the output axes that are new axes
        of copies, the others repeating x's in order (default: read from the dims, `copy_map`)."""
        sources = copy_map(x.dims, dims) if new is None else placed_sources(len(x.dims), len(dims), new)
        return graph._op(Expand.kind, (x,), dims, name, sources=tuple(sources))

    def capture_law(self, op, laws, scales):
        return laws[0]

    # ----- theory --------------------------------------------------------------------------------------------------
    # the gradient of a repeated feature sums over its copies (claims.BROADCAST_BACKWARD_SUM): coherently where the
    # copies' gradients have a common part at training scale, as a CLT sum otherwise (and at init)
    rule_set = rulelang.RuleSet(
        "expand", forward=claim("EXPAND_FORWARD", x=X), delta=present("EXPAND_FORWARD", x=DX),
        backward=(pick(claim("BROADCAST_BACKWARD_SUM", copies=Sub(Var("output_size"), Var("input_size")),
                                  mean=G, noise=G), Flag("copy_common")),))
    claims = rule_set.claims()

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

    def copy_flow(self, op, copies):
        """The axes the input is copied along (new axes of the output), besides the inputs' own; a name also naming a
        kept dim is not one (a copy set's name means identical along every dim of that name)."""
        axes = self.copy_axes(op)
        kept = {d.name for j, d in enumerate(op.output.dims) if j not in axes}
        return super().copy_flow(op, copies) | (frozenset(op.output.dims[j].name for j in axes) - kept)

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
        from dataclasses import replace

        from ..step_constants import StepRule
        copies = sc.ctx.numel(op.output.dims) / sc.ctx.numel(op.inputs[0].dims)
        # the gradient of a feature sums over its copies' gradients, taken independent (a random linear map's rows differ per
        # copy): ms times the copies (claim BROADCAST_BACKWARD_SUM, the independent part)
        def backward(g):
            return (g if copies == 1 else replace(g, rms=g.rms * copies ** 0.5, abs_mean=None, kurt=3.0),)
        return StepRule(backward, abs_mean=xs[0].abs, kurt=xs[0].kurt, inherit=True)      # claim EXPAND_FORWARD: the same entries

    def limit(self, op, model, xs, layer, name):
        # a fixed linear map (new axes of copies, repeated entries); a growing axis repeated by a fixed ratio repeats
        # particles, and the backward sum over those copies is the array's own. A growing axis of copies of fixed-size
        # features (shared key heads copied to every query head, whether a new axis or a repeat of a fixed kv dim) is
        # summed over its n coordinates in the backward: base * mean for an even gradient, sqrt(n) x rms for one that is
        # odd under a source (`Tape._summed`)
        dims_in = op.inputs[0].dims
        copies = tuple(d for d, src in zip(op.output.dims, op.attrs["sources"])
                       if src is None or (model.layout.grows(d) and not model.layout.grows(dims_in[src])))
        return model.linear_map(op, xs[0], model.fn(op), name, sums=copies)


def copy_map(in_dims: tuple, out_dims: tuple) -> list:
    """For each output dim, the index of the input dim it repeats, or None for a new axis of copies: matched from the
    right, an output dim is the input dim's own (the same `Dim`) or at the same place from the right (repeated, e.g.
    kv heads -> query heads); otherwise it is new (e.g. (d,) -> (n, d), (kv,) -> (kv, group))."""
    out: list = [None] * len(out_dims)
    i = len(in_dims) - 1
    for j in range(len(out_dims) - 1, -1, -1):
        if i >= 0 and (out_dims[j] is in_dims[i] or j == i):
            out[j] = i
            i -= 1
    if i >= 0:
        raise ValueError(f"expand: no copy map from {in_dims} to {out_dims}")
    return out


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
