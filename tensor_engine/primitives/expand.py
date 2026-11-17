"""expand: repeat x's features into more copies (e.g. grouped-query attention's shared key / value heads, a vector
broadcast over heads, a residual stream copied into n streams).

Which input dim each output dim copies is the op's ``sources`` (an input index, or None for a new axis of copies; an
output dim larger than its source repeats each feature, as torch.repeat_interleave), from the builder's ``new``: never
read from the dims, which may coincide (e.g. as many kv heads as copies of each)."""
from __future__ import annotations

from .. import lineage, rulelang
from ..assumptions import UNCORRELATED_COPY_GRADIENTS
from ..graph import Dim, Graph, Tensor
from ..lipschitz import UNIT_BOUND, OpBound, extent
from ..rulelang import DX, G, X, Flag, Sub, Var, claim, pick, present
from .base import (ANY, FEATURES, KEPT, MOVES_COORDINATES, POSITION_WISE, Accumulation, Dependence, Primitive, Sums,
                   backward_coherence, own_first, passes, rescaled)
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
    # their gradients have a common part at training scale, else a CLT sum of mean-zero copies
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
        from dataclasses import replace

        from ..step_constants import StepRule, gaussian_read, scaled
        copies = sc.ctx.numel(op.output.dims) / sc.ctx.numel(op.inputs[0].dims)
        coherent = op.output.name in sc.coherent
        # the gradient of a feature sums over its copies' gradients (claim BROADCAST_BACKWARD_SUM): read coherent,
        # K^2 ms of the same entries (the derivation's `Assumptions.init_coherent`: identical copies, or an upper bound,
        # `sc.bounded`), else mean-zero copies taken uncorrelated, K ms (at any count: a fixed K's constant rests on it
        # too), read Gaussian
        def backward(g):
            if copies == 1:
                return (g,)
            if sc.reads(op.inputs[0], g) and (not coherent or op.output.name in sc.bounded):
                sc.state(sc.bounded[op.output.name] if coherent else UNCORRELATED_COPY_GRADIENTS)
            if coherent:
                return (scaled(g, copies),)
            return (gaussian_read(sc, op.inputs[0], replace(g, rms=g.rms * copies ** 0.5)),)
        return StepRule(backward, abs_mean=xs[0].abs, kurt=xs[0].kurt, inherit=True)      # claim EXPAND_FORWARD: the same entries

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
