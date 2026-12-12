"""expand: repeat x's features into more copies (e.g. grouped-query attention's shared key / value heads, a vector
broadcast over heads, a residual stream copied into n streams).

Which input dim each output dim copies is the op's ``sources`` (an input index, or None for a new axis of copies; an
output dim larger than its source repeats each feature, as torch.repeat_interleave), from the builder's ``new``: never
read from the dims, which may coincide (e.g. as many kv heads as copies of each)."""
from __future__ import annotations


from ..defn import term
from .. import lineage, rulelang
from ..assumptions import UNCORRELATED_COPY_GRADIENTS
from ..graph import Dim, Graph, Tensor
from ..lipschitz import UNIT_BOUND, OpBound, extent
from ..rulelang import DX, G, X, Flag, Sub, Var, claim, pick, present
from .base import (first_order, ANY, FEATURES, KEPT, MOVES_COORDINATES, SHIFTS, Accumulation, BaseValue, Dependence,
                   Primitive, backward_coherence, own_first, passes, rescaled)
from .dependence import Gather


class Expand(BaseValue, Gather, Primitive):
    kind = "expand"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    equivariant = True
    affine = True

    def permutes(self, op, axis):
        """Not along a repeat (an output axis repeating another input axis's features): permuting one side alone."""
        x, out = op.inputs[0].dims, op.output.dims
        return super().permutes(op, axis) and not any(i is not None and out[j] != x[i] and axis in (out[j].name, x[i].name)
                       for j, i in enumerate(op.attrs["sources"]))

    def repeats(self, op, i, k):
        x, out = op.inputs[0].dims, op.output.dims
        return tuple(j for j, src in enumerate(op.attrs["sources"]) if src == k and out[j] != x[k])

    builders = ("expand",)

    def base_value(self, op, bases, graph):
        """Its input's: every entry is copied equally often (the copies correlated); along a new axis of copies their
        mean is the input itself. A dim the output holds twice names no one axis: no mean over it."""
        if bases[0] is None:
            return None
        x, out = op.inputs[0].dims, op.output.dims
        pairs = [(d, i) for d, i in zip(out, op.attrs["sources"]) if out.count(d) == 1]
        new = {d for d, i in pairs if i is None and d not in x}
        kept = {d for d, i in pairs if i is not None and d == x[i] and d in bases[0].mean_over}    # carried, not repeated
        return bases[0]._replace(centred=frozenset(), mean_over=frozenset(new | kept))

    def sum_rule(self, op, d):
        """The gradient's sum over the copies, as the backward rule reads it."""
        g = d.grad.get(op.output.name)
        if g is None:
            return ()
        x = op.inputs[0]
        copies = op.output.size - x.size        # exponents: the output's size over the input's
        summed, = self.backward(op, [d.trained(x.name)], g, None, None, d.assumptions)
        _, stated = backward_coherence(d)
        return (Accumulation("copies gradient", copies, summed - g, stated, forward=False),)

    @staticmethod
    def expand(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, *, new: tuple[int, ...]) -> Tensor:
        """Repeat x's features into more copies (e.g. key/value heads shared by several query heads
        in grouped-query attention). The gradient then sums over the copies. ``new``: the output axes that are new axes
        of copies, the others repeating x's in order."""
        sources = tuple(placed_sources(len(x.dims), len(dims), new))
        for j, i in enumerate(sources):
            if i is not None:
                check_repeat(f"expand {name}", x.dims[i], dims[j], x.dims[i].base_size, dims[j].base_size)
        return graph._op(Expand.kind, (x,), dims, name, sources=sources)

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
        # copies within a position: a shift the same at every feature, or at every position (along the keys), stays
        # one; with one input entry per position every change is one
        single = FEATURES in out and all(d.extent == 1 for d in op.inputs[0].dims)
        return [passes(out, SHIFTS | {FEATURES}) | ({ANY} if single else set())]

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

    def validate_shape(self, op, ctx) -> None:
        x = op.inputs[0].dims
        for j, i in enumerate(op.attrs["sources"]):
            if i is not None:
                out = op.output.dims[j]
                check_repeat(f"expand {op.output.name}", x[i], out, ctx.size(x[i]), ctx.size(out))

    def defn(self, op):
        def execute(xs, w, ctx):
            return expand_copies(xs[0], op.attrs["sources"], op.output.dims, ctx.size)

        features = term.features(op.inputs[0].dims)
        lead = term.leading(op.inputs[0])
        out = term.Input(lead + features, 0)
        for j, (src, dim) in enumerate(zip(op.attrs["sources"], op.output.dims)):
            if src is not None and features[src].dim == dim:
                continue
            axis = term.feature(dim, f":out{j}")
            at = j + len(lead)
            left, right = out.labels[:at], out.labels[at:]
            if src is None:
                out = term.move((*left, axis, *right), term.Bc(axis, dim), out)
            else:
                source = features[src]
                copy = term.Label(f"copy{j}", term.FEATURE, count=dim.size - source.dim.size)
                copies = term.Bc(copy, ("floordiv", dim, source))
                out = term.move((*left, source, copy, *right[1:]), copies, out)
                out = term.move((*left, axis, *right[1:]), term.Radix((source, copy), (axis,)), out)
        return term.Defn(out, execute)

    def predict(self, op, xs, ctx):
        return xs[0]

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


def check_repeat(where: str, source: Dim, out: Dim, have: int | None, want: int | None) -> None:
    """Refuse an output dim that is not whole repeats of its source, by exponents and by known extents."""
    if not source.size.le(out.size):
        raise ValueError(f"{where}: {out} ({out.size}) grows slower than its source {source} ({source.size})")
    if None not in (have, want) and want % have:
        raise ValueError(f"{where}: {out} ({want}) is not a multiple of its source {source}'s size ({have})")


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
