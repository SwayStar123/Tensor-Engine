"""stream: starts a residual stream through ``depth`` repeated blocks; its output is the stream at a typical layer."""
from __future__ import annotations

import math

from .. import provenance, rulelang
from ..exponents import Mono
from ..graph import SUMMED, Dim, Graph, Tensor
from ..lipschitz import scaled
from ..netsor import Identity
from ..index_maps import position_wise
from .base import (first_order, AT_LEAST, CARRIES, EXACT, PREMISED, Base, BaseValue, Dependence, InitRows,
                   KeepsStreamMoment, Premise, Primitive, Sums, own_first, rescaled, same_axes)
from .base import ForwardSum


KEPT_SHARE = 0.5        # the share of its start's mean square a premised stream keeps (`Stream.base_value`)


def stream_updates(stream: Tensor, graph) -> list:
    """The ops updating ``stream`` (a stream start's output), in graph order."""
    from . import of
    return [o for o in graph.ops if of(o).stream_role == "update" and graph.stream_of(o.output) is stream]


def spread_bounded(t: Tensor, axis, graph) -> bool:
    """Whether the spread invariant along ``axis`` (claims.STREAM_MEAN_RETENTION: E S <= n (n - 1) E||mean||^2, one K
    for every mixing over that axis) holds at ``t`` under the premises its base rests on: exact copies along it (S = 0,
    the base case), or the output of an update of a stream every update of which keeps a premised share along it
    (`premised_retention`: each block keeps the invariant) and whose own start holds it (by induction over its blocks
    and the update's prefix of them). Those shares are premised, so ``t``'s only base is its premised one, resting on
    their premises (`premised_base`), which a stream started from it inherits."""
    from .. import copies
    from . import of
    if axis in t.dims and t.dims.index(axis) in copies.exact_axes(graph).get(t.name, frozenset()):
        return True
    if t.producer is None or of(t.producer).stream_role != "update":
        return False
    stream = graph.stream_of(t)
    return (all(isinstance(of(o), KeepsStreamMoment) and of(o).retains_along(o) is axis
                for o in stream_updates(stream, graph))
            and spread_bounded(stream.producer.inputs[0], axis, graph))


def _largest_bound(rhos: tuple, blocks: int) -> float | None:
    """The largest h found by bisection (from below: it holds there) with prod_i rho_i(h)^blocks >= `KEPT_SHARE`
    (rho_i None: no share holds); None where even h = 0 keeps less."""
    def holds(h):
        found = [rho(h) for rho in rhos]
        return None not in found and math.prod(found) ** blocks >= KEPT_SHARE
    if not holds(0.0):
        return None
    low, high = 0.0, 1.0
    while holds(high):
        low, high = high, 2 * high
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if holds(middle) else (low, middle)
    return low


class Stream(InitRows, BaseValue, Primitive):
    kind = "stream"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: the identity
    layout_preserving = True
    equivariant = True
    affine = True
    elementwise = True
    stream_role = "start"
    keeps_writes = False        # a residual stream: each block adds into it

    def keeps_entries(self, op):
        return True         # its input, the stream's start

    def axis_links(self, op):
        return same_axes(op, [0])

    builders = ("stream",)

    sums = Sums.NONE  # starts a stream; its blocks' writes are summed by the stream's update ops

    def count_dims(self, op):
        return (Dim(SUMMED, op.attrs["depth"]),)

    def forward_sums(self, op):
        return (ForwardSum("depth", op.attrs["depth"], False, None),)      # the stream at a typical layer: its blocks' writes

    def index_map(self, op):
        return position_wise(op)

    @staticmethod
    def stream(graph: Graph, x: Tensor, name: str, depth: Mono) -> Tensor:
        """Start a residual stream that runs through ``depth`` repeated blocks (e.g. ``Mono.of(depth=1)``).

        The graph describes ONE representative block: the residual adds that follow are
        each repeated ``depth`` times. The stream tensor stands for the stream at a typical
        layer; its change per step is the change accumulated over all layers.
        """
        return graph._op(Stream.kind, (x,), x.dims, name, depth=depth)

    def capture_law(self, op, laws, scales):
        return laws[0]  # the blocks' writes join at `capture.input_laws`

    # ----- theory: the identity (the stream's accumulated change is the solver's) -----------------------------------
    rule_set = rulelang.identity("stream", forward_homogeneity="forwardPrim_stream_homogeneous")

    def netsor(self, op, ctx):
        return Identity()

    def base_value(self, op, bases, graph):
        """At least its start's where every update keeps the stream's mean square (`keeps_stream_moment`): by
        induction over the layers each typical layer's is; centred, and its mean's moment kept, where every update
        keeps them. Else, where every update keeps a share rho_i(h) of it per block under a premise bounding a
        quantity by h (`premised_retention`: each keeps the spread invariant), over the base build's L blocks the
        product of rho_i(h)^L is at least `KEPT_SHARE` up to H*, the largest such h (bisection): a lower bound
        sqrt(KEPT_SHARE) times the start's, `PREMISED` on |quantity| <= H* (`Premise`), for a start whose spread the
        invariant bounds (`spread_bounded`); with no base block count, none."""
        from . import of
        if graph is None or bases[0] is None:
            return None
        updates = stream_updates(op.output, graph)
        rules = [of(o) if isinstance(of(o), KeepsStreamMoment) else None for o in updates]
        base = bases[0]
        for o, rule in zip(updates, rules):
            base = None if rule is None or base is None else rule.keeps_stream_moment(o, base)
        if base is not None:
            return base._replace(side=AT_LEAST, lower=None) if base.side in (EXACT, AT_LEAST) else None
        shares, base = [], bases[0]
        for o, rule in zip(updates, rules):
            share = None if rule is None else rule.premised_retention(o, base)
            if share is None:
                return None
            shares.append(share)
            base = share.kept
        blocks = graph.base_depths.get(op.output.name)
        if blocks is None or not all(spread_bounded(op.inputs[0], s.axis, graph) for s in shares):
            return None
        bound = _largest_bound(tuple(s.rho for s in shares), blocks)
        if bound is None:
            return None
        lower = base.value * math.sqrt(KEPT_SHARE)
        return Base(lower, PREMISED, lower, mean_over=base.mean_over,
                    premises=frozenset(Premise(s.check, s.source, bound) for s in shares))

    def stream_depth(self, op):
        return op.attrs["depth"]

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # the identity (`rescaling.gauges` ties the start to its block's output)

    def carried(self, op):
        return op.inputs

    def value_preserving_inputs(self, op):
        return (0,)                         # its input

    def held_coordinates(self, op, held):
        return held                         # each entry where it was

    def dependence(self, op):
        return Dependence()     # the identity

    def own_gains(self, op):
        return own_first()

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def init_rows(self, op, over, rows):
        """Over a fixed number of blocks: its input's floor where every update of the stream keeps it (an induction over
        the blocks, each layer's step the representative block's: the other layers' draws are other atoms). A growing
        depth has none: the writes' failure probabilities add up along it."""
        if provenance.count_grows(op.attrs["depth"]):
            return None
        graph = rows.d.graph
        updates = [o.output for o in stream_updates(op.output, graph)]
        return rows.kept(op.output, over, rows.of(op.inputs[0], over), updates)

    def odd_slots(self, op):
        return (0,)                         # linear in x

    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        return scaled(xs[0])

    def constants(self, op, step):
        return step.constants[0]

    def run(self, op, xs, w, ctx):
        return xs[0]

    def predict(self, op, xs, ctx):
        return xs[0]

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        return StepRule(lambda g: (g,), abs_mean=xs[0].abs, kurt=xs[0].kurt, inherit=True,     # the identity
                        structured=True, along=xs[0].along)

    def limit(self, op, model, xs, layer, name):
        return xs[0]

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
