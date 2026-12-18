"""stream: starts a residual stream through ``depth`` repeated blocks; its output is the stream at a typical layer."""
from __future__ import annotations

import math

from ..exponents import Mono
from ..graph import Graph, Tensor
from ..netsor import Identity
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import Dependence, Primitive, Sums, rescaled


KEPT_SHARE = 0.5        # the share of its start's mean square a premised stream keeps (`defn.retention.start`)


def stream_updates(stream: Tensor, graph) -> list:
    """The ops updating ``stream`` (a stream start's output), in graph order."""
    from . import of
    return [o for o in graph.ops if of(o).stream_role == "update" and graph.stream_of(o.output) is stream]


def spread_bounded(t: Tensor, axis, graph) -> bool:
    """Whether the spread invariant along ``axis`` (claims.STREAM_MEAN_RETENTION: E S <= n (n - 1) E||mean||^2, one K
    for every mixing over that axis) holds at ``t`` under the premises its base rests on: exact copies along it (S = 0,
    the base case), or the output of an update of a stream every update of which keeps a premised share along it
    (`defn.retention.update`: each block keeps the invariant) and whose own start holds it (by induction over its blocks
    and the update's prefix of them). Those shares are premised, so ``t``'s only base is its premised one, resting on
    their premises (`premised_base`), which a stream started from it inherits."""
    from .. import copies
    from . import of
    if axis in t.dims and t.dims.index(axis) in copies.exact_axes(graph).get(t.name, frozenset()):
        return True
    if t.producer is None or of(t.producer).stream_role != "update":
        return False
    stream = graph.stream_of(t)
    from ..defn.retention import update
    return (all((step := update(o)) is not None and step.spread_axis is axis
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


def _expression(x, depth=None):
    return term.Fold(x.labels, x, x, depth)


class Stream(Primitive):
    kind = "stream"
    rule_set, assumes, _ = exponents.declare(kind, exponents.identity(),
                                            forward_homogeneity="forwardPrim_stream_homogeneous")
    sums_operands = False
    unit_constant = False
    equivariant = True
    stream_role = "start"
    keeps_writes = False        # a residual stream: each block adds into it

    builders = ("stream",)

    def defn(self, op):
        x, = pointwise.inputs(op)
        out = _expression(x, op.attrs["depth"])
        return term.Defn(out, lambda xs, w, ctx: xs[0], origins=(0,))

    sums = Sums.NONE  # starts a stream; its blocks' writes are summed by the stream's update ops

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

    def netsor(self, op, ctx):
        return Identity()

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

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def odd_slots(self, op):
        return (0,)                         # linear in x

    def limit(self, op, model, xs, layer, name):
        return xs[0]

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
