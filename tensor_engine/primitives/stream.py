"""stream: starts a residual stream through ``depth`` repeated blocks; its output is the stream at a typical layer."""
from __future__ import annotations

from ..exponents import Mono
from ..graph import Graph, Tensor
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import Dependence, Primitive, Sums, rescaled


def stream_updates(stream: Tensor, graph) -> list:
    """The ops updating ``stream`` (a stream start's output), in graph order."""
    from . import of
    return [o for o in graph.ops if of(o).stream_role == "update" and graph.stream_of(o.output) is stream]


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
