"""stream_map: the stream that is its input 0 continues at its input 1, a map of it applied in every block.

``x = N(x + f(x))``: post-norm (N a norm with a gain and a bias), nGPT's trailing normalisation. The stream stays one
stream: the adds that follow update it and the map's ops lie in its repeated block (`roles.blocks`).

Read as the residual ``x + (N(x) - x)``, whose branch the exponents cannot form (a difference of equal scales): the
map keeps the stream's scale (required both ways), a stream change passes through it once, and the changes its own
parameters' updates build, one write per block, add over depth as a residual's (`rules.depth_coherence`). Both are
upper bounds given `defn.fold.TRANSPORT`; `roles.maps_stream` says which maps are admitted, `roles.map_refusal` that
two never meet.
"""
from __future__ import annotations

from ..exponents import Mono, mono_max
from ..graph import DENSE, Graph, Tensor
from ..objectives import CROSS_ENTROPY
from ..defn import fold, rules as exponents
from ..defn import pointwise, term
from .base import (Dependence, DepthShare, Primitive, Sums, rescaled)
from .residual import SUMMED_BOUND

def _expression(stream, value, depth=None):
    return term.Fold(value.labels, value, stream, depth)


class StreamMap(Primitive):
    kind = "stream_map"
    rule_set, assumes, _ = exponents.declare(kind, exponents.summary(fold.through, 2))
    sums_operands = False
    unit_constant = False
    equivariant = True
    stream_role = "update"

    builders = ("stream_map",)

    def defn(self, op):
        stream, value = pointwise.inputs(op)
        out = _expression(stream, value, op.attrs["depth"])
        return term.Defn(out, lambda xs, w, ctx: xs[1])

    sums = Sums.NONE  # executes no sum: at init it adds nothing

    @staticmethod
    def stream_map(graph: Graph, stream: Tensor, value: Tensor, name: str) -> Tensor:
        """Continue ``stream`` at ``value``, a function of it computed in every block (``x = norm(x + f(x))``)."""
        from . import of
        from ..roles import maps_stream
        graph._same(stream, value)
        start = graph.stream_of(stream)
        found = maps_stream(graph, value, stream)
        if found is None:
            raise ValueError(f"{name}: {value.name} is not the stream {stream.name} mapped in its own coordinates by "
                             "one normaliser at a uniform positive gain above its eps floor (`roles.maps_stream`)")
        return graph._op(StreamMap.kind, (stream, value), stream.dims, name, stream=start.name, map=found,
                         depth=of(start.producer).stream_depth(start.producer))

    def premise_reach(self, op, graph):
        """The stream after its block's last update: every write into the stream reaches the map, those after it
        through the next block."""
        from ..roles import blocks
        return (blocks(graph)[graph.stream_of(op.output).name].output,)

    def depth_share(self, op, derivation):
        """The changes the L maps' own parameters build, summed as the rule sums them; none at init."""
        stream, value = op.inputs
        own = derivation.own[value.name]
        dxs = [None, own]
        _, changes = self.depth_rules(op, derivation, dxs)
        _, one_changes = self.depth_rules(op, derivation, dxs, one_block=True)
        return DepthShare(stream, () if own is None else (value,), derivation.forward[value.name],
                          mono_max(one_changes) if one_changes else None, None,
                          mono_max(changes) if changes else None,
                          "not derived: the map's write x -> T(x) - x is a difference of equal scales", SUMMED_BOUND)

    def capture_law(self, op, laws, scales):
        return laws[1]

    def rescaling(self, op):
        return rescaled(op, {1: 1})

    def carried(self, op):
        return (op.inputs[1],)

    def value_preserving_inputs(self, op):
        return (1,)

    def held_coordinates(self, op, held):
        return held

    def entry_tail(self, op, tails):
        return tails[1]

    def dependence(self, op):
        return Dependence()

    def init_parity(self, op, xs, sweep):
        return xs[1]

    def odd_slots(self, op):
        return (1,)

    def limit(self, op, model, xs, layer, name):
        return xs[1]

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, powered_seeds
        base = {"in": 8, "d_model": 64, "d_ff": 128, "out": 8}
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, axes=("depth",), optimizers=("adam",), kwargs=(
            ("base", base), ("ratios", (1, 2, 4, 8)), ("base_depth", {"stream": 2}), ("seq", 1), ("batch", 4),
            ("seeds", powered_seeds(10))))


def conformance_graph(weights: bool = False, gain: bool = True, bias: bool = True) -> Graph:
    """A post-norm stack: two ReLU MLP branches per block, each added to the stream and followed by a LayerNorm on the
    stream itself (with a ``gain``, a ``bias``); the branch multiplier is derived. The matrices are frozen unless
    ``weights``, so only the in-stream parameters step: beside the matrices' updates theirs are too small to measure
    at these depths."""
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in, encoding=DENSE), d, "W_e"), "ln_e", kind="layer", gain=False)
    h = g.stream(h, "stream", depth=Mono.of(depth=1))
    for k in (1, 2):
        branch = g.linear(g.act(g.linear(h, d_ff, f"W_a{k}"), "relu", name=f"act{k}"), d, f"W_b{k}")
        h = g.residual(h, branch, f"res{k}")
        mapped = g.norm(h, f"ln{k}", kind="layer", gain=gain)
        h = g.stream_map(h, g.bias(mapped, f"b{k}") if bias else mapped, f"map{k}")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    if not weights:
        g.freeze(*(name for name in g.params if name.startswith("W")))
    return g
