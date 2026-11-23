"""stream_map: the stream that is its input 0 continues at its input 1, a map of it applied in every block.

A block may transform its stream beside writing branches into it: ``x = T(x + f(x))`` (post-norm: T a norm with a
gain and a bias; a post-activation ResNet: T an activation). The op's output is the map's value; the stream stays one
stream, so the adds that follow are its updates and the map's ops lie in its repeated block (`roles.blocks`).

Read as the residual ``x + (T(x) - x)`` whose branch the exponents cannot form (a difference of equal scales): the map
keeps the stream's scale (required both ways: the stream at a typical layer is at its start's), a stream change
passes through it once (not summed: the map of a change the stream already holds; one it amplified would compound
over the blocks, which its row against the stream's change refuses), and the changes its own parameters' updates
build are one write per block, summed over depth as a residual's (`rules.depth_coherence`). That sum being O(1)
bounds each block's grown map within L^-1 of the identity, so the grown maps do not compound either. Only those
changes are summed: a map keeps the stream's coordinates and draws no noise (`roles.maps_stream`), and its
parameters' deviations along a copy axis pass unsummed.
"""
from __future__ import annotations

from .. import rulelang
from ..crossover import BaseCount
from ..exponents import Mono
from ..graph import DENSE, Graph, Tensor
from ..lipschitz import OpBound, const
from ..rulelang import NOTHING, Attr, Cat, Change, Do, G, If, Input, Require, Str, StrIn, Sum, SumGains
from .base import CARRIES, POSITION_WISE, Dependence, OwnGains, Primitive, Sums, rescaled, same_axes

STREAM, VALUE, DEPTH = Input(0), Input(1), Attr("depth")
KEEPS_SCALE = "the map {name} of a stream keeps its scale (the stream at a typical layer is at its start's)"
OWN = StrIn(Str("channel"), ("shared", "local"))        # built by the map's own parameters' updates


class StreamMap(Primitive):
    kind = "stream_map"
    first_step_profile = CARRIES  # `Stat.profile`: the identity on the map's value
    layout_preserving = True
    equivariant = True
    affine = True
    elementwise = True
    stream_role = "update"

    def axis_links(self, op):
        return same_axes(op, [0, 1])

    builders = ("stream_map",)

    sums = Sums.NONE  # the map's own writes are summed by its change rule; at init it adds nothing

    def position_map(self, op):
        return POSITION_WISE

    @staticmethod
    def stream_map(graph: Graph, stream: Tensor, value: Tensor, name: str) -> Tensor:
        """Continue ``stream`` at ``value``, a function of it computed in every block (``x = norm(x + f(x))``)."""
        from . import of
        from ..roles import maps_stream
        graph._same(stream, value)
        start = graph.stream_of(stream)
        if value is stream or not maps_stream(value, stream):
            raise ValueError(f"{name}: {value.name} is not the stream {stream.name} mapped in its own coordinates "
                             "(`roles.maps_stream`)")
        return graph._op(StreamMap.kind, (stream, value), stream.dims, name, stream=start.name,
                         depth=of(start.producer).stream_depth(start.producer))

    rule_set = rulelang.RuleSet(
        "stream_map",
        forward=Do(Require(VALUE, KEEPS_SCALE, bound=STREAM), Do(Require(STREAM, KEEPS_SCALE, bound=VALUE), VALUE)),
        delta=Cat(Change(0), If(OWN, Sum(SumGains(DEPTH, Str("depth_how")), Change(1)), Change(1))),
        backward=(NOTHING, G))              # the stream is read through the map alone

    def base_counts(self, op, graph):
        start = graph.stream_of(op.output).name
        return (BaseCount("depth", f"blocks of stream {start}", op.attrs["depth"], graph.base_depths.get(start)),)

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

    def dependence(self, op):
        return Dependence()

    def own_gains(self, op):
        return OwnGains(lambda xs, y, a: (None, a.one))

    def forward_zero(self, op, z, pz):
        return z[1]

    def backward_zero(self, op, z, pz):
        return [True, False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[1]

    def init_parity(self, op, xs, sweep):
        return xs[1]

    def odd_slots(self, op):
        return (1,)

    def lipschitz_layouts(self, op):
        return True

    def lipschitz(self, op, xs, weight, ctx):
        return OpBound(("rms", "rms"), (const(0.0), const(1.0)), xs[1].size_in("rms"))

    def constants(self, op, step):
        return step.constants[1]

    def run(self, op, xs, w, ctx):
        return xs[1]

    def predict(self, op, xs, ctx):
        return xs[1]

    def first_step(self, op, xs, y, sc):
        from dataclasses import replace
        from ..step_constants import StepRule
        return StepRule(lambda g: (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0), g), abs_mean=xs[1].abs,
                        kurt=xs[1].kurt, inherit=True, structured=True, along=xs[1].along)

    def limit(self, op, model, xs, layer, name):
        return xs[1]

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, powered_seeds
        base = {"in": 8, "d_model": 64, "d_ff": 128, "out": 8}
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, axes=("depth",), optimizers=("adam",), kwargs=(
            ("base", base), ("ratios", (1, 2, 4, 8)), ("base_depth", {"stream": 2}), ("seq", 1), ("batch", 4),
            ("seeds", powered_seeds(10))))


def conformance_graph() -> Graph:
    """A post-norm stack: two ReLU MLP branches per block, each added to the stream and followed by a LayerNorm with a
    gain and a bias on the stream itself; the branch multiplier is derived."""
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding=DENSE), d, "W_e")
    h = g.stream(g.bias(g.norm(h, "ln_e", kind="layer"), "b_e"), "stream", depth=Mono.of(depth=1))
    for k in (1, 2):
        branch = g.linear(g.act(g.linear(h, d_ff, f"W_a{k}"), "relu", name=f"act{k}"), d, f"W_b{k}")
        h = g.residual(h, branch, f"res{k}")
        h = g.stream_map(h, g.bias(g.norm(h, f"ln{k}", kind="layer"), f"b{k}"), f"map{k}")
    g.loss(g.linear(h, d_out, "W_out"))
    return g
