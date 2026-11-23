"""stream_map: the stream that is its input 0 continues at its input 1, a map of it applied in every block.

``x = T(x + f(x))``: post-norm (T a norm with a gain and a bias), a post-activation ResNet, a trailing retraction. The
stream stays one stream: the adds that follow update it and the map's ops lie in its repeated block (`roles.blocks`).

Read as the residual ``x + (T(x) - x)``, whose branch the exponents cannot form (a difference of equal scales):
* the map keeps the stream's scale (required both ways);
* a stream change passes through it once, and the changes its own parameters' updates build, one write per block, add
  over depth as a residual's (`rules.depth_coherence`): upper bounds given `TRANSPORT`, which every parameter upstream
  of the map carries. `roles.maps_stream` admits only maps whose own factor of it is derived or stated (`RANGE`).
Its parameters' copy deviations and a noise of its own are refused, not summed.
"""
from __future__ import annotations

from .. import rulelang
from ..assumptions import Stated
from ..crossover import BaseCount
from ..exponents import Mono, mono_max
from ..graph import DENSE, Graph, Tensor
from ..lipschitz import OpBound, const
from ..rulelang import NOTHING, Attr, Cat, Change, Do, G, If, Input, Require, Str, StrIn, Sum, SumGains
from .base import CARRIES, POSITION_WISE, Dependence, DepthShare, OwnGains, Primitive, Sums, rescaled, same_axes
from .residual import SUMMED_BOUND

STREAM, VALUE, DEPTH = Input(0), Input(1), Attr("depth")
KEEPS_SCALE = "the map {name} of a stream keeps its scale (the stream at a typical layer is at its start's)"
OWN = StrIn(Str("channel"), ("shared", "local"))        # built by the map's own parameters' updates

TRANSPORT = Stated(
    "stream map transport",
    "along a mapped stream x_k+1 = T_k(x_k + c f_k(x_k)) the products of the blocks' Jacobians J_T (I + c J_f) are "
    "bounded uniformly in the depth, at init and after the updates: what a stream map's change rule reads (a stream "
    "change passes once; the maps' own writes add to an upper bound). The map's own factor is derived: a normaliser "
    "at a uniform gain has Jacobian norm 1 / sigma, kills the mean and radial parts and pins its output's scale, the "
    "gains' and biases' spread over the blocks being the rule's own depth sum; a retraction has norm at most 1. "
    "Stated: the branches' Jacobians stay bounded on average over the blocks through training (c L avg ||J_f|| = "
    "O(1)), and attainment (a later normaliser erases a write's mean and radial parts)")
RANGE = Stated(
    "stream map range",
    "a map with no normaliser at a uniform gain (a rectifier; a gain drawn per entry) is non-expansive but pins no "
    "scale: that the mapped stream stays on the map's range, so its scale is not lost over the blocks, is stated")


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
        transport = maps_stream(graph, value, stream)
        if transport is None:
            raise ValueError(f"{name}: {value.name} is not the stream {stream.name} mapped in its own coordinates by "
                             "normalisers and retractions (`roles.maps_stream`)")
        return graph._op(StreamMap.kind, (stream, value), stream.dims, name, stream=start.name, transport=transport,
                         depth=of(start.producer).stream_depth(start.producer))

    def upstream_stated(self, op, d, optimizer):
        from ..roles import STATED
        return (TRANSPORT,) + ((RANGE,) if op.attrs["transport"] == STATED else ())

    rule_set = rulelang.RuleSet(
        "stream_map",
        forward=Do(Require(VALUE, KEEPS_SCALE, bound=STREAM), Do(Require(STREAM, KEEPS_SCALE, bound=VALUE), VALUE)),
        delta=Cat(Change(0), If(OWN, Sum(SumGains(DEPTH, Str("depth_how")), Change(1)), Change(1))),
        backward=(NOTHING, G))              # the stream is read through the map alone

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

    def entry_tail(self, op, tails):
        return tails[1]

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
    g.loss(g.linear(h, d_out, "W_out"))
    if not weights:
        g.freeze(*(name for name in g.params if name.startswith("W")))
    return g
