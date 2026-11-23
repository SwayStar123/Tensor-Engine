"""stream_map: the stream that is its input 0 continues at its input 1, a map of it applied in every block.

``x = T(x + f(x))``: post-norm (T a norm with a gain and a bias), a post-activation ResNet. The stream stays one
stream: the adds that follow update it and the map's ops lie in its repeated block (`roles.blocks`).

Read as the residual ``x + (T(x) - x)``, whose branch the exponents cannot form (a difference of equal scales):
* the map keeps the stream's scale (required both ways), and at init leaves a mapped stream as it is (`NEAR_IDENTITY`);
* a stream change passes through it once (the stream already holds it; one it amplified fails its row against the
  stream's change);
* the changes its own parameters' updates build are one write per block, summed over depth as a residual's
  (`rules.depth_coherence`). That sum being O(1) keeps each block's grown map within L^-1 of the identity.
Its parameters' copy deviations pass unsummed.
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

NEAR_IDENTITY = Stated(
    "stream map near identity",
    "at init a stream's map T is idempotent up to 1 + O(1/L): T(T(x) + f) = T(x) + f to that order for a branch f of "
    "the block's size (a norm at unit gain and zero bias, relu), so its L applications do not compound. Not checked: "
    "the exponents see only that it keeps the stream's scale, and a fixed factor c != 1 per block would act as c^L")


class StreamMap(Primitive):
    kind = "stream_map"
    first_step_profile = CARRIES  # `Stat.profile`: the identity on the map's value
    layout_preserving = True
    equivariant = True
    affine = True
    elementwise = True
    stream_role = "update"
    assumes = (NEAR_IDENTITY,)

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
        if not maps_stream(value, stream):
            raise ValueError(f"{name}: {value.name} is not the stream {stream.name} mapped in its own coordinates "
                             "(`roles.maps_stream`)")
        return graph._op(StreamMap.kind, (stream, value), stream.dims, name, stream=start.name,
                         depth=of(start.producer).stream_depth(start.producer))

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
    ``weights``: beside their updates the in-stream parameters' are too small to measure at these depths."""
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")

    def norm(x, k):
        y = g.norm(x, f"ln{k}", kind="layer", gain=gain)
        return g.bias(y, f"b{k}") if bias else y

    h = g.stream(norm(g.linear(g.input("x", d_in, encoding=DENSE), d, "W_e"), "_e"), "stream", depth=Mono.of(depth=1))
    for k in (1, 2):
        branch = g.linear(g.act(g.linear(h, d_ff, f"W_a{k}"), "relu", name=f"act{k}"), d, f"W_b{k}")
        h = g.residual(h, branch, f"res{k}")
        h = g.stream_map(h, norm(h, k), f"map{k}")
    g.loss(g.linear(h, d_out, "W_out"))
    if not weights:
        g.freeze(*(name for name in g.params if name.startswith("W")))
    return g
