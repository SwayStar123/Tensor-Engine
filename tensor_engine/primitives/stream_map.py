"""stream_map: the stream that is its input 0 continues at its input 1, a map of it applied in every block.

``x = N(x + f(x))``: post-norm (N a norm with a gain and a bias), nGPT's trailing normalisation. The stream stays one stream:
the adds that follow update it and the map's ops lie in its repeated block (`roles.blocks`).

Read as the residual ``x + (N(x) - x)``, whose branch the exponents cannot form (a difference of equal scales): the
map keeps the stream's scale (required both ways), a stream change passes through it once, and the changes its own
parameters' updates build, one write per block, add over depth as a residual's (`rules.depth_coherence`). Both are
upper bounds given `TRANSPORT`; `roles.maps_stream` says which maps are admitted, `roles.adjacent_maps` that two
never meet.
"""
from __future__ import annotations

from .. import rulelang
from ..assumptions import Stated
from ..crossover import BaseCount
from ..errors import DerivationError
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
    "along a mapped stream x_k+1 = N_k(x_k + c f_k(x_k)) the products over the blocks of J_N (I + c J_f) are "
    "bounded uniformly in the depth, at init and after the updates: what a stream map's change rule reads (a stream "
    "change passes once; the maps' own writes add to an upper bound). Proved for the admitted maps "
    "(`roles.maps_stream`: one normaliser at a uniform gain g, identities beside it, an update between any two): "
    "||J_N(y)|| = |N(y)| / |P y| exactly (P its centring, none for an RMS norm; the radial direction is contracted "
    "further, by eps / (s + eps)), so with no writes the product over the blocks telescopes to |x_L| / |P x_0|, the "
    "stream's last radius over its first, whatever the start. Pointwise ||J_N|| <= 1 + O(c) is false off the "
    "invariant sphere s = g^2 - eps (at g = 1, eps = 1/16, s = 1/4 it is 4 / sqrt 5); the telescoping product "
    "pays the transient once, not per block. With writes, ||prod|| <= (|x_L| / |P x_0|) prod_k (1 + c ||J_f_k||) "
    "/ (1 - c |f_k| / |x_k|) (a mean RMS norms carry into the first LayerNorm costs |x| / |P x| there once, then "
    "O(c |f| / |x|) per block), bounded given c sum_k (||J_f_k|| + |f_k| / |x_k|) = O(1): derived at c = L^-1 "
    "with Theta(1) branches at init; stated below it (alpha < 1: the bound by norms grows as e^(L^(1 - alpha)), "
    "independent branch Jacobians would compose as a CLT sum, not proved) and through training. Trained gains "
    "gamma and biases beta: the shipped decay shrinks a gain uniformly (gamma_t = g (1 - lr wd)^t, lr wd constant "
    "in depth), which keeps the telescoping exact around the decayed gain; the optimizer's own steps add per block "
    "a factor (max gamma / min gamma)(1 + |beta| / |x|), beta before N or after it. Stated: the blocks' gain "
    "spreads and relative biases sum to O(1) over the blocks (with per-entry steps at most K lr, as sign-like "
    "steps are, O(K t lr L / gamma_t) after t steps, O(1) at an lr falling as 1/L), the gains stay above their "
    "floor (gamma_t^2 > eps, which keeps the scale); and attainment (a later normaliser erases a write's radial "
    "part)")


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
        found = maps_stream(graph, value, stream)
        if found is None:
            raise ValueError(f"{name}: {value.name} is not the stream {stream.name} mapped in its own coordinates by "
                             "one normaliser at a uniform positive gain above its eps floor (`roles.maps_stream`)")
        return graph._op(StreamMap.kind, (stream, value), stream.dims, name, stream=start.name, map=found,
                         depth=of(start.producer).stream_depth(start.producer))

    def upstream_stated(self, op, d, optimizer):
        """`TRANSPORT`, carried by the parameters whose changes pass through the map (`premise_reach`); the stream
        itself needs none. Refused where it meets another map (`roles.adjacent_maps`): the composition is unproved."""
        from ..roles import NORMALISER, adjacent_maps
        if op.inputs[1] is op.inputs[0]:
            return ()
        if op.attrs["map"] == NORMALISER and adjacent_maps(d.graph, op):
            raise DerivationError(f"{op.output.name}: stream maps with no update between them (one map split over "
                                  "two stream_map calls, or the block's last and the next block's first) compose "
                                  "to a map `stream_map.TRANSPORT` does not bound")
        return (TRANSPORT,)

    def premise_reach(self, op, graph):
        """The stream after its block's last update: every write into the stream reaches the map, those after it
        through the next block."""
        from ..roles import blocks
        return (blocks(graph)[graph.stream_of(op.output).name].output,)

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
