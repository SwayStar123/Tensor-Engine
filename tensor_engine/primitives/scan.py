"""Causal prefix scans along one physical axis: a prefix sum (cumsum) and a prefix product (cumprod)."""
from __future__ import annotations

from .. import provenance, rulelang
from ..assumptions import TRAINED_GAIN_READING
from ..exponents import Mono
from ..rulelang import (BOUNDED_CHANGE, DX, NOTHING, Absent, Attr, Case, Do, G, If, Need, Regime, Require, Str, StrIn,
                        Sum, SumGains, X)
from .base import (POSITION_WISE, Accumulation, Dependence, PositionMap, Primitive, Sums, backward_sum,
                   coupled_examples, gradient_formed, own_first, passes, rescaled)
from .position_reduce import INDEPENDENT_POSITIONS

SIZE = Need(Attr("size"), "attrs[size]")       # the scanned axis's extent: the count its last row sums
FN = Str("fn")


def _by_fn(prefix_sum, prefix_product) -> Case:
    return Case(FN, ((("sum",), prefix_sum), (("prod",), prefix_product)))


# A prefix sum's row q sums q + 1 entries, the last the whole extent: a position sum's law over that count
# (`position_reduce`; the extent fixed, the exponents pass); its backward is the reverse prefix sum of the gradients. A
# prefix product multiplies a fixed count of entries (the builder refuses a growing one), each bounded by an O(1)
# constant: row 0 is the first entry and every row at most it times a fixed power of the bound; its change and gradient
# are fixed sums of the input's change (the output's gradient) times bounded factors.
RULE_SET = rulelang.RuleSet(
    "scan",
    forward=Do(If(StrIn(FN, ("prod",)), Regime(0, "input"), NOTHING),
               _by_fn(Sum(X, SumGains(SIZE, "independent")), X)),
    delta=If(Absent(DX), NOTHING, _by_fn(Sum(DX, SumGains(SIZE, "aligned")), Do(Require(DX, BOUNDED_CHANGE), DX))),
    backward=(_by_fn(Sum(G, SumGains(SIZE, Str("gradient_coherence"))), G),))

# measured: docs/findings_log.md, 2026-11-06, "A readout after a prefix sum over a growing width ..."
GROWING_FEATURES = ("a readout's own init map reads the change of a prefix sum over a growing feature count about "
                    "n^1/2 below the aligned reading's Theta(1) (measured: the backprop alignment does not survive the "
                    "sum's non-orthogonal map), and no rule derives that alignment")


class Scan(Primitive):
    kind = "scan"
    builders = ("scan",)
    layout_preserving = True
    assumes = (INDEPENDENT_POSITIONS,)
    claims = ("EQUICORRELATED_SUM",)
    rule_set = RULE_SET

    sums = Sums.DECLARED

    @staticmethod
    def scan(graph, x, name, fn, axis, size, over=None):
        """``fn`` ("sum" or "prod") scanned along executor axis ``axis`` of extent ``size``: the feature dim ``over``,
        or (None) a position axis."""
        if fn not in ("sum", "prod"):
            raise ValueError(f"{name}: unknown scan {fn!r}")
        if size.powers and fn == "prod":
            raise ValueError(
                f"{name}: cumprod along an axis growing like {size}: a product of a growing number of O(1) factors "
                "is no power law of the count unless the factors are constrained (e.g. decays in (0, 1]), which "
                "no rule states")
        if size.powers and over is not None:
            raise ValueError(f"{name}: cumsum along the growing feature dim {over.name}: {GROWING_FEATURES}")
        if size.powers:
            parameters = graph._upstream_trainable_parameters((x,))
            if parameters:
                raise ValueError(f"{name}: prefix sum over a growing position count has reachable upstream "
                                 f"trainable parameters {', '.join(parameters)}; parameter-gradient position counts "
                                 "are not represented")
        counted = {} if over is not None else {"untracked_position_count": size}   # as `position_reduce`'s
        return graph._op(Scan.kind, (x,), x.dims, name, fn=fn, axis=axis, size=size, over=over, **counted)

    def stated(self, op, assumptions=None):
        return ((INDEPENDENT_POSITIONS,) if op.attrs["size"].powers else ()) + coupled_examples(op)

    def position_map(self, op):
        return PositionMap() if op.attrs["over"] is None else POSITION_WISE

    def local_along(self, op, dim, index):
        return op.attrs["over"] is not None and dim != op.attrs["over"]

    def sum_rule(self, op, d):
        if not op.attrs["size"].powers:
            return ()
        x, y, size = op.inputs[0].name, op.output.name, op.attrs["size"]
        trained = (TRAINED_GAIN_READING,) if d.delta.get(x) is not None else ()
        sums = (Accumulation("prefix sum", size, d.trained(y) - d.trained(x), self.stated(op) + trained),)
        return sums + ((backward_sum("prefix gradient", size, d),) if gradient_formed(op, d, 0) else ())

    def rescaling(self, op):
        return rescaled(op, {0: 1} if op.attrs["fn"] == "sum" else {})       # a sum is linear, a product is not

    def carried(self, op):
        return op.inputs if op.attrs["over"] is None else ()

    def dependence(self, op):
        return Dependence()     # its moments are not predicted (`predict` raises)

    def own_gains(self, op):
        return own_first("it mixes the entries along its axis, which hold other rows")

    def invariance(self, op, out, copies):
        return [passes(out)]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        # a product of q + 1 entries is odd or even by its row
        return provenance.par_generic(xs[0]) if op.attrs["fn"] == "prod" else xs[0]

    def demand(self, op, step, out):
        import torch
        axis = op.attrs["axis"]
        later = out.flip(axis).to(torch.int8).cummax(axis).values.flip(axis)
        return [later.bool()], None             # input entry k is read by every output row from k on

    def run(self, op, xs, w, ctx):
        return getattr(xs[0], "cum" + op.attrs["fn"])(op.attrs["axis"])

    def predict(self, op, xs, ctx):
        raise NotImplementedError(f"{op.output.name}: scan moments require covariance statistics along its axis")

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: scan requires first-step gradient statistics along its axis")

    def limit(self, op, model, xs, layer, name):
        raise NotImplementedError(f"{name}: scan TP requires covariance statistics along its axis")

    def lipschitz(self, op, xs, weight, ctx):
        from ..lipschitz import no_rule
        return no_rule(op, "no bound derived: its constant is a power of its axis's extent, which the certificate's "
                           "context does not carry")

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,
                               kwargs=(("base", {"in": 16, "width": 32, "state": 4, "out": 8}), ("seq", 4),
                                       ("batch", 4), ("seeds", 16)))


def conformance_graph():
    from ..graph import Graph

    g = Graph()
    width, state, out = g.dim("width", width=1), g.dim("state"), g.dim("out")
    x = g.input("x", g.dim("in"), encoding="dense")
    # fixed extents: the four positions, and a fixed feature dim beside the growing width
    h = g.linear(x, width, "W_in")
    over_positions = g.scan(h, "cumsum_positions", "sum", 1, Mono())
    decays = g.scan(g.act(h, "sigmoid", "gate"), "cumprod_positions", "prod", 1, Mono())
    grid = g.linear(h, (width, state), "W_grid")
    over_state = g.scan(grid, "cumsum_state", "sum", 3, state.size, over=state)
    g.loss(g.linear(g.add(over_positions, decays, "both"), out, "W_out"))
    g.loss(g.linear(over_state, out, "W_state"))
    return g
