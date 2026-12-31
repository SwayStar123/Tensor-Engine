"""Causal prefix scans along one physical axis of fixed extent: a prefix sum (cumsum) and a prefix product (cumprod)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ..objectives import CROSS_ENTROPY
from .. import provenance, rulelang
from ..assumptions import Stated
from ..exponents import ONE, is_mono
from ..graph import Dim
from ..rulelang import BOUNDED_CHANGE, DX, NOTHING, G, If, Do, Regime, Require, Str, StrIn, X
from ..index_maps import IndexMap, Map, at_least
from ..defn import term
from .base import (first_order, NORMALISED, Dependence, Primitive, Sums, bounded, coupled_examples,
                   own_first, passes, rescaled, restricted)
from ..errors import DerivationError, FirstStepRefused

PRODUCT = StrIn(Str("fn"), ("prod",))

# Over a fixed extent K a prefix sum is a fixed linear map (lower-triangular ones, inverse I - shift: singular values in
# [1/2, K]); a prefix product of factors bounded by an O(1) constant R has every row at most max(1, R)^(K-1) times its
# first entry, and its change and gradient are fixed sums of the input's change (the output's gradient) times bounded
# factors (telescoping). Every exponent passes.
RULE_SET = rulelang.RuleSet(
    "scan",
    forward=Do(If(PRODUCT, Regime(0, "input"), NOTHING), X),
    delta=If(PRODUCT, Do(Require(DX, BOUNDED_CHANGE), DX), DX),
    backward=(G,))

PREFIX_PRODUCT_ROWS = Stated(
    "prefix-product rows at the first factor's scale",
    "every row of a prefix product over a fixed count is read at its input's scale: exact for Theta(1) factors; with "
    "factors of size N^e (e < 0) row q has size N^((q+1)e), so the rule is an upper bound on the later rows")

# measured: docs/findings_log.md, 2026-11-06, "A readout after a prefix sum over a growing width ..."
GROWING_FEATURES = ("a readout's own init map reads the change of a prefix sum over a growing feature count about "
                    "n^1/2 below the aligned reading's Theta(1) (measured: the backprop alignment does not survive the "
                    "sum's non-orthogonal map), and no rule derives that alignment")
GROWING_POSITIONS = ("its rows are maximally correlated (rows q and q' share min(q, q') + 1 entries), so no reduction "
                     "law downstream of it holds, and no rule reads a position covariance")
GROWING_PRODUCT = ("a product of a growing number of O(1) factors is no power law of the count unless the factors are "
                   "constrained (e.g. decays in (0, 1]), which no rule states")


@dataclass(frozen=True)
class _Ordered:
    """Each result is one instruction directly on slots, as checked by translation.
    Dimension-free slot references survive graph comparison and index-space substitution."""
    instructions: tuple[tuple[str, tuple[int, ...]], ...]

    @classmethod
    def encode(cls, rec):
        slots = {slot: i for i, slot in enumerate((rec.state, *rec.at))}
        nodes = dict.fromkeys((rec.next, rec.out))
        return cls(tuple((node.fn, tuple(slots[x] for x in node.args)) for node in nodes))

    def step(self, *slots):
        results = [term.co(fn, *(slots[i] for i in args)) for fn, args in self.instructions]
        return results[0], results[-1]


def _check(program, fn, axis, labels):
    """Certify the supplied program before registration and its bound instance before execution."""
    from .. import core
    from ..defn.correspondence import _axis
    from ..defn.scan import translation

    if not core.available():
        raise DerivationError(f"{core.UNAVAILABLE.name}: cannot certify an ordered scan")
    # A counted literal has scale ONE even at zero. Inferred lengths are checked by the unroller.
    position = labels[axis]
    if position.count != ONE or position.extent != "infer" and not at_least(position.extent, 1):
        raise DerivationError("ordered scan requires a physical layout with a nonempty fixed position axis")
    if (fn != "sum" or type(program) is not term.Rec or len(program.args) != 1
            or len(labels) != len(program.labels)
            or not all(_axis(a, b) for a, b in zip(labels, program.labels))):
        raise DerivationError("ordered scan requires a fixed position sum")
    port, = program.args
    if type(port) is not term.Input or port.index != 0 or port.one_hot or translation(program) != axis:
        raise DerivationError("ordered scan requires a verified translation by its input")


class Scan(Primitive):
    kind = "scan"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_excluded = "scan requires first-step gradient statistics along its axis"

    builders = ("scan",)

    assumes = (PREFIX_PRODUCT_ROWS,)
    rule_set = RULE_SET

    sums = Sums.NONE    # a fixed extent: its sums are over no scaling axis

    @staticmethod
    def scan(graph, x, name, fn, axis, *, program=None):
        """``fn`` ("sum" or "prod") scanned along physical axis ``axis`` of ``x``: a position or feature axis of its
        verified layout, of fixed extent. An ordered position sum carries its checked Rec program."""
        if fn not in ("sum", "prod"):
            raise ValueError(f"{name}: unknown scan {fn!r}")
        layout = x.physical_layout
        if layout is None:
            raise ValueError(f"{name}: scan of {x.name} without a verified physical layout")
        if not -len(layout) <= axis < len(layout):
            raise ValueError(f"{name}: scan axis {axis} outside {x.name}'s physical rank {len(layout)}")
        axis %= len(layout)
        entry = layout[axis]
        if entry == "batch":
            raise DerivationError(f"{name}: scan along the batch axis mixes examples, which no rule models")
        over = entry if isinstance(entry, Dim) else None
        size = over.size if over is not None else entry if is_mono(entry) else ONE
        if size.powers:
            along = f"the growing feature dim {over.name}" if over is not None else f"positions growing like {size}"
            why = GROWING_PRODUCT if fn == "prod" else GROWING_FEATURES if over is not None else GROWING_POSITIONS
            raise DerivationError(f"{name}: cum{fn} along {along}: {why}")
        if program is not None:
            labels = term.laid_out(x, term.features(x.dims), layout=layout, counted=True)
            _check(program, fn, axis, labels)
            program = _Ordered.encode(program)
        return graph._op(Scan.kind, (x,), x.dims, name, fn=fn, axis=axis, over=over, program=program)

    def entry_tail(self, op, tails):
        # over a fixed extent K a prefix sum is at most K times its largest term (||sum||_psi2 <= sum of the terms'),
        # a prefix product of factors bounded by M at most max(1, M)^K (of sub-Gaussian ones it is not sub-Gaussian);
        # each slice along another dim is scanned alone, a scanned feature dim mixes its coordinates
        tail = tails[0]
        if tail is None or tail.law == NORMALISED or op.attrs["fn"] == "prod" and not bounded(tail):
            return None
        return restricted(tail, frozenset(op.output.dims) - {op.attrs["over"]})

    def own_stated(self, op, assumptions=None):
        return ((PREFIX_PRODUCT_ROWS,) if op.attrs["fn"] == "prod" else ()) + coupled_examples(op)

    def index_map(self, op):
        # over a position axis: the positions before each, on the position axis or another
        if (over := op.attrs["over"]) is not None:       # each coordinate the ones before it along ``over``
            return IndexMap((Map(passes=True, features=(("prefix", over, over, Fraction(0), Fraction(1)),)),), 1)
        return IndexMap((Map("prefix") if op.attrs["axis"] == 1 else Map(keys="all"),), None)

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

    def init_parity(self, op, xs, sweep):
        # a product of q + 1 entries is odd or even by its row
        return provenance.par_generic(xs[0]) if op.attrs["fn"] == "prod" else xs[0]

    def defn(self, op):
        axis, fn = op.attrs["axis"], op.attrs["fn"]
        labels = term.laid_out(op.inputs[0], term.features(op.inputs[0].dims), layout=op.inputs[0].physical_layout, counted=True)
        if (program := op.attrs["program"]) is not None:
            from ..defn.run import interpret
            if type(program) is not _Ordered:
                raise DerivationError("ordered scan requires a checked slot program")
            row = labels[:axis] + labels[axis + 1:]
            rec = term.recurrence((term.Input(labels, 0),), row, labels, ONE, program.step, "prefix")
            _check(rec, fn, axis, labels)
            return term.Defn(rec, lambda xs, w, ctx: interpret(term.Defn(rec), op, xs, w, ctx))
        source = labels[axis]
        row = term.Label("row", source.sort, source.dim, extent=source)
        prefix = term.pred(("<=", source, row))
        x = term.Input(labels, 0)
        neutral = term.Const((), 0. if fn == "sum" else 1.)
        selected = term.Co((*labels[:axis], row, *labels[axis:]), "where", (prefix, x, neutral))
        out = term.red(fn, (source,), selected, "prefix" if fn == "sum" else None, axes=(axis,))
        return term.Defn(out, lambda xs, w, ctx: getattr(xs[0], "cum" + fn)(axis))

    def limit(self, op, model, xs, layer, name):
        """Fixed sums are linear; each product prefix is its own polynomial, including at zero factors."""
        if op.attrs["fn"] == "sum":
            return model.linear_map(op, xs[0], model.fn(op), name)
        import torch

        x, axis = xs[0], op.attrs["axis"]
        axes = model.map_axes(op, x, name)
        prefixes, product = [], None
        for index in range(x.shape[axis]):
            factor = model.fixed_map(x, lambda a, index=index: a.narrow(axis, index, 1), axes)
            product = factor if product is None else model.tape.bilinear(torch.mul, product, factor, axes)
            prefixes.append(product)
        return model.tape.concat(prefixes, axis, axes, name)

    def predict(self, op, xs, ctx):
        raise FirstStepRefused(f"{op.output.name}: scan moments require covariance statistics along its axis")

    def lipschitz(self, op, xs, weight, ctx):
        from ..lipschitz import no_rule
        return no_rule(op, "no bound derived: its constant is a power of its axis's fixed extent (K for a sum, a power "
                           "of the factors' bound for a product), which the certificate's context does not carry")

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,
                               kwargs=(("base", {"in": 16, "width": 32, "state": 4, "out": 8}), ("seq", 4),
                                       ("batch", 4), ("seeds", 16)))


def conformance_graph():
    from ..graph import DENSE, Graph

    g = Graph()
    width, state, out = g.dim("width", width=1), g.dim("state"), g.dim("out")
    x = g.input("x", g.dim("in"), encoding=DENSE)
    # fixed extents: the four positions, and a fixed feature dim beside the growing width
    h = g.linear(x, width, "W_in")
    over_positions = g.scan(h, "cumsum_positions", "sum", 1)
    decays = g.scan(g.act(h, "sigmoid", "gate"), "cumprod_positions", "prod", 1)
    grid = g.linear(h, (width, state), "W_grid")
    over_state = g.scan(grid, "cumsum_state", "sum", 3)
    g.loss(g.linear(g.add(over_positions, decays, "both"), out, "W_out"), CROSS_ENTROPY)
    g.loss(g.linear(over_state, out, "W_state"), CROSS_ENTROPY)
    return g
