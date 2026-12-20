"""A maximal univariate coordinate expression, including its original execution order."""
from dataclasses import replace
from types import SimpleNamespace

from .. import provenance
from ..defn import regions, rules, scalar, term
from ..defn.canonical import rebuild
from ..defn.program import require
from ..defn.run import interpret
from .base import ANY, FEATURES, PARAM, SHIFTS, Dependence, Primitive, Sums, _upstream, passes, rescaled, scoped_memo


def _direct_flip(t):
    """An untied fresh parameter flipping its own output; no recursive search."""
    from ..defn.writes import fresh
    from . import of
    op = t.producer
    if op and op.param and not op.param.tied and fresh(op) and PARAM in of(op).odd_slots(op):
        return op.param.name
    return None


def _copy_path(source):
    """Stop at copied slices or a join without distinct certified sign flips."""
    from . import of
    known = scoped_memo("region copy paths")
    for op in _upstream(source, known):
        # No variation transfer through an interior nonlinearity: a whole
        # input range can collapse before the final map, even with fresh flips.
        blocked = any(t.producer is not None and
                      (known[t.producer] or not of(t.producer).affine(t.producer)) for t in op.inputs)
        if not blocked and len(op.inputs) > 1:
            flips = set()
            for t in op.inputs:
                flip = _direct_flip(t)
                if flip is None or flip in flips:
                    blocked = True
                    break
                flips.add(flip)
        rule = of(op)
        # Reduction cardinality alone never establishes the output support.
        if not blocked and not rule.affine(op):
            definition = rule.defn(op)
            blocked = definition is None or any(isinstance(n, term.Red) for n in term.walk(definition.out))
        copies = [frozenset()] * len(op.inputs)
        known[op] = (blocked or bool(rule.copy_flow(op, copies, shared=False))
                     or any(ANY in k for k in rule.invariance(op, frozenset(), copies)))
    return known.get(source.producer, False)


class Pointwise(Primitive):
    kind = "pointwise"
    rule_set, assumes, own_stated = rules.declare(kind, rules.summary(regions.transfer, 1))
    claims = rule_set.claims()
    builders = ()
    sums = Sums.NONE
    sums_operands = False
    unit_constant = False

    def defn(self, op):
        out = op.attrs["region"]

        def execute(xs, w, ctx):
            expr = out
            if ctx is None:
                # Uniform onset executes a single coordinate in each tensor dtype.
                x, = xs
                ctx = SimpleNamespace(dtype=x.dtype)
                nodes = {}
                for node in term.walk(out):
                    nodes[node] = replace(rebuild(node, nodes), labels=())
                expr = nodes[out]
            return interpret(term.Defn(expr), op, xs, w, ctx)

        return term.Defn(out, execute, origins=(0,))

    def forward_value(self, op, values, pz):
        value = super().forward_value(op, values, pz)
        x, = values
        source, = op.inputs
        # A constant Jacobian cannot acquire a new root. Otherwise an unknown
        # value after a zero start may hide a saddle across a graph boundary.
        if x is not None:
            ok = value is not None and (self.affine(op) or all(self.backward_zero(op, [x.zero], pz)[0]))
        else:
            paths = scalar.uniform_paths()
            ok = op.output in paths and not paths.get(source, source.producer is not None) and not _copy_path(source)
        require(ok, op.attrs["region"], "a uniform-input onset certificate for the value and derivative")
        # Only a linear transport of a fresh flip has both symmetry and
        # the chart's nonzero moment at this very output. Never reuse an
        # initial value after the current structural sweep loses it.
        scalar.uniform_paths()[op.output] = True
        scalar.chart_paths()[op.output] = bool(self.linear_inputs(op)) and _direct_flip(source) is not None
        return value

    def rescaling(self, op):
        # The verified slot reader establishes linearity, not merely affinity.
        return rescaled(op, dict.fromkeys(self.linear_inputs(op), 1))

    def invariance(self, op, out, copies):
        # The same affine scalar at every coordinate maps a shared shift to a shared shift.
        return [passes(out, SHIFTS | {FEATURES} if self.affine(op) else ())]

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()

    def init_parity(self, op, xs, sweep):
        x, = xs
        return x if self.odd_slots(op) else provenance.par_generic(x)

    def conformance_case(self):
        from ..validate import ConformanceCase, SMALL_SIZES
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,
                               kwargs=(("base", {"in": 16, "d": 32, "out": 8}),))


def build(graph, x, name, local):
    regions.profile(local, x)
    return graph._op(Pointwise.kind, (x,), x.dims, name, region=local)


def conformance_graph():
    from ..graph import Graph
    from ..objectives import CROSS_ENTROPY
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "lift")
    x = term.Input((term.B, term.P, *term.features(h.dims)), 0)
    y = g.define(term.Defn(term.co("mul", x, term.co("sigmoid", x))), (h,), "gate")
    g.loss(g.linear(y, g.dim("out"), "head"), CROSS_ENTROPY)
    return g
