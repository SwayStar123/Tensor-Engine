"""A maximal univariate coordinate expression, including its original execution order."""
from dataclasses import replace
from types import SimpleNamespace

from .. import provenance
from ..defn import regions, rules, term
from ..defn.canonical import rebuild
from ..defn.program import require
from ..defn.run import interpret
from .base import Dependence, Primitive, Sums, _upstream


def _zero_source(tensor):
    """Missing uniform values downstream of zero initialization are not evidence of variation."""
    known = provenance.once_in_scope("region zero sources", None, None, dict, attrs=False)
    for op in _upstream(tensor, known):
        known[op] = ((op.param is not None and provenance.zero_at_init(op.param))
                     or any(known.get(x.producer, False) for x in op.inputs))
    return known.get(tensor.producer, False)


class Pointwise(Primitive):
    kind = "pointwise"
    rule_set, assumes, _ = rules.declare(kind, rules.summary(regions.transfer, 1))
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
                scalar = {}
                for node in term.walk(out):
                    scalar[node] = replace(rebuild(node, scalar), labels=())
                expr = scalar[out]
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
            ok = self.affine(op) or not _zero_source(source)
        require(ok, op.attrs["region"], "a uniform-input onset certificate for the value and derivative")
        return value

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(*xs)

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
