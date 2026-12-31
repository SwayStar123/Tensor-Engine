"""A homogeneous row ratio supplied as a labelled definition, executed as read."""
from types import SimpleNamespace

from ..defn import moment, rules, term
from ..defn.run import interpret
from .base import Primitive, Sums
from .pointwise import Region


class MomentRatio(Primitive):
    kind = "moment_ratio"
    rule_set, assumes, _ = rules.declare(kind, rules.summary(moment.transfer, 1))
    builders = ()
    sums = Sums.DECLARED
    sums_operands = False
    unit_constant = False

    def defn(self, op):
        out = op.attrs["region"].out

        def execute(xs, w, ctx):
            x, = xs
            return interpret(term.Defn(out), op, xs, w, ctx or SimpleNamespace(dtype=x.dtype))

        return term.Defn(out, execute, origins=(0,))

    def conformance_case(self):
        from ..validate import ConformanceCase, SMALL_SIZES
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, optimizers=("adam",),
                               kwargs=(("base", {"in": 16, "d": 32, "out": 8}), ("ratios", (2, 8, 32)), ("seeds", 16)))


def build(graph, x, name, local):
    return graph._op(MomentRatio.kind, (x,), x.dims, name, region=Region(local))


def conformance_graph(eps=None):
    from ..graph import Graph
    from ..objectives import CROSS_ENTROPY
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "lift")
    x = term.Input((term.B, term.P, *term.features(h.dims)), 0)
    m = term.red("mean", x.labels[2:], term.co("abs", x))
    if eps is not None:
        m = term.co("add", m, term.Const((), eps))
    y = g.define(term.Defn(term.co("div", x, m)), (h,), "ratio")
    g.loss(g.linear(y, g.dim("out"), "head"), CROSS_ENTROPY)
    return g
