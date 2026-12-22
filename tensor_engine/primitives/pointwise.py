"""A maximal univariate coordinate expression, including its original execution order."""
from dataclasses import dataclass

from ..defn import regions, rules, term
from ..defn.canonical import rebuild
from ..defn.run import Interpreted
from .base import Primitive, Sums


@dataclass(frozen=True)
class Region:
    """Keep the original DAG for execution, but expose a linear representation to graph caches."""
    out: term.Term

    def __repr__(self):
        ids = {}
        rows = []
        for n in term.walk(self.out):
            rows.append(rebuild(n, ids))
            ids[n] = len(ids)
        return f"Region({rows!r})"


class Pointwise(Primitive):
    kind = "pointwise"
    rule_set, assumes = rules.declare(kind, rules.summary(regions.transfer, 1))
    claims = rule_set.claims()
    builders = ()
    sums = Sums.NONE
    sums_operands = False
    unit_constant = False

    def defn(self, op):
        out = op.attrs["region"].out
        return term.Defn(out, Interpreted(op, out), origins=(0,))

    def forward_value(self, op, values, pz):
        def uniform(x, value):
            # A constant Jacobian cannot acquire a new root. Otherwise require a certified zero pullback.
            return value is not None and (self.affine(op) or all(self.backward_zero(op, [x.zero], pz)[0]))

        return regions.onset(op, self.defn(op).out, values, lambda: self._standard_forward_value(op, values, pz),
                             uniform=uniform)

    def conformance_case(self):
        from ..validate import ConformanceCase, SMALL_SIZES
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,
                               kwargs=(("base", {"in": 16, "d": 32, "out": 8}),))


def build(graph, x, name, local):
    regions.certificates(local, x)
    return graph._op(Pointwise.kind, (x,), x.dims, name, region=Region(local))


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
