"""A maximal univariate coordinate expression, including its original execution order."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

from ..defn import regions, rules, term
from ..defn.canonical import rebuild
from ..defn.run import interpret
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
        value = self._standard_forward_value(op, values, pz)
        x, = values
        # The region also executes individual coordinates in each tensor dtype.
        supported = (x is not None and value is not None
                     and (self.affine(op) or all(self.backward_zero(op, [x.zero], pz)[0])))
        regions.onset(op, self.defn(op).out, values, supported=supported)
        return value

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
