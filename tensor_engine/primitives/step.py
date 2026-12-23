"""step: a step leaf (`steps.STEPS`) applied entrywise: a comparison's indicator, floor, ceil, round, trunc. Torch gives
it no gradient; its value and change are bounded by the range the verified core proves, not by phi' (`defn.rules.step`).
Without the core it is refused."""
from __future__ import annotations

from ..activations import resolve
from ..capture import Law
from ..graph import DENSE, Graph, Tensor
from ..objectives import CROSS_ENTROPY
from ..defn import pointwise, rules, term
from ..steps import STEPS
from .. import core, provenance
from ..errors import DerivationError
from .base import Dependence, Primitive, Sums


class Step(Primitive):
    kind = "step"
    rule_set, assumes, _ = rules.declare(kind, rules.step())
    sums_operands = False
    unit_constant = False
    builders = ("step",)
    sums = Sums.NONE        # no gradient

    def defn(self, op):
        x, = pointwise.inputs(op)
        fn = op.attrs["fn"]
        return term.Defn(term.co(fn, x), lambda xs, w, ctx: resolve(STEPS[fn].torch)(xs[0]))

    @staticmethod
    def step(graph: Graph, x: Tensor, fn: str, name: str | None = None) -> Tensor:
        """``fn`` (a `steps.STEPS` leaf) of each entry of ``x``."""
        if fn not in STEPS:
            raise ValueError(f"unsupported step leaf {fn!r}")
        leaf = core.step_leaf(fn)
        if leaf is None or leaf[0] != STEPS[fn].slope:
            reason = (core.UNAVAILABLE.name if not core.available() else "the core holds none" if leaf is None
                      else f"the core's slope {leaf[0]} is not the rule's {STEPS[fn].slope}")
            raise DerivationError(f"{name or fn}: step leaf {fn} needs its range from the verified core ({reason})")
        return graph._op(Step.kind, (x,), x.dims, name or f"{fn}({x.name})", fn=fn)

    def capture_law(self, op, laws, scales):
        return Law.FRAME if laws[0] is Law.FRAME else Law.UNKNOWN

    def carried(self, op):
        return ()

    def dependence(self, op):
        return Dependence()     # a function of its one input at each coordinate

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,
                               kwargs=(("base", {"in": 16, "width": 32, "out": 8}), ("seq", 3), ("batch", 2),
                                       ("seeds", 8)))


def conformance_graph():
    """A hidden layer gated by its own sign (x 1[x > 0]) and rounded, read out."""
    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    gated = g.mul(h, g.step(h, "positive", "gate"), "gated")
    g.loss(g.linear(g.add(gated, g.step(h, "round", "rounded"), "joined"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g
