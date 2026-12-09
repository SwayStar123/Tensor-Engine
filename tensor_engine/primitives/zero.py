"""zero: an exact zero tensor with the shape and layout of an activation."""
from __future__ import annotations

from dataclasses import replace

from ..objectives import CROSS_ENTROPY
from .. import rulelang
from ..along import INDEPENDENT
from ..graph import DENSE, Graph, Tensor
from ..lipschitz import scaled
from ..rulelang import NOTHING, X
from ..index_maps import IndexMap, Map
from .base import Dependence, OwnGains, Primitive, Sums, rescaled, same_axes


class Zero(Primitive):
    kind = "zero"
    reads_moments = True
    assumes = ()
    sums_operands = False
    unit_constant = False
    layout_preserving = True
    affine = True
    builders = ("zero",)
    # exponents have no additive zero: the forward keeps the source's finite upper bound while the exact-zero hooks below
    # remove every value, change and backward path; no change, no gradient
    rule_set = rulelang.RuleSet("zero", forward=X, delta=NOTHING, backward=())

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        return same_axes(op, [0])

    sums = Sums.NONE  # a constant

    def index_map(self, op):
        return IndexMap((Map(detached=True),))      # its output reads no entry of its input: no gradient reaches it

    @staticmethod
    def zero(graph: Graph, x: Tensor, name: str | None = None) -> Tensor:
        return graph._op(Zero.kind, (x,), x.dims, name or f"zero({x.name})")

    def capture_law(self, op, laws, scales):
        return laws[0]

    def rescaling(self, op):
        return rescaled(op, {0: 0})        # zeros whatever x

    def carried(self, op):
        return ()

    def dependence(self, op):
        return Dependence()     # an exact zero

    def lineage(self, op, ins, sweep):
        return {}                           # an exact zero reads nothing

    def own_gains(self, op):
        return OwnGains(lambda xs, y, a: (None,) * len(xs))

    def forward_zero(self, op, z, pz):
        return True

    def backward_zero(self, op, z, pz):
        return [True], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return False

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        return scaled(xs[0], 0.0)                     # a constant output

    def constants(self, op, step):
        import torch
        return torch.zeros(step.out_shape, dtype=torch.float64)

    def run(self, op, xs, w, ctx):
        return xs[0].new_zeros(xs[0].shape)

    def predict(self, op, xs, ctx):
        return 0.0, 0.0

    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        return StepRule(lambda g: (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0),), abs_mean=0.0, kurt=0.0,
                        structured=True, along=INDEPENDENT, gated=False, random_gram=False, atom=None, row_atom=None)

    def limit(self, op, model, xs, layer, name):
        from ..tp.series import Scalar
        return model.tape.scale(xs[0], Scalar(0.0), name)

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, optimizers=("adam",),
                               kwargs=(("base", {"in": 16, "width": 32, "out": 8}),
                                       ("seq", 3), ("batch", 2), ("seeds", 8)))


def conformance_graph():
    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    g.loss(g.linear(g.add(h, g.zero(h, "zero"), "with_zero"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g
