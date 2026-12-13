"""stop_gradient: the identity forward, no gradient backward (torch's ``detach``).

Its output is its input (scale, change and noise pass through unchanged), but nothing upstream receives a gradient
through it: what it feeds is trained only by objectives reaching its own parameters. General: an auxiliary head
trained on detached features (DeepSeek-V3.2's lightning indexer, trained by a KL loss on a detached input; probes;
MTP-style heads that must not train the trunk), target networks and stop-gradient branches (BYOL, SimSiam, EMA
teachers), straight-through tricks. The frontend traces ``x.detach()`` (and `stop_gradient`) to it.

No claim: the identity forward and change, no backward.
"""
from __future__ import annotations

from dataclasses import replace

from ..objectives import CROSS_ENTROPY
from .. import rulelang
from ..graph import DENSE, Graph, Tensor
from ..lipschitz import scaled
from ..overlap import Carry, Role
from ..rulelang import DX, X
from ..index_maps import IndexMap, Map
from .base import first_order, KEPT, BaseValue, Dependence, Primitive, Sums, own_first, same_axes


class StopGradient(BaseValue, Primitive):
    kind = "stop_gradient"
    gradient_order = first_order     # forward, its input itself (`step_damping` reads the forward dependence)
    assumes = ()
    sums_operands = False
    unit_constant = False
    carries_copies = True                   # the identity forward
    elementwise = True
    layout_preserving = True
    affine = True

    def base_value(self, op, bases, graph):
        return bases[0]                     # the identity forward

    def keeps_entries(self, op):
        return True         # its input, detached

    def axis_links(self, op):
        return same_axes(op, [0])

    builders = ("stop_gradient",)

    sums = Sums.NONE  # the identity forward, no backward

    def index_map(self, op):
        return IndexMap((Map(passes=True, detached=True),), origins=(0,))        # no gradient reads its input

    @staticmethod
    def stop_gradient(graph: Graph, x: Tensor, name: str | None = None) -> Tensor:
        """``x`` itself, through which no gradient flows (torch's ``x.detach()``)."""
        return graph._op(StopGradient.kind, (x,), x.dims, name or f"stop_gradient({x.name})")

    def capture_law(self, op, laws, scales):
        return laws[0]

    def hidden_after(self, op, hidden):
        return KEPT                         # the identity forward

    # ----- theory: the identity forward, nothing backward ------------------------------------------------------------
    rule_set = rulelang.RuleSet("stop_gradient", forward=X, delta=DX, backward=(),
                                forward_homogeneity="forwardPrim_stopGradient_homogeneous")

    def carried(self, op):
        return op.inputs

    def value_preserving_inputs(self, op):
        return (0,)                         # its input, detached

    def channel_law(self, op, inner):
        return inner()

    def held_coordinates(self, op, held):
        return held                         # each entry where it was

    def overlap_carry(self, op, i):
        return Carry(Role.SAME)

    def dependence(self, op):
        return Dependence()     # the identity

    def own_gains(self, op):
        return own_first()

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        return StepRule(lambda g: (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0),),
                        abs_mean=xs[0].abs, kurt=xs[0].kurt)     # nothing flows back

    # ----- structural zeros ------------------------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [True], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def odd_slots(self, op):
        return (0,)                         # linear in x

    def constants(self, op, step):
        return step.constants[0]

    # ----- execution -------------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        return scaled(xs[0])                          # the identity forward

    def scalar_program(self, op, b, xs, ctx):
        return xs[0]

    def scalar_function(self, op):
        return ()

    def jet(self, op, xs):
        return xs[0].detached()

    def run(self, op, xs, w, ctx):
        return xs[0].detach()

    def predict(self, op, xs, ctx):
        return xs[0]

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        return model.tape.detach(xs[0], name)       # the same series; nothing is recorded, so no gradient reaches xs[0]

    # ----- frontend --------------------------------------------------------------------------------------------------
    def traced(self):
        return (stop_gradient,)

    def trace(self, builder, node, args):
        from ..frontend import Value
        x = args[0]
        return Value(builder.g.stop_gradient(x.tensor, node.name), list(x.axes))

    # ----- validation ------------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, powered_seeds
        base = {"feats": 16, "d": 32, "probe": 8, "classes": 8}
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,
                               kwargs=(("base", base), ("seq", 8), ("batch", 2), ("seeds", powered_seeds(16))))


def conformance_graph() -> Graph:
    """A trunk read out by a loss, and an auxiliary head on its detached features with an objective of its own: the
    trunk's gradients are the main loss's only."""
    g = Graph()
    feats, d, probe = g.dim("feats"), g.dim("d", width=1), g.dim("probe")
    h = g.act(g.linear(g.input("x", feats, encoding=DENSE), d, "W_in"), "relu", "h")
    g.loss(g.linear(g.linear(h, d, "W_hidden"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    g.loss(g.linear(g.act(g.linear(g.stop_gradient(h, "h_detached"), d, "W_probe"), "relu", "probe_h"), probe,
                    "W_probe_out"), CROSS_ENTROPY)
    return g


def stop_gradient(x):
    """``x`` with no gradient flowing back through it (`StopGradient`; torch's ``x.detach()``)."""
    return x.detach()
