"""stream: starts a residual stream through ``depth`` repeated blocks; its output is the stream at a typical layer."""
from __future__ import annotations

from .. import rules
from ..exponents import Mono
from ..graph import Graph, Tensor
from ..lipschitz import scaled
from .base import Primitive, Sums, forward_homogeneous
from .dependence import pointwise


class Stream(Primitive):
    kind = "stream"
    layout_preserving = True
    equivariant = True
    affine = True
    elementwise = True
    stream_role = "start"

    claims = ()

    builders = ("stream",)

    sums = Sums.NONE  # starts a stream; its blocks' writes are summed by the stream's update ops

    @staticmethod
    def stream(graph: Graph, x: Tensor, name: str, depth: Mono) -> Tensor:
        """Start a residual stream that runs through ``depth`` repeated blocks (e.g. ``Mono.of(depth=1)``).

        The graph describes ONE representative block: the residual adds that follow are
        each repeated ``depth`` times. The stream tensor stands for the stream at a typical
        layer; its change per step is the change accumulated over all layers.
        """
        return graph._op(Stream.kind, (x,), x.dims, name, depth=depth)

    def capture_law(self, op, laws, scales):
        return laws[0]  # the blocks' writes join at `capture.input_laws`

    # ----- theory: the identity (the stream's accumulated change is the solver's) -----------------------------------
    @forward_homogeneous("forwardPrim_stream_homogeneous")
    def forward(self, op, xs, p, ctx):
        return [xs[0]]

    def delta(self, op, xs, dxs, p, ctx):
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return [g]

    def stream_depth(self, op):
        return op.attrs["depth"]

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        return scaled(xs[0])

    def constants(self, op, step):
        return step.constants[0]

    def demand(self, op, step, out):
        return pointwise(step, out), None

    def run(self, op, xs, w, ctx):
        return xs[0]

    def predict(self, op, xs, ctx):
        return xs[0]

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        return StepRule(lambda g: (g,), abs_mean=xs[0].abs, kurt=xs[0].kurt, inherit=True)     # the identity

    def limit(self, op, model, xs, layer, name):
        return xs[0]

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
