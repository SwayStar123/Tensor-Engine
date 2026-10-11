"""Fixed-size spatial pooling whose coefficient laws are not yet modelled."""
from __future__ import annotations

from .. import provenance, rules
from ..claims import RESHAPE_FORWARD
from ..graph import Graph, Tensor
from .base import POSITION, Primitive, passes


class SpatialPool(Primitive):
    kind = "spatial_pool"
    claims = ("RESHAPE_FORWARD",)
    builders = ("spatial_pool",)

    @staticmethod
    def spatial_pool(graph: Graph, x: Tensor, name: str, function: str, args: tuple, kwargs: dict,
                     lengths: tuple[int, ...]) -> Tensor:
        return graph._op(SpatialPool.kind, (x,), x.dims, name, function=function, args=args, kwargs=kwargs,
                         position_lengths=lengths)

    def position_lengths(self, op, inputs, ctx):
        return op.attrs["position_lengths"]

    def forward(self, op, xs, p, ctx):
        return RESHAPE_FORWARD.exponent(x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(RESHAPE_FORWARD, x=dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return RESHAPE_FORWARD.exponent(x=g)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def invariance(self, op, out, copies):
        return [passes(out, {POSITION})]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0]) if "max" in op.attrs["function"] else xs[0]

    def run(self, op, xs, w, ctx):
        from torch.nn import functional as F
        return getattr(F, op.attrs["function"])(xs[0], *op.attrs["args"], **op.attrs["kwargs"])

    def predict(self, op, xs, ctx):
        raise NotImplementedError(f"{op.output.name}: spatial pooling moments require an operand correlation model")

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: spatial pooling requires first-step gradient statistics")

    def limit(self, op, model, xs, layer, name):
        raise NotImplementedError(f"{op.output.name}: spatial pooling TP limit is not modelled")
