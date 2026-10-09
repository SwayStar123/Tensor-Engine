"""Training objectives as graph primitives."""
from __future__ import annotations

from .. import rules
from ..graph import Graph, Op, Tensor
from .base import Primitive


class Loss(Primitive):
    """An objective boundary whose output retains the prediction's scale.

    Keeping the prediction-shaped output makes the boundary transparent to the
    exponent calculus while the primitive owns the finite PyTorch objective.
    """

    kind = "loss"
    graph_op = False
    builders = ("loss",)
    equivariant = True
    @staticmethod
    def loss(graph: Graph, prediction: Tensor, kind: str = "cross_entropy", name: str | None = None) -> Tensor:
        if kind not in ("cross_entropy", "mse"):
            raise ValueError(f"loss {kind!r}: expected 'cross_entropy' or 'mse'")
        if prediction in graph.losses:
            raise ValueError(f"tensor {prediction.name!r} already feeds a loss")
        op = Op(Loss.kind, (prediction,), prediction, attrs={"loss": kind, "name": name or f"{prediction.name}_{kind}"})
        graph.loss_inputs.append(prediction)
        graph.losses[prediction] = op
        prediction.loss = op
        return prediction

    def forward(self, op, xs, p, ctx):
        return [xs[0]]

    def delta(self, op, xs, dxs, p, ctx):
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return [g]

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0]

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def run(self, op, xs, w, ctx):
        return xs[0]

    def predict(self, op, xs, ctx):
        return xs[0]

    def objective(self, op, prediction, target, reduction="mean"):
        import torch
        from .. import torch_ops
        if op.attrs["loss"] == "cross_entropy" and prediction.dim() == 3 + len(op.output.dims):
            rows = prediction.movedim(2, -1).reshape(-1, prediction.shape[2])
            finite = torch.isfinite(rows)
            keep = finite.any(dim=1)
            rows, finite = rows[keep], finite[keep]
            target = torch.multinomial(finite.double(), 1).squeeze(1)
            return torch_ops.cross_entropy(rows, target, reduction=reduction)
        functions = {"cross_entropy": torch_ops.cross_entropy, "mse": torch_ops.mse_loss}
        return functions[op.attrs["loss"]](prediction, target, reduction=reduction)

    def traced(self):
        import torch.nn.functional as F
        return (F.cross_entropy, F.mse_loss)

    def trace(self, builder, node, args):
        from ..frontend import FrontendError, Value
        prediction, target = args[:2]
        if prediction.kind != "float" or target.kind not in ("ids", "float"):
            raise FrontendError(f"{node.name}: loss needs a floating prediction and tensor target")
        kind = "cross_entropy" if node.target is self.traced()[0] else "mse"
        index = 3 if kind == "cross_entropy" else 2
        reduction = builder.literal(node, index, "reduction", "mean")
        if len(set(reduction)) != 1 or reduction[0] != "mean":
            raise FrontendError(f"{node.name}: loss supports reduction='mean', not {reduction[0]!r}")
        out = builder.g.loss(prediction.tensor, kind=kind, name=node.name)
        builder.g.losses[out].attrs["target_node"] = node.args[1].name
        return Value(out, [])

    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        return StepRule(lambda g: (g,), inherit=True)

    def limit(self, op, model, xs, layer, name):
        from ..tp.series import Scalar
        return model.tape.scale(xs[0], Scalar(1.0), name)

    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(conformance_graph, optimizers=("adam",), tol=0.4,
                               kwargs=(("base", {"in": 16, "width": 32, "out": 8}),
                                       ("seq", 4), ("batch", 2)))


def conformance_graph():
    g = Graph()
    d_in, width, out = g.dim("in"), g.dim("width", width=1), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    g.loss(g.linear(g.act(g.linear(x, width, "W_in"), "relu"), out, "W_out"), kind="mse")
    return g
