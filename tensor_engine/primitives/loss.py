"""Training objectives as graph primitives."""
from __future__ import annotations

from .. import rules
from ..assumptions import Stated
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor
from .base import Primitive


class Loss(Primitive):
    """Loss execution and scaling rules."""

    kind = "loss"
    measured = False
    builders = ("loss",)
    equivariant = True
    _DEFAULT_TARGET = Stated(
        "MSE target scale",
        "an automatically constructed MSE target has the same scale as the prediction",
    )

    def stated(self, op, assumptions=None):
        return (self._DEFAULT_TARGET,) if op.attrs.get("assumed_target_scale") else ()

    @staticmethod
    def loss(graph: Graph, prediction: Tensor, kind: str = "cross_entropy", name: str | None = None,
             target: Tensor | None = None) -> Tensor:
        if kind not in ("cross_entropy", "mse"):
            raise ValueError(f"loss {kind!r}: expected 'cross_entropy' or 'mse'")
        if prediction in graph.losses:
            raise ValueError(f"tensor {prediction.name!r} already feeds a loss")
        op_name = name or f"{prediction.name}_{kind}"
        if kind == "mse":
            if target is None:
                target = graph.input(f"{op_name}_target", prediction.dims, encoding="dense")
                assumed_target_scale = True
            else:
                assumed_target_scale = False
            Graph._same(prediction, target)
        elif target is not None:
            raise ValueError(f"{op_name}: cross_entropy target scale is categorical, not a floating graph input")
        output = graph._op(Loss.kind, (prediction,) if target is None else (prediction, target), (), op_name,
                           loss=kind, assumed_target_scale=assumed_target_scale if kind == "mse" else False)
        op = output.producer
        graph.loss_inputs.append(prediction)
        graph.losses[prediction] = op
        prediction.loss = op
        return output

    def forward(self, op, xs, p, ctx):
        if op.attrs["loss"] == "mse":
            values = xs[:1] if op.attrs.get("assumed_target_scale") else xs
            return [2 * x for x in values]
        return [ONE]

    def delta(self, op, xs, dxs, p, ctx):
        if op.attrs["loss"] == "mse":
            return [x + y + dy for x in xs for y, dy in zip(xs, dxs) if dy is not None]
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        if op.attrs["loss"] == "cross_entropy":
            return [g]
        scale = mono_max(xs)
        return [g + scale, g + scale]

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
        if op.attrs["loss"] == "mse":
            return self.objective(op, xs[0], xs[1])
        # Categorical targets are supplied to ``objective`` by the training driver; keep
        # the logits available here for that call rather than inventing a scalar value.
        return xs[0]

    def predict(self, op, xs, ctx):
        if op.attrs["loss"] == "mse":
            return (2 * (xs[0][0] ** 2 + xs[1][0] ** 2) ** 0.5, 0.0)
        return (1.0, 0.0)

    def objective(self, op, prediction, target, reduction="mean"):
        import torch
        from .. import torch_ops
        if op.attrs["loss"] == "cross_entropy" and prediction.dim() == 3 + len(op.inputs[0].dims):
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
        index = 6 if kind == "cross_entropy" else 4
        reduction = builder.literal(node, index, "reduction", "mean")
        if len(set(reduction)) != 1 or reduction[0] != "mean":
            raise FrontendError(f"{node.name}: loss supports reduction='mean', not {reduction[0]!r}")
        unsupported = (("weight", 2, None), ("size_average", 3, None), ("ignore_index", 4, -100),
                       ("reduce", 5, None), ("label_smoothing", 7, 0.0)) if kind == "cross_entropy" else (
                       ("size_average", 2, None), ("reduce", 3, None))
        for option, position, default in unsupported:
            value = builder.literal(node, position, option, default)
            if len(set(value)) != 1 or value[0] != default:
                raise FrontendError(f"{node.name}: {kind} does not support {option}={value[0]!r}")
        out = builder.g.loss(prediction.tensor, kind=kind, name=node.name,
                             target=target.tensor if kind == "mse" else None)
        builder.g.losses[prediction.tensor].attrs["target_node"] = node.args[1].name
        return Value(out, [])

    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        return StepRule(lambda g: (g,), inherit=True)

    def first_step_seeds(self, op, prediction, sc, target_probs=None):
        """Backward-signal statistics for this objective and its iid Gram probe."""
        if op.attrs["loss"] != "cross_entropy":
            raise NotImplementedError(f"{op.output.name}: first-step constants for {op.attrs['loss']} loss")
        from .. import constants
        from ..step_constants import _loss_stat
        classes = sc.ctx.numel(op.inputs[0].dims)
        raw = constants.cross_entropy_gradient_ms(classes, prediction.rms)
        ms = raw / sc.batch ** 2
        energy = classes * raw
        uses = sc.uses_of(prediction)
        seed = _loss_stat(classes, ms, sc.batch, sc.seq_len, target_probs, energy, prediction, uses)
        iid = _loss_stat(classes, ms, sc.batch, sc.seq_len, None, energy)
        rule = self.first_step(op, [prediction], (1.0, 0.0), sc)
        seed = rule.backward(seed)[0]
        iid = rule.backward(iid)[0]
        return seed, iid, ms, energy

    def limit(self, op, model, xs, layer, name):
        from ..tp.series import Scalar
        return model.tape.scale(xs[0], Scalar(1.0), name)

    def limit_seed(self, op, model, node, targets, weights, multiple):
        import torch
        import torch.nn.functional as F
        from ..tp.series import Series, par_generic
        base = node.value.coef(0)
        base = node.zeros(model.dtype) if base is None else base
        parity = node.value.terms.get(0)
        parity = {} if parity is None else parity.parity
        if len(node.shape) == 3 + len(op.inputs[0].dims):
            if op.attrs["loss"] != "cross_entropy":
                raise NotImplementedError(f"{op.output.name}: pairwise {op.attrs['loss']} loss")
            return Series.of(model._objective_seed(node, base), 0, par_generic(parity))
        goal = targets[:, :node.shape[1]]
        if op.attrs["loss"] == "mse":
            target_node = model.values[(op.inputs[1].name, model._final_layer(op.inputs[1]))]
            target = target_node.value
            norm = node.shape[0] if multiple else node.value.coef(0).numel()
            return (node.value - target).scale(2 / norm)
        if weights is not None:
            dist = goal.to(model.dtype) if goal.is_floating_point() else F.one_hot(goal, base.shape[-1]).to(model.dtype)
            value = (torch.softmax(base, -1) - dist) * weights[:, :node.shape[1], None].to(model.dtype)
        else:
            norm = node.shape[0] if multiple else goal.numel()
            value = (torch.softmax(base, -1) - F.one_hot(goal, base.shape[-1]).to(model.dtype)) / norm
        return Series.of(value, 0, par_generic(parity))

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
