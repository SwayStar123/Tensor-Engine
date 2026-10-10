"""Training objectives as graph primitives."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .. import rules
from ..assumptions import Stated
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor, total_size
from .base import Primitive


@dataclass(frozen=True)
class Reduction:
    """The coordinate axes reduced by one objective."""

    feature_dims: tuple
    positions: object
    kind: str

    @property
    def exponent(self):
        return -(total_size(self.feature_dims) + self.positions) if self.kind == "mean" else ONE

    def finite_divisor(self, prediction) -> int:
        if self.kind == "sum":
            return 1
        return prediction.numel()

    def limit_divisor(self, node, layout) -> tuple[float, int]:
        if self.kind == "sum":
            return 1.0, 0
        prefix = node.shape[:-len(self.feature_dims)] if self.feature_dims else node.shape
        base = math.prod(prefix) * math.prod(layout.base[d.name] for d in self.feature_dims)
        power = sum(1 for d in self.feature_dims if layout.grows(d))
        return float(base), power


class Loss(Primitive):
    """Loss execution and scaling rules."""

    kind = "loss"
    measured = False
    terminal = True
    limit_masked = True
    builders = ("loss",)
    equivariant = True
    _DEFAULT_TARGET = Stated(
        "MSE target scale",
        "an automatically constructed MSE target has the same scale as the prediction",
    )
    _NONCANCELLATION = Stated(
        "MSE operand noncancellation",
        "distinct MSE operands do not cancel at the scale being derived",
    )

    def stated(self, op, assumptions=None):
        stated = [self._NONCANCELLATION] if op.attrs["loss"] == "mse" and not op.attrs.get("identical_operands") else []
        if op.attrs.get("assumed_target_scale"):
            stated.append(self._DEFAULT_TARGET)
        return tuple(stated)

    @staticmethod
    def loss(graph: Graph, prediction: Tensor, kind: str = "cross_entropy", name: str | None = None,
             target: Tensor | None = None, auxiliary: bool = False, reduction: str = "mean",
             weighted: bool = False, ignore_index: int | None = None) -> Tensor:
        op_name = name or f"{prediction.name}_{kind}"
        if kind not in ("cross_entropy", "mse"):
            raise ValueError(f"loss {kind!r}: expected 'cross_entropy' or 'mse'")
        if reduction not in ("mean", "sum"):
            raise ValueError(f"loss {kind!r}: expected reduction 'mean' or 'sum', got {reduction!r}")
        if reduction != "mean":
            raise NotImplementedError(f"{op_name}: reduction {reduction!r} is unsupported; use 'mean'")
        if weighted:
            raise NotImplementedError(f"{op_name}: weighted objectives are unsupported")
        if ignore_index is not None:
            raise NotImplementedError(f"{op_name}: ignored targets are unsupported")
        if prediction.position_axes != 1 and kind != "cross_entropy":
            raise NotImplementedError(
                f"{op_name}: pairwise prediction {prediction.name!r} is unsupported"
            )
        if prediction in graph.losses:
            raise ValueError(f"tensor {prediction.name!r} already feeds a loss")
        if kind == "mse":
            if target is None:
                target = graph.input(f"{op_name}_target", prediction.dims, encoding="dense")
                assumed_target_scale = True
            else:
                assumed_target_scale = False
            Graph._same(prediction, target)
            identical_operands = prediction is target
            if (not identical_operands and prediction.producer is not None and target.producer is not None):
                from . import of
                if of(prediction.producer).equal_at_init(prediction.producer, target.producer) is True:
                    raise ValueError(
                        f"{op_name}: MSE operands {prediction.name!r} and {target.name!r} "
                        "are exactly equal at initialization"
                    )
        elif target is not None:
            raise ValueError(f"{op_name}: cross_entropy target scale is categorical, not a floating graph input")
        output = graph._op(Loss.kind, (prediction,) if target is None else (prediction, target), (), op_name,
                           loss=kind, auxiliary=auxiliary, reduction=reduction,
                           position_scale=graph.seq,
                           assumed_target_scale=assumed_target_scale if kind == "mse" else False,
                           **({"identical_operands": True} if kind == "mse" and identical_operands else {}))
        op = output.producer
        graph.loss_inputs.append(prediction)
        graph.losses[prediction] = op
        prediction.loss = op
        return output

    def forward(self, op, xs, p, ctx):
        if op.attrs["loss"] == "mse":
            if op.attrs.get("identical_operands"):
                return []
            prediction, target = self._scales(op, xs)
            return [2 * prediction, prediction + target, 2 * target]
        return [ONE]

    def delta(self, op, xs, dxs, p, ctx):
        if op.attrs["loss"] == "mse":
            if op.attrs.get("identical_operands"):
                return []
            values = self._scales(op, xs)
            changes = tuple(dxs)
            changes = [x for x in changes if x is not None]
            return [value + change for value in values for change in changes] + [change + change for change in changes]
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        if op.attrs["loss"] == "cross_entropy":
            return [g]
        if op.attrs.get("identical_operands"):
            return []
        reduction = self.reduction(op).exponent
        scale = mono_max(x + reduction for x in self._scales(op, xs))
        return rules._keep(g + scale, g + scale)

    @staticmethod
    def reduction(op, kind=None):
        return Reduction(op.inputs[0].dims, op.attrs["position_scale"],
                         op.attrs["reduction"] if kind is None else kind)

    @staticmethod
    def _scales(op, xs):
        """Apply the declared scale of an automatically constructed MSE target."""
        if op.attrs.get("assumed_target_scale"):
            return xs[0], xs[0] if len(xs) > 1 else None
        return tuple(xs)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def forward_zero(self, op, z, pz):
        return op.attrs["loss"] == "mse" and (op.attrs.get("identical_operands") or all(z))

    def backward_zero(self, op, z, pz):
        if op.attrs["loss"] == "cross_entropy":
            return [False], None
        if op.attrs.get("identical_operands"):
            return [True, True], None
        zero = all(z)
        return [zero, zero], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return not op.attrs.get("identical_operands") and any(d)

    @staticmethod
    def execution_target(op, prediction, target):
        """Give an automatic MSE target the prediction's execution-only position axes."""
        if not op.attrs.get("assumed_target_scale"):
            return target
        feature_axes = len(op.inputs[0].dims)
        for _ in range(prediction.dim() - target.dim()):
            target = target.unsqueeze(target.dim() - feature_axes)
        try:
            return target.expand_as(prediction)
        except RuntimeError as exc:
            raise ValueError(
                f"{op.output.name}: automatic MSE target shape {tuple(target.shape)} "
                f"cannot match prediction shape {tuple(prediction.shape)}"
            ) from exc

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def run(self, op, xs, w, ctx):
        if op.attrs["loss"] == "mse":
            return self.objective(op, xs[0], xs[1])
        raise RuntimeError(f"{op.output.name}: cross-entropy execution requires categorical targets")

    def predict(self, op, xs, ctx):
        raise NotImplementedError(
            f"{op.output.name}: objective moments require an operand correlation model"
        )

    def objective(self, op, prediction, target, reduction=None):
        import torch
        from .. import torch_ops
        reduction = op.attrs["reduction"] if reduction is None else reduction
        if reduction != op.attrs["reduction"]:
            raise NotImplementedError(
                f"{op.output.name}: reduction override {reduction!r} conflicts with declared "
                f"{op.attrs['reduction']!r}"
            )
        if op.attrs["loss"] == "cross_entropy" and not target.is_floating_point() and (target == -100).any():
            raise NotImplementedError(f"{op.output.name}: ignored cross-entropy targets are unsupported")
        if op.attrs["loss"] == "cross_entropy" and prediction.dim() == 3 + len(op.inputs[0].dims):
            rows = prediction.movedim(2, -1).reshape(-1, prediction.shape[2])
            finite = torch.isfinite(rows)
            keep = finite.any(dim=1)
            rows, finite = rows[keep], finite[keep]
            target = target.reshape(-1)
            if target.numel() == 1:
                target = target.expand(keep.numel())
            if target.numel() != keep.numel():
                raise ValueError(f"{op.output.name}: pairwise target has {target.numel()} entries, "
                                 f"expected {keep.numel()}")
            target = target[keep]
            if rows.shape[0] == 0:
                return rows.sum()
            return torch_ops.cross_entropy(rows, target, reduction=reduction)
        if op.attrs["loss"] == "mse":
            values = torch_ops.mse_loss(prediction, target, reduction="none")
            return values.sum() / self.reduction(op, reduction).finite_divisor(prediction)
        return torch_ops.cross_entropy(prediction, target, reduction=reduction)

    def training_objective(self, op, operands, target, reduction=None):
        """Evaluate an executed graph objective, using external targets only when they are not operands."""
        prediction = operands[0]
        graph_target = operands[1] if len(operands) == 2 else target
        if op.attrs["loss"] == "mse":
            graph_target = self.execution_target(op, prediction, graph_target)
        if op.attrs.get("auxiliary"):
            graph_target = self.sample_pairwise_target(prediction)
        return self.objective(op, prediction, graph_target, reduction)

    @staticmethod
    def sample_pairwise_target(prediction, visible=None, generator=None):
        """Draw one categorical target for each pairwise row, including a harmless value for empty rows."""
        import torch
        if visible is None:
            visible = torch.isfinite(prediction)
        rows = visible.movedim(2, -1).reshape(-1, prediction.shape[2])
        live = rows.any(1, keepdim=True)
        choices = torch.where(live, rows, torch.ones_like(rows)).double()
        return torch.multinomial(choices, 1, generator=generator).reshape(prediction.shape[0], -1)

    def validation_target(self, op, shape, batch, positions):
        """Construct the external target used by finite conformance measurements."""
        import torch
        if op.attrs["loss"] == "mse":
            return None
        if op.attrs.get("auxiliary"):
            return None
        prediction = op.inputs[0]
        if len(prediction.dims) != 1:
            raise NotImplementedError(
                f"{op.output.name}: cross-entropy over {prediction.name}'s "
                f"{len(prediction.dims)} feature dims"
            )
        dim = prediction.dims[0]
        classes = max(1, round(shape.base[dim.name] * dim.size.value(shape.ratios)))
        return torch.randint(0, classes, (batch, positions))

    def validation_objective(self, op, prediction, target, batch, values):
        """Evaluate this objective for a finite conformance measurement."""
        if op.attrs["loss"] == "mse":
            target_name = op.inputs[1].name
            if target_name not in values:
                raise RuntimeError(f"{op.output.name}: executed MSE target {target_name!r} is unavailable")
            target = values[target_name][-1]
            target = self.execution_target(op, prediction, target)
        elif op.attrs.get("auxiliary"):
            target = self.sample_pairwise_target(prediction)
        elif prediction.dim() != 3 + len(op.inputs[0].dims):
            target = target[:, :prediction.shape[1]]
        return self.objective(op, prediction, target)

    def certificate_seed(self, op, prediction, forward, cfg):
        """Return the coefficient certificate's initial gradient reading."""
        from ..claims import coefficient_certificates as cc
        if op.attrs["loss"] != "cross_entropy":
            return cc.Unavailable(
                f"{op.output.name}: coefficient certificate for {op.attrs['loss']} loss is not implemented"
            )
        logits = forward[prediction.name]
        if isinstance(logits, cc.Unavailable):
            return cc.Unavailable(f"loss gradient: {logits.reason}")
        if not cc._dominated(logits.ms.x, cc.Mono()):
            return cc.Unavailable(
                f"loss gradient: logits are Theta(1) at init (scale {logits.ms.x}): "
                "E|p - y| has no closed form"
            )
        classes = cfg.size(prediction.dims)
        inverse = classes.inv()
        one_minus = cc.Q(cc.sub(cc.ONE_E, inverse.e))
        return cc._reading(
            inverse * one_minus,
            None,
            "deterministic",
            ("cross_entropy_uniform_gradient",),
            ("vanishing_logits",),
            abs_=inverse * one_minus * cc.C(2),
            exact=True,
        )

    def traced(self):
        import torch.nn.functional as F
        return (F.cross_entropy, F.mse_loss)

    @staticmethod
    def validate_trace_target(name, kind, target):
        from ..frontend import FrontendError
        if kind == "cross_entropy" and target.kind != "ids":
            raise FrontendError(f"{name}: cross_entropy requires integer class targets")

    def trace(self, builder, node, args):
        from ..frontend import FrontendError, Value
        prediction, target = args[:2]
        if prediction.kind != "float" or target.kind not in ("ids", "float"):
            raise FrontendError(f"{node.name}: loss needs a floating prediction and tensor target")
        kind = "cross_entropy" if node.target is self.traced()[0] else "mse"
        self.validate_trace_target(node.name, kind, target)
        index = 6 if kind == "cross_entropy" else 4
        reduction = builder.literal(node, index, "reduction", "mean")
        if len(set(reduction)) != 1 or reduction[0] not in ("mean", "sum"):
            raise FrontendError(f"{node.name}: loss supports reduction='mean' or 'sum', not {reduction[0]!r}")
        unsupported = (("weight", 2, None), ("size_average", 3, None), ("ignore_index", 4, -100),
                       ("reduce", 5, None), ("label_smoothing", 7, 0.0)) if kind == "cross_entropy" else (
                       ("size_average", 2, None), ("reduce", 3, None))
        for option, position, default in unsupported:
            value = builder.literal(node, position, option, default)
            if len(set(value)) != 1 or value[0] != default:
                raise FrontendError(f"{node.name}: {kind} does not support {option}={value[0]!r}")
        out = builder.g.loss(prediction.tensor, kind=kind, name=node.name,
                             target=target.tensor if kind == "mse" else None, reduction=reduction[0])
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
        if op.attrs["loss"] == "mse":
            if xs[0].shape != xs[1].shape:
                raise NotImplementedError(
                    f"{op.output.name}: automatic MSE targets for pairwise limit layouts are unsupported"
                )
            difference = model.tape.add(xs[0], model.tape.scale(xs[1], Scalar(-1.0)))
            divisor, power = self.reduction(op).limit_divisor(difference, model.tape.layout)
            return model.tape.bilinear(lambda a, b: (a * b).sum() / divisor,
                                       difference, difference, (), moment=op.inputs[0].dims,
                                       shift=-power, name=name)
        import torch
        node = xs[0]
        if op.attrs.get("auxiliary"):
            visible = torch.ones(node.shape, dtype=torch.bool) if node.mask is None else ~node.mask
            target = self.sample_pairwise_target(node.zeros(model.dtype), visible, model.gen)
        elif hasattr(model, "objective_targets"):
            target = model.objective_targets[:, :node.shape[1]]
        else:
            raise RuntimeError(f"{op.output.name}: cross-entropy limit execution requires targets")
        target = target.clone()
        model.objective_samples[op] = target
        return model.tape.smooth(lambda a: self._pairwise_objective(op, node, a, target),
                                 [node], [None], (), name=name)

    def limit_seeds(self, op, model, nodes, targets, weights, multiple):
        """Return the tape seeds for every differentiable objective operand."""
        node = nodes[0]
        import torch
        import torch.nn.functional as F
        from ..tp.series import Series, par_generic
        if weights is not None:
            raise NotImplementedError(f"{op.output.name}: weighted objectives are unsupported")
        if op.attrs["loss"] == "mse":
            target_node = nodes[1]
            target = target_node.value
            norm, power = self.reduction(op).limit_divisor(node, model.layout)
            seed = (node.value - target).scale(2 / norm, -power)
            return [(node, seed), (target_node, seed.scale(-1))]
        base = node.value.coef(0)
        base = node.zeros(model.dtype) if base is None else base
        parity = node.value.terms.get(0)
        parity = {} if parity is None else parity.parity
        target = model.objective_samples.get(op)
        if target is None:
            raise RuntimeError(f"{op.output.name}: objective target was not retained during forward")
        if not op.attrs.get("auxiliary") and not torch.equal(target, targets[:, :node.shape[1]]):
            raise ValueError(f"{op.output.name}: backward targets conflict with retained forward targets")
        if len(node.shape) == 3 + len(op.inputs[0].dims):
            if weights is not None:
                raise NotImplementedError(f"{op.output.name}: weighted pairwise cross_entropy is unsupported")
            seed = Series.of(self._pairwise_seed(node, base, target, model.dtype, multiple),
                             0, par_generic(parity))
            return [(node, seed)]
        goal = target
        if goal.is_floating_point():
            value = (torch.softmax(base, -1) * goal.sum(-1, keepdim=True) - goal.to(model.dtype))
            retained = torch.ones(goal.shape[:-1], dtype=torch.bool, device=goal.device)
        else:
            retained = goal != -100
            value = torch.zeros_like(base)
            value[retained] = (torch.softmax(base[retained], -1)
                               - F.one_hot(goal[retained], base.shape[-1]).to(model.dtype))
        if weights is not None:
            value = value * weights[:, :node.shape[1], None].to(model.dtype)
        else:
            norm = retained.sum().clamp_min(1)
            value = value / norm
        return [(node, Series.of(value, 0, par_generic(parity)))]

    def _pairwise_objective(self, op, node, scores, target, reduction="mean"):
        """Evaluate pairwise cross-entropy on exactly the entries retained by the node."""
        if node.mask is not None:
            scores = scores.masked_fill(node.mask, float("-inf"))
        return self.objective(op, scores, target, reduction)

    @staticmethod
    def _pairwise_seed(node, scores, target, dtype, multiple):
        """Gradient of a pairwise objective for the target retained by ``limit``."""
        import torch
        import torch.nn.functional as F
        visible = torch.ones(node.shape, dtype=torch.bool) if node.mask is None else ~node.mask
        live = visible.movedim(2, -1).reshape(-1, node.shape[2]).any(1, keepdim=True)
        logits = scores.masked_fill(~visible, float("-inf")).movedim(2, -1).reshape(-1, node.shape[2])
        probabilities = torch.softmax(torch.where(live, logits, torch.zeros_like(logits)), -1) * live
        chosen = target.reshape(-1)
        if chosen.numel() == 1:
            chosen = chosen.expand(live.numel())
        retained = live.squeeze(1) & (chosen != -100)
        norm = retained.sum().clamp_min(1)
        gradient = torch.zeros_like(probabilities)
        gradient[retained] = (probabilities[retained]
                              - F.one_hot(chosen[retained], node.shape[2]).to(dtype)) / norm
        shape = (node.shape[0], node.shape[1]) + tuple(node.shape[3:]) + (node.shape[2],)
        return gradient.reshape(shape).movedim(-1, 2)

    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(conformance_graph, optimizers=("adam",), tol=0.4,
                               kwargs=(("base", {"in": 16, "width": 32, "out": 8}),
                                       ("seq", 4), ("batch", 2), ("gradient_scale", "init")))


def conformance_graph():
    g = Graph()
    d_in, width, out = g.dim("in"), g.dim("width", width=1), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    g.loss(g.linear(g.act(g.linear(x, width, "W_in"), "relu"), out, "W_out"), kind="mse")
    return g
