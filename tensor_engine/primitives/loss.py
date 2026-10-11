"""Training objectives as graph primitives."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .. import rules
from ..assumptions import Stated
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor, total_size
from .base import Primitive


def reduction_divisor(node):
    """Scaling of the coordinates averaged by an MSE objective."""
    prediction = node.inputs[0]
    return total_size(prediction.dims) + sum(prediction.position_sizes, ONE)


def categorical_gradient(node):
    """Scale of a mean categorical gradient: raw class gradient divided by rows."""
    prediction = node.inputs[0]
    if node.attrs.get("class_position"):
        classes = prediction.position_sizes[1]
        rows = total_size(prediction.dims) + prediction.position_sizes[0]
        return -classes / 2 - rows
    classes = prediction.dims[-1].size
    rows = total_size(prediction.dims[:-1]) + sum(prediction.position_sizes, ONE)
    return -classes / 2 - rows


@dataclass(frozen=True)
class Reduction:
    """The feature axes reduced by a mean MSE objective."""

    feature_dims: tuple

    def finite_divisor(self, prediction) -> int:
        return prediction.numel()

    def limit_divisor(self, node, layout) -> tuple[float, int]:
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
        graph._check_inputs((prediction,) if target is None else (prediction, target), op_name)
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
        key_objective = auxiliary and kind == "cross_entropy" and prediction.position_axes == 2
        if key_objective and any(size != ONE for size in prediction.position_sizes):
            raise NotImplementedError(f"{op_name}: key objective requires fixed position axes")
        if prediction.position_axes > 1 and not key_objective:
            raise NotImplementedError(
                f"{op_name}: pairwise prediction {prediction.name!r} is unsupported"
            )
        if kind == "cross_entropy" and not prediction.dims and not key_objective:
            raise NotImplementedError(f"{op_name}: featureless cross_entropy is unsupported; requires a class feature axis")
        if auxiliary and not key_objective:
            raise NotImplementedError(f"{op_name}: auxiliary objectives are unsupported")
        if prediction in graph.losses:
            raise ValueError(f"tensor {prediction.name!r} already feeds a loss")
        if kind == "mse":
            if target is None:
                target = graph.input(f"{op_name}_target", prediction.dims, encoding="dense")
                target.input_scale_from = prediction
                target.position_axes = prediction.position_axes
                target.position_sizes = prediction.position_sizes
                assumed_target_scale = True
            else:
                assumed_target_scale = False
            if prediction.dims != target.dims or prediction.position_sizes != target.position_sizes:
                raise ValueError(f"{op_name}: MSE operand layouts differ; broadcasting is unsupported")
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
                           position_axes=0, position_sizes=(), loss=kind, auxiliary=auxiliary, reduction=reduction,
                           class_position=2 if key_objective else None,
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
        if not op.attrs.get("class_position") and op.inputs[0].dims[-1].size != ONE:
            raise NotImplementedError(
                f"{op.output.name}: growing-class cross-entropy requires logarithmic objective terms"
            )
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
            return [g + categorical_gradient(op)]
        if op.attrs.get("identical_operands"):
            return []
        reduction = -reduction_divisor(op)
        scale = mono_max(x + reduction for x in self._scales(op, xs))
        return rules._keep(g + scale, g + scale)

    @staticmethod
    def reduction(op):
        return Reduction(op.inputs[0].dims)

    @staticmethod
    def _scales(op, xs):
        """Apply the declared scale of an automatically constructed MSE target."""
        if op.attrs.get("assumed_target_scale"):
            return xs[0], xs[0]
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
        feature_boundary = prediction.ndim - feature_axes
        if prediction.dim() != target.dim() or prediction.shape[0] != target.shape[0] \
                or prediction.shape[feature_boundary:] != target.shape[feature_boundary:]:
            raise ValueError(
                f"{op.output.name}: automatic MSE target shape {tuple(target.shape)} "
                f"cannot match prediction shape {tuple(prediction.shape)}"
            )
        positions = prediction.shape[1:feature_boundary]
        available = target.shape[1:feature_boundary]
        if len(positions) != len(available) or any(want > have for want, have in zip(positions, available)):
            raise ValueError(
                f"{op.output.name}: automatic MSE target shape {tuple(target.shape)} "
                f"cannot match prediction shape {tuple(prediction.shape)}"
            )
        slices = (slice(None),) + tuple(slice(0, size) for size in positions) + (slice(None),) * feature_axes
        return target[slices]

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

    @staticmethod
    def _check_nonempty(op, shape):
        if math.prod(shape) == 0:
            raise ValueError(f"{op.output.name}: empty executed objective shape {tuple(shape)}")

    def objective(self, op, prediction, target, reduction=None):
        import torch
        from .. import torch_ops
        reduction = op.attrs["reduction"] if reduction is None else reduction
        if reduction != op.attrs["reduction"]:
            raise NotImplementedError(
                f"{op.output.name}: reduction override {reduction!r} conflicts with declared "
                f"{op.attrs['reduction']!r}"
            )
        self._check_nonempty(op, prediction.shape)
        if op.attrs.get("class_position"):
            rows = self._key_rows(op, prediction)
            if target.shape != (len(rows),) or target.dtype != torch.long:
                raise ValueError(f"{op.output.name}: key objective requires one integer target per row")
            visible = torch.isfinite(rows).any(dim=1)
            if not (visible == (target >= 0)).all():
                raise ValueError(f"{op.output.name}: target retention must match visible key rows")
            retained = target >= 0
            if not retained.any():
                raise ValueError(f"{op.output.name}: no visible categorical objective rows")
            chosen = target[retained]
            if (chosen >= rows.shape[1]).any() or not rows[retained].gather(1, chosen[:, None]).isfinite().all():
                raise ValueError(f"{op.output.name}: categorical target must name a visible key")
            return torch_ops.cross_entropy(rows[retained], target[retained], reduction="mean")
        if op.attrs["loss"] == "cross_entropy" and not target.is_floating_point() and (target == -100).any():
            raise NotImplementedError(f"{op.output.name}: ignored cross-entropy targets are unsupported")
        if op.attrs["loss"] == "mse":
            if prediction.shape != target.shape:
                raise ValueError(
                    f"{op.output.name}: MSE operands have execution shapes {tuple(prediction.shape)} and "
                    f"{tuple(target.shape)}; broadcasting is unsupported"
                )
            values = torch_ops.mse_loss(prediction, target, reduction="none")
            return values.sum() / self.reduction(op).finite_divisor(prediction)
        if prediction.shape[-1] == 1:
            raise ValueError(f"{op.output.name}: single-class cross-entropy is structurally zero and unsupported")
        return torch_ops.cross_entropy(prediction, target, reduction=reduction, name=op.output.name)

    @staticmethod
    def _key_rows(op, prediction):
        import torch
        Loss._check_nonempty(op, prediction.shape)
        if prediction.ndim != 3 + len(op.inputs[0].dims):
            raise ValueError(f"{op.output.name}: key objective execution rank does not match its layout")
        if (torch.isnan(prediction) | torch.isposinf(prediction)).any():
            raise ValueError(f"{op.output.name}: key objective contains NaN or positive infinity")
        return prediction.movedim(2, -1).reshape(-1, prediction.shape[2])

    def training_objective(self, op, operands, target, reduction=None):
        """Evaluate an executed graph objective, using external targets only when they are not operands."""
        prediction = operands[0]
        graph_target = operands[1] if len(operands) == 2 else target
        if op.attrs["loss"] == "mse":
            graph_target = self.execution_target(op, prediction, graph_target)
        return self.objective(op, prediction, graph_target, reduction)

    def validation_target(self, op, prediction, data=None):
        """Construct the external target used by finite conformance measurements."""
        import torch
        if op.attrs["loss"] == "mse":
            return None
        if op.attrs.get("class_position"):
            if data is not None and data.targets is not None:
                raise NotImplementedError(f"{op.output.name}: key objective requires a uniform visible-key target law")
            rows = self._key_rows(op, prediction)
            visible = torch.isfinite(rows)
            retained = visible.any(dim=1)
            target = torch.full((len(rows),), -1, dtype=torch.long, device=prediction.device)
            target[retained] = torch.multinomial(visible[retained].double(), 1).squeeze(1)
            return target
        if len(op.inputs[0].dims) != 1:
            raise NotImplementedError(
                f"{op.output.name}: cross-entropy over {op.inputs[0].name}'s "
                f"{len(op.inputs[0].dims)} feature dims"
            )
        classes = prediction.shape[-1]
        layout = prediction.shape[:-1]
        if data is None or data.targets is None:
            return torch.randint(0, classes, layout, device=prediction.device)
        probabilities = torch.as_tensor(data.targets, dtype=torch.float64, device=prediction.device)
        if probabilities.shape != (classes,):
            raise ValueError(f"{op.output.name}: target law must have {classes} class probabilities")
        return torch.multinomial(probabilities, prediction.numel() // classes, True).reshape(layout)

    def validation_objective(self, op, prediction, target, batch, values):
        """Evaluate this objective for a finite conformance measurement."""
        if op.attrs["loss"] == "mse":
            target_name = op.inputs[1].name
            if target_name not in values:
                raise RuntimeError(f"{op.output.name}: executed MSE target {target_name!r} is unavailable")
            target = values[target_name][-1]
            target = self.execution_target(op, prediction, target)
        return self.objective(op, prediction, target)

    def certificate_seed(self, op, prediction, forward, cfg):
        """Return the coefficient certificate's initial gradient reading."""
        from ..claims import coefficient_certificates as cc
        if op.attrs.get("class_position"):
            return cc.Unavailable(f"{op.output.name}: key-objective coefficient statistics require visible-key laws")
        if op.attrs["loss"] != "cross_entropy":
            return cc.Unavailable(
                f"{op.output.name}: coefficient certificate for {op.attrs['loss']} loss is not implemented"
            )
        if len(prediction.dims) != 1:
            return cc.Unavailable(
                f"{op.output.name}: cross-entropy coefficient statistics require one feature axis"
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

    @staticmethod
    def validate_trace_prediction(name, kind, prediction):
        from ..frontend import FrontendError
        if kind != "cross_entropy":
            return
        roles = [axis.role for axis in prediction.axes]
        class_axis = 0 if len(roles) == 1 else 1
        if class_axis != len(roles) - 1 or roles[class_axis] != "feat":
            raise FrontendError(f"{name}: cross_entropy requires the physical class axis "
                                f"{class_axis} to be the trailing feature axis")

    def validate_recorded(self, builder, node):
        """Reject MSE broadcasting before inferring dimensions of any operand."""
        import torch.nn as nn
        from ..frontend import FrontendError
        module = builder.modules[0].get(node.target) if node.op == "call_module" else None
        if node.target is not self.traced()[1] and not isinstance(module, nn.MSELoss):
            return
        prediction = node.args[0] if node.args else node.kwargs["input"]
        target = node.args[1] if len(node.args) > 1 else node.kwargs["target"]
        if builder.shapes(prediction) != builder.shapes(target):
            raise FrontendError(f"{node.name}: MSE operand shapes differ; broadcasting is unsupported")

    def trace(self, builder, node, args):
        import torch.nn as nn
        from ..frontend import FrontendError, Value
        prediction_node = node.args[0] if node.args else node.kwargs["input"]
        target_node = node.args[1] if len(node.args) > 1 else node.kwargs["target"]
        prediction, target = builder.val(prediction_node), builder.val(target_node)
        if prediction.kind != "float" or target.kind not in ("ids", "float"):
            raise FrontendError(f"{node.name}: loss needs a floating prediction and tensor target")
        module = builder.modules[0].get(node.target) if node.op == "call_module" else None
        kind = "cross_entropy" if node.target is self.traced()[0] or isinstance(module, nn.CrossEntropyLoss) else "mse"
        if kind == "mse" and target.kind != "float":
            raise FrontendError(f"{node.name}: MSE requires floating graph targets")
        self.validate_trace_target(node.name, kind, target)
        self.validate_trace_prediction(node.name, kind, prediction)
        index = 6 if kind == "cross_entropy" else 4
        reduction = (tuple(modules[node.target].reduction for modules in builder.modules)
                     if node.op == "call_module" else builder.literal(node, index, "reduction", "mean"))
        if len(set(reduction)) != 1 or reduction[0] not in ("mean", "sum"):
            raise FrontendError(f"{node.name}: loss supports reduction='mean' or 'sum', not {reduction[0]!r}")
        weights = (tuple(modules[node.target].weight for modules in builder.modules)
                   if isinstance(module, nn.CrossEntropyLoss) else
                   builder.literal(node, 2 if kind == "cross_entropy" else 5, "weight"))
        if any(weight is not None for weight in weights):
            raise FrontendError(f"{node.name}: {kind} does not support weight")
        unsupported = (("size_average", 3, None), ("ignore_index", 4, -100),
                       ("reduce", 5, None), ("label_smoothing", 7, 0.0)) if kind == "cross_entropy" else (
                       ("size_average", 2, None), ("reduce", 3, None))
        if node.op == "call_module":
            unsupported = (("ignore_index", 4, -100), ("label_smoothing", 7, 0.0)) if kind == "cross_entropy" else ()
        for option, position, default in unsupported:
            value = (tuple(getattr(modules[node.target], option) for modules in builder.modules)
                     if node.op == "call_module" else builder.literal(node, position, option, default))
            if len(set(value)) != 1 or value[0] != default:
                raise FrontendError(f"{node.name}: {kind} does not support {option}={value[0]!r}")
        out = builder.g.loss(prediction.tensor, kind=kind, name=node.name,
                             target=target.tensor if kind == "mse" else None, reduction=reduction[0])
        builder.g.losses[prediction.tensor].attrs["target_node"] = target_node.name
        return Value(out, [])

    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        return StepRule(lambda g: (g,), inherit=True)

    def first_step_seeds(self, op, prediction, sc, target_probs=None):
        """Backward-signal statistics for this objective and its iid Gram probe."""
        if op.attrs.get("class_position"):
            raise NotImplementedError(f"{op.output.name}: key-objective first-step statistics require visible-key laws")
        if op.attrs["loss"] != "cross_entropy":
            raise NotImplementedError(f"{op.output.name}: first-step constants for {op.attrs['loss']} loss")
        if len(op.inputs[0].dims) != 1:
            raise NotImplementedError(
                f"{op.output.name}: cross-entropy first-step statistics require one feature axis"
            )
        from .. import constants
        from ..step_constants import _loss_stat, scaled
        classes = sc.ctx.numel(op.inputs[0].dims)
        from .base import position_lengths
        rows = math.prod(position_lengths(op.inputs[0], replace(sc.ctx, seq_len=sc.seq_len)))
        if sc.batch <= 0 or rows <= 0 or classes <= 0:
            raise ValueError(f"{op.output.name}: empty executed objective (batch={sc.batch}, rows={rows}, classes={classes})")
        raw = constants.cross_entropy_gradient_ms(classes, prediction.rms)
        sc.loss_divisor = rows
        divisor = sc.batch * rows
        ms = raw / divisor ** 2
        raw_energy = classes * raw
        energy = raw_energy / rows ** 2
        uses = replace(sc, seq_len=rows).uses_of(prediction)
        seed = _loss_stat(classes, raw, rows, target_probs, raw_energy, prediction, uses)
        iid = _loss_stat(classes, raw, rows, None, raw_energy)
        rule = self.first_step(op, [prediction], (1.0, 0.0), sc)
        seed = scaled(rule.backward(seed)[0], 1 / divisor)
        iid = scaled(rule.backward(iid)[0], 1 / divisor)
        return seed, iid, ms, energy

    def limit(self, op, model, xs, layer, name):
        self._check_nonempty(op, xs[0].shape)
        from ..tp.series import Scalar
        if op.attrs["loss"] == "mse":
            if xs[0].shape != xs[1].shape:
                raise ValueError(
                    f"{op.output.name}: MSE operands have limit shapes {xs[0].shape} and {xs[1].shape}"
                )
            difference = model.tape.add(xs[0], model.tape.scale(xs[1], Scalar(-1.0)))
            divisor, power = self.reduction(op).limit_divisor(difference, model.tape.layout)
            return model.tape.bilinear(lambda a, b: (a * b).sum() / divisor,
                                       difference, difference, (), moment=op.inputs[0].dims,
                                       shift=-power, name=name)
        node = xs[0]
        self._check_limit_classes(op, model)
        if hasattr(model, "objective_targets"):
            target = self.limit_target(op, node, model.objective_targets)
        else:
            raise RuntimeError(f"{op.output.name}: cross-entropy limit execution requires targets")
        target = target.clone()
        model.objective_samples[op] = target
        return model.tape.smooth(lambda a: self.objective(op, a, target),
                                 [node], [None], (), name=name)

    @staticmethod
    def limit_target(op, node, targets):
        from ..torch_ops import validate_ce_target
        validate_ce_target(node.shape, targets, op.output.name)
        return targets

    def limit_seeds(self, op, model, nodes, targets):
        """Return the tape seeds for every differentiable objective operand."""
        node = nodes[0]
        self._check_nonempty(op, node.shape)
        import torch
        import torch.nn.functional as F
        from ..tp.series import Series, par_generic
        if op.attrs["loss"] == "mse":
            target_node = nodes[1]
            target = target_node.value
            norm, power = self.reduction(op).limit_divisor(node, model.layout)
            seed = (node.value - target).scale(2 / norm, -power)
            return [(node, seed), (target_node, seed.scale(-1))]
        self._check_limit_classes(op, model)
        base = node.value.coef(0)
        base = node.zeros(model.dtype) if base is None else base
        parity = node.value.terms.get(0)
        parity = {} if parity is None else parity.parity
        target = model.objective_samples.get(op)
        if target is None:
            raise RuntimeError(f"{op.output.name}: objective target was not retained during forward")
        expected_target = self.limit_target(op, node, targets)
        if not torch.equal(target, expected_target):
            raise ValueError(f"{op.output.name}: backward targets conflict with retained forward targets")
        goal = target
        if goal.is_floating_point():
            value = (torch.softmax(base, -1) * goal.sum(-1, keepdim=True) - goal.to(model.dtype))
            retained = torch.ones(goal.shape[:-1], dtype=torch.bool, device=goal.device)
        else:
            retained = goal != -100
            value = torch.zeros_like(base)
            value[retained] = (torch.softmax(base[retained], -1)
                               - F.one_hot(goal[retained], base.shape[-1]).to(model.dtype))
        norm = retained.sum().clamp_min(1)
        value = value / norm
        return [(node, Series.of(value, 0, par_generic(parity)))]

    @staticmethod
    def _check_limit_classes(op, model):
        if op.attrs.get("class_position"):
            raise NotImplementedError(f"{op.output.name}: key-position categorical limit requires visible-key target laws")
        dims = op.inputs[0].dims
        if model.tape.layout.grows(dims[-1]):
            raise NotImplementedError(
                f"{op.output.name}: growing-class cross-entropy requires logarithmic objective terms "
                "and categorical target laws"
            )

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
