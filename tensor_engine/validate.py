"""Conformance: measure the scales the engine derives, in torch, and compare exponents.

The engine's exponents are claims about a real computation. This runs a graph through `GraphModel`
at several sizes along one scaling axis and fits, for every tensor and parameter, the log-log slope
of
  * forward:  RMS of each tensor at init (`Derivation.forward`);
  * grad:     RMS of the loss gradient w.r.t. each tensor (`Derivation.grad`);
  * param:    RMS of the gradient w.r.t. each *stored* parameter (multiplier + `ParamResult.grad`);
  * delta:    RMS change of each tensor after one optimizer step with the engine's rules
              (`Derivation.delta`);
and reports where the measured slope and the engine's exponent disagree. It is a validation of the
theory (an experiment), never an input to a derivation.

Conventions matching the engine's: each loss primitive declares its reduction; block tensors are averaged over layers.
Finite sizes bias slopes towards zero; compare with a tolerance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

from .assumptions import GradientScale
from .exponents import ONE, Mono
from .onset import forward_sweep, onset
from .primitives import of
from .primitives.base import position_lengths
from .solve import Derivation, derive_for
from .torch_model import GraphModel, Shape, param_groups
from .torch_optim import EngineOptimizer
from .frontend import _MULTIPLIERS, _symbolic_trace, set_multiplier_values


class UnsupportedMeasurementError(RuntimeError):
    """A module executor cannot observe a quantity required by the traced graph."""


@dataclass
class Check:
    quantity: str        # forward / grad / param / delta
    name: str            # tensor or parameter name
    engine: float        # the engine's exponent along the axis
    measured: float      # fitted log-log slope

    @property
    def error(self) -> float:
        return self.measured - self.engine

    def exceeds(self, tol: float) -> bool:
        """Whether the measured slope is off the engine's by more than ``tol``. A NaN error exceeds every tolerance
        (a plain ``abs(error) > tol`` passes it)."""
        return not abs(self.error) <= tol

    def __str__(self) -> str:
        return f"{self.quantity:7s} {self.name:16s} engine {self.engine:+.2f} measured {self.measured:+.2f}"


@dataclass(frozen=True)
class ConformanceCase:
    """How to measure one primitive (`Primitive.conformance_case`): a small graph using it, measured by `conformance`
    along each of ``axes`` under each optimizer of ``optimizers`` (names from `calculus.transform_named`, so the case
    holds no torch objects), with a tolerance on |measured - engine| and the known, explained deviations
    (``expected``: {(quantity, tensor or parameter name): reason}, or {(axis, quantity, name): reason} for a deviation
    along one axis only). ``kwargs`` go to `conformance` (base sizes,
    ratios, batch, seq, seeds, gradient_scale, ...)."""
    graph: object                                   # () -> Graph
    axes: tuple[str, ...] = ("width",)
    optimizers: tuple[str, ...] = ("adam", "muon")
    tol: float = 0.25
    kwargs: tuple = ()                              # ((key, value), ...) for `conformance`
    expected: tuple = ()                            # (((quantity, name) or (axis, quantity, name), reason), ...)

    def run(self, axis: str, optimizer) -> list[str]:
        """The checks off by more than the tolerance and not expected (empty: the case conforms)."""
        graph = self.graph()
        checks = conformance(graph, optimizer, axis, **dict(self.kwargs))
        got, expected = measured(checks), expected_quantities(graph)
        if not expected:
            raise ValueError("a conformance case must have at least one expected quantity")
        if got != expected:
            raise ValueError(f"missing {expected - got}, unexpected {got - expected}")
        known = {key for key, _ in self.expected}
        return [str(c) for c in checks if c.exceeds(self.tol) and (c.quantity, c.name) not in known
                and (axis, c.quantity, c.name) not in known]


class _Ones(dict):
    def __missing__(self, key):
        return 1.0


def _ratios(axis: str, ratio: float) -> dict:
    """Every scaling axis at 1 except ``axis``."""
    return _Ones({axis: float(ratio)})


# The base eps of the measured step (times each rule's eps exponent). Small enough to leave every rule's damped
# quantity alone, but well above float32's unit roundoff (1.2e-7) relative to it: a damping below the arithmetic's
# noise is not resolved. SOAP at a rank-one gradient needs it (findings 2026-10-02): the float32 gradient is rank
# one only to ~1e-7 relative and the rotation adds ~1e-7 ||G||_F per coordinate; Adam in the rotated basis makes
# every such noise coordinate above eps O(1) or larger, so at eps / ||G||_F ~ 1e-13 the step is dense and huge.
BASE_EPS = 1e-4


def _rms(xs, likes=None) -> float:
    """RMS over a tensor's entries (block tensors: averaged over layers), leaving out the entries that are -inf in
    ``likes`` (default: the tensors themselves): a key mask's masked scores are not part of its scale (`keymask`)."""
    def ms(x, like) -> float:
        x = x.detach().double()[~torch.isneginf(like.detach())]
        return x.pow(2).mean().item() if x.numel() else 0.0
    return math.sqrt(float(np.mean([ms(x, y) for x, y in zip(xs, xs if likes is None else likes)])))


def _positions(seq: int, positions: Mono, ratios) -> int:
    """The number of positions executed: ``seq`` scaled by how the positions grow."""
    return int(round(seq * positions.value(ratios)))


def _input_positions(tensor, graph, shape, T):
    source = tensor.input_scale_from or tensor
    ctx = SimpleNamespace(seq_len=T, size=lambda dim: shape.size(graph, dim.name))
    return position_lengths(source, ctx)


def _inputs(graph, shape: Shape, batch: int, T: int, derivation: Derivation | None = None) -> dict:
    """A random value of every graph input, drawn from its encoding (`torch_ops.ENCODINGS`) in graph order: ids
    uniform over the first dim of an input built from ids (one-hot), the position index, unit Gaussian dense
    features."""
    from .torch_ops import ENCODINGS
    values = {}
    for t in (t for t in graph.tensors.values() if t.producer is None):
        build = ENCODINGS[t.encoding].build
        if build is None:
            values[t.name] = torch.randn(batch, *_input_positions(t, graph, shape, T),
                                        *(shape.size(graph, d.name) for d in t.dims))
            continue
        size = shape.size(graph, t.dims[0].name)
        from_ids = ENCODINGS[t.encoding].from_ids
        layout = (batch, *_input_positions(t, graph, shape, T))
        ids = torch.randint(0, size, layout) if from_ids else torch.zeros(layout, dtype=torch.long)
        values[t.name] = build(ids, size)
    if derivation is not None:
        for prediction in graph.loss_inputs:
            op = graph.losses[prediction]
            if op.attrs.get("assumed_target_scale"):
                target = op.inputs[1]
                value = values[target.name]
                values[target.name] = value / value.square().mean().sqrt()
                values[target.name] *= derivation.forward[prediction.name].value(shape.ratios)
    return values


def _objective(t, y, targets, batch: int, values=None):
    """Evaluate one primitive-owned objective for finite conformance measurement."""
    op = t.loss
    return of(op).validation_objective(op, y, targets, batch, values)


def measure(graph, optimizer, axis: str, ratios, base: dict, base_depth: dict, *, seq: int = 16, batch: int = 4,
            base_lr: float = 1e-3, base_eps: float = BASE_EPS, seeds: int = 3, assumptions=None,
            init_independent_of=("depth",), derivation: Derivation | None = None, positions: Mono = ONE,
            rules: dict | None = None):
    """Per ratio along ``axis``: RMS of every quantity, averaged over seeds. Returns
    (derivation, rules, {ratio: {(quantity, name): value}}).

    ``rules``: the rendered parameterization to run instead of the derivation's own (e.g. one weight's init changed to
    test a rule against the derived one).

    ``positions``: how the number of positions executed grows with the axes (``seq`` at the base), e.g.
    ``Mono.of(seq=1)`` along a sequence-length axis; default fixed.
    Inputs follow their encoding; targets and reduction follow the registered objective."""
    from .parameterize import parameterize
    kwargs = {} if assumptions is None else {"assumptions": assumptions}
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of, **kwargs)
    rules = rules or parameterize(d, optimizer)
    out = {}
    for ratio in ratios:
        shape = Shape(base, _ratios(axis, ratio), base_depth)
        T = _positions(seq, positions, shape.ratios)
        acc: dict[tuple[str, str], list[float]] = {}
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape)
            inputs = _inputs(graph, shape, batch, T, d)
            logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
            targets = {
                t: of(graph.losses[t]).validation_target(graph.losses[t], y)
                for t, y in zip(graph.loss_inputs, logits)
            }
            executed = {name: [value] for name, value in inputs.items()}
            executed.update(rec)
            sum(_objective(t, y, targets[t], batch, executed) for t, y in zip(graph.loss_inputs, logits)).backward()
            for name, xs in rec.items():
                acc.setdefault(("forward", name), []).append(_rms(xs))
                if all(x.grad is not None for x in xs):
                    acc.setdefault(("grad", name), []).append(_rms([x.grad for x in xs], xs))
            for key, p in model.params.items():
                name = key.rsplit("__", 1)[0]
                if p.grad is not None:
                    acc.setdefault(("param", name), []).append(p.grad.pow(2).mean().item())
            before = {n: [x.detach().clone() for x in xs] for n, xs in rec.items()}
            opt = EngineOptimizer(param_groups(model, base_lr, base_eps, optimizer=optimizer))
            opt.step()
            with torch.no_grad():
                _, rec2 = model(None, record=True, inputs=inputs)
            for name, xs in rec2.items():
                # entries masked (-inf) before or after the step are left out of the change
                diffs = [torch.where(torch.isneginf(a) | torch.isneginf(b), float("-inf"), a - b)
                         for a, b in zip(xs, before[name])]
                acc.setdefault(("delta", name), []).append(_rms(diffs))
        out[ratio] = {k: (math.sqrt(np.mean(v)) if k[0] == "param" else float(np.mean(v))) for k, v in acc.items()}
    return d, rules, out


def conformance(graph, optimizer, axis: str, ratios=(1, 2, 4), base: dict | None = None,
                base_depth: dict | None = None, gradient_scale: GradientScale | str = GradientScale.TRAINING, **kwargs) -> list[Check]:
    """Compare engine exponents with measured GraphModel slopes along one axis.

    Args:
        graph: Hand-built structural graph to execute.
        optimizer: Descriptor used for derivation and executed updates.
        axis: Scaling axis varied by ``ratios``.
        ratios: At least three scale ratios used for slope fitting.
        base: Base sizes for width-like dimensions.
        base_depth: Base sizes for depth axes.
        gradient_scale: Init-independent or training-correlated gradient assumption.
        **kwargs: CPU measurement options accepted by :func:`measure`.

    Returns:
        A check for every measured tensor and parameter quantity.

    Assumptions:
        Measurements execute :class:`torch_model.GraphModel`; comparison uses the
        graph's primitive rules and the explicitly selected gradient-scale assumption.

    Gradients are measured at init. ``gradient_scale="init"`` compares them with the engine's init-scale
    gradients (sums over independent terms, CLT); the default "training" scale assumes training has
    correlated those sums, which a measurement at init cannot confirm. Stream starts are recorded literally,
    whereas onset models a typical layer including earlier residual updates: freezing the stream input
    can raise unexpected zero RMS for its delta (see ``expected_quantities``)."""
    d, rules, data = measure(graph, optimizer, axis, ratios, base, base_depth or {}, **kwargs)
    return _checks(graph, d, rules, optimizer, axis, ratios, data, gradient_scale,
                   init_independent_of=kwargs.get("init_independent_of", ("depth",)),
                   positions=kwargs.get("positions", ONE), seq=kwargs.get("seq", 16))


def _checks(graph, d, rules, optimizer, axis, ratios, data, gradient_scale, *,
            init_independent_of, positions, seq) -> list[Check]:
    """Fit measurements and compare them with a derivation (shared by both torch executors)."""
    keys = set(data[ratios[0]])
    for ratio in ratios:
        if set(data[ratio]) != keys:
            raise ValueError(f"quantities not measured at every ratio {tuple(ratios)} along {axis}: "
                             f"ratio {ratio}, missing {keys - set(data[ratio])}, extra {set(data[ratio]) - keys}")
    grads = d
    if gradient_scale != d.assumptions.gradient_scale:
        grads = derive_for(graph, optimizer, replace(d.assumptions, gradient_scale=gradient_scale),
                           init_independent_of=init_independent_of)
    x = np.log(np.array(ratios, dtype=float))
    if positions.get(axis) != 0:   # the executed (rounded) positions, in units of the axis
        x = np.log(np.array([_positions(seq, positions, _ratios(axis, r)) for r in ratios],
                            dtype=float)) / float(positions.get(axis))
    structural_zero = _structural_zeros(graph)
    checks = []
    for key in data[ratios[0]]:
        quantity, name = key
        ys = [data[r][key] for r in ratios]
        if not all(math.isfinite(y) and y >= 0 for y in ys):
            raise ValueError(f"{quantity} {name}: non-finite or negative RMS {ys} along {axis}")
        if any(y == 0 for y in ys):
            # only a zero the engine predicts (`onset`: zero-initialised parameters) is left out, and only if it is
            # exactly zero at every ratio
            if all(y == 0 for y in ys) and structural_zero(quantity, name):
                continue
            raise ValueError(f"{quantity} {name}: unexpected zero RMS {ys} along {axis}")
        slope = float(np.polyfit(x, np.log(ys), 1)[0])
        if not math.isfinite(slope):
            raise ValueError(f"{quantity} {name}: non-finite slope from {ys} along {axis}")
        if quantity == "forward":
            producer = graph.tensors[name].producer if name in graph.tensors else None
            if producer is not None and producer.param is not None and producer.param.zero_init:
                continue        # by convention the engine reports a zero-init parameter's grown size
            m = d.forward.get(name)
        elif quantity == "grad":
            m = grads.grad.get(name)
        elif quantity == "delta":
            m = d.delta.get(name)
        else:
            r = grads.params.get(name)
            m = None if r is None else rules[name].multiplier + r.grad
        if m is None:
            raise ValueError(f"{quantity} {name}: the derivation has no exponent to compare with")
        # the engine's slope over the same range (an envelope's slope can vary along the axis)
        engine = float(np.polyfit(np.log(np.array(ratios, dtype=float)),
                                  [math.log(m.value(_ratios(axis, r))) for r in ratios], 1)[0])
        checks.append(Check(quantity, name, engine, slope))
    return checks


class _ModuleRecorder(torch.fx.Interpreter):
    """Execute the user's FX graph and retain the tensor value produced by every node."""

    def __init__(self, model, stacks):
        super().__init__(_symbolic_trace(model))
        self.values = {}
        self.positions = _node_positions(self.module, stacks)
        self.streams = {prefix: [] for prefix in stacks}
        self.stream_ends = {prefix: max(position[2] for position in self.positions.values()
                                       if position[0] == "stack" and position[1] == prefix)
                            for prefix in stacks}

    def run_node(self, node):
        value = super().run_node(node)
        position = self.positions[node.name]
        if (position[0] == "stack" and position[2] == self.stream_ends[position[1]]
                and isinstance(value, torch.Tensor) and value.is_floating_point()):
            if value.requires_grad:
                value.retain_grad()
            self.streams[position[1]].append(value)
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if value.requires_grad:
                value.retain_grad()
            self.values[node.name] = value
        return value


def _node_positions(gm, stacks):
    """Structural FX positions: outside-stack order, or order within each repeated block."""
    positions, outside, block_counts, block_ops = {}, 0, {}, {}
    prefixes = sorted(stacks, key=len, reverse=True)
    for node in gm.graph.nodes:
        paths = node.meta.get("nn_module_stack", {})
        found = None
        for prefix in prefixes:
            for path in paths:
                rest = path.removeprefix(prefix + ".")
                block = rest.split(".", 1)[0]
                if rest != path and block.isdigit():
                    found = (prefix, int(block))
                    break
            if found:
                break
        if found is None:
            positions[node.name] = ("outside", outside)
            outside += 1
        else:
            index = block_counts.get(found, 0)
            positions[node.name] = ("stack", found[0], index)
            block_counts[found] = index + 1
            prefix, block = found
            target = str(node.target).replace(f"{prefix}.{block}.", f"{prefix}.*.")
            block_ops.setdefault(found, []).append((node.op, target))
    for prefix in stacks:
        blocks = sorted((block, ops) for (candidate, block), ops in block_ops.items() if candidate == prefix)
        if blocks and any(ops != blocks[0][1] for _, ops in blocks[1:]):
            summary = {block: [op for op, _ in ops] for block, ops in blocks}
            raise ValueError(f"stack {prefix!r}: blocks differ in node count or op sequence: {summary}")
    return positions


def _recorded_values(recorder, name, position):
    """Floating values at one structural position, across every repeated block."""
    if position[0] == "stream":
        return recorder.streams[position[1]]
    selected = [node for node, candidate in recorder.positions.items() if candidate == position]
    if not selected:
        raise ValueError(f"{name}: traced tensor has no FX node at structural position {position}")
    non_tensors = [node for node in selected if node not in recorder.values]
    if non_tensors:
        raise ValueError(f"{name}: FX nodes {non_tensors} did not produce floating tensors")
    return [recorder.values[node] for node in selected]


def _module_measure(build: Callable, example: Callable, traced, d: Derivation, rules, optimizer, axis: str,
                    ratios, *, base_lr: float, base_eps: float, seeds: int, steps: int, device):
    """Measure one scaling axis on fresh instances of the user's module."""
    exposed = {t.producer if t.producer is not None and of(t.producer).terminal else traced.graph.losses.get(t)
               for t in traced.graph.return_inputs}
    for op in traced.graph.losses.values():
        if op not in exposed:
            raise UnsupportedMeasurementError(f"{op.output.name}: module conformance requires a returned objective operand")

    def objective(outputs):
        tensors = [outputs] if isinstance(outputs, torch.Tensor) else list(outputs)
        if not tensors or not all(isinstance(x, torch.Tensor) for x in tensors):
            raise ValueError("the user's module must return a tensor or a sequence of tensors")
        losses = []
        for tensor, value in zip(traced.graph.return_inputs, tensors, strict=True):
            if tensor.producer is not None and of(tensor.producer).terminal:
                losses.append(value)
            elif tensor in traced.graph.losses:
                op = traced.graph.losses[tensor]
                if "module_class_axis" not in op.attrs:
                    raise UnsupportedMeasurementError(f"{op.output.name}: module objective has no recorded class layout")
                prediction = value.movedim(op.attrs["module_class_axis"], -1)
                target = of(op).validation_target(op, prediction)
                losses.append(_objective(tensor, prediction, target, prediction.shape[0]))
        if not losses:
            raise ValueError("module conformance: no returned objective operands")
        return sum(losses)

    base = dict(traced.bases)
    base.update({depth_axis: 1 for depth_axis in traced.stacks.values()})

    def build_at(values):
        return build(**values) if traced.build_with_keywords else build(values["width"])

    base_model = build_at(base)
    base_positions = _node_positions(_symbolic_trace(base_model), traced.stacks)
    positions = {}
    for name, node in traced.tensor_nodes.items():
        if node not in base_positions:
            raise ValueError(f"{name}: traced FX node {node!r} is absent from the base build")
        positions[name] = base_positions[node]
    for prefix in traced.stacks:
        stream = f"{prefix}.stream"
        if stream in traced.graph.tensors:
            positions[stream] = ("stream", prefix)
    out = {}
    previous_multipliers = dict(_MULTIPLIERS)
    try:
        for ratio in ratios:
            values = {name: value * (ratio if name == axis else 1) for name, value in base.items()}
            values[axis] = round(values[axis])
            acc: dict[tuple[str, str], list[float]] = {}
            for seed in range(seeds):
                torch.manual_seed(seed)
                model = build_at(values).to(device)
                widths = {name: value for name, value in values.items() if name in traced.bases}
                width = widths["width"] if set(widths) == {"width"} else widths
                depths = {name: value for name, value in values.items() if name not in traced.bases}
                marker_ratios = traced.ratios(width, depths)
                set_multiplier_values({name: d.factors[name].value(marker_ratios)
                                       for name in traced.multiplier_names})
                traced.init_(model, rules, width, depths)
                traced.apply_multipliers(model, rules, width, depths, d.factors)
                inputs = tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in example(model))
                model.eval()
                recorder = _ModuleRecorder(model, traced.stacks)
                output = recorder.run(*inputs)
                objective(output).backward()
                recorded = {}
                for name, position in positions.items():
                    xs = _recorded_values(recorder, name, position)
                    recorded[name] = xs
                    acc.setdefault(("forward", name), []).append(_rms(xs))
                    if all(x.grad is not None for x in xs):
                        acc.setdefault(("grad", name), []).append(_rms([x.grad for x in xs], xs))
                before = {name: [x.detach().clone() for x in xs] for name, xs in recorded.items()}
                groups = traced.param_groups(model, rules, width, base_lr, base_eps, depths, optimizer=optimizer)
                opt = EngineOptimizer(groups)
                for step in range(steps):
                    opt.zero_grad()
                    model.train()
                    output = model(*inputs)
                    objective(output).backward()
                    if step == 0:
                        for torch_name, p in model.named_parameters():
                            if p.grad is not None:
                                name = traced.engine_name(torch_name)
                                acc.setdefault(("param", name), []).append(p.grad.pow(2).mean().item())
                    opt.step()
                model.eval()
                with torch.no_grad():
                    after = _ModuleRecorder(model, traced.stacks)
                    after.run(*inputs)
                for name, position in positions.items():
                    xs = _recorded_values(after, name, position)
                    if len(xs) != len(before[name]):
                        raise ValueError(f"{name}: depth-stack recording changed across the optimizer step")
                    acc.setdefault(("delta", name), []).append(_rms([x - y for x, y in zip(xs, before[name])]))
            out[ratio] = {key: (math.sqrt(np.mean(v)) if key[0] == "param" else float(np.mean(v)))
                          for key, v in acc.items()}
    finally:
        _MULTIPLIERS.clear()
        _MULTIPLIERS.update(previous_multipliers)
    return out


def module_conformance(build: Callable, example: Callable, traced, derivation: Derivation, rules: Mapping,
                       optimizer, ratios=(1, 2, 4), *, base_lr: float = 1e-3, base_eps: float = BASE_EPS,
                       seeds: int = 3, steps: int = 1, device="cpu",
                       gradient_scale: GradientScale | str = GradientScale.TRAINING
                       ) -> dict[str, list[Check]]:
    """Measure forward, gradient, and update slopes across traced axes.

    Probes run in eval mode; steps run in training mode. With multiple steps, delta is cumulative and
    comparison uses a one-step prediction. Unsupported traced intermediates fail explicitly.
    """
    if len(ratios) < 3:
        raise ValueError("module conformance requires at least three size ratios")
    if steps < 1:
        raise ValueError("module conformance requires at least one optimizer step")
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError("module conformance requires a positive integer seed count")
    axes = list(dict.fromkeys(traced.stacks.values())) + list(traced.bases)
    if not axes:
        raise ValueError("the trace has no scaling axes")
    result = {}
    for axis in axes:
        base_size = (traced.bases | {name: 1 for name in traced.stacks.values()})[axis]
        sizes = [base_size * ratio for ratio in ratios]
        if any(not math.isfinite(size) or size <= 0 for size in sizes):
            raise ValueError(f"{axis}: ratios produce non-finite or non-positive dimensions {sizes}")
        rounded = [round(size) for size in sizes]
        if any(not math.isclose(size, integer, rel_tol=1e-12, abs_tol=1e-12) for size, integer in zip(sizes, rounded)):
            raise ValueError(f"{axis}: ratios produce fractional dimensions {sizes}")
        executed = tuple(size / base_size for size in rounded)
        data = _module_measure(build, example, traced, derivation, rules, optimizer, axis, executed,
                               base_lr=base_lr, base_eps=base_eps, seeds=seeds, steps=steps, device=device)
        result[axis] = _checks(traced.graph, derivation, rules, optimizer, axis, executed, data, gradient_scale,
                               init_independent_of=("depth",), positions=ONE, seq=16)
        got, expected = measured(result[axis]), expected_quantities(traced.graph)
        if not expected <= got:
            raise UnsupportedMeasurementError(
                f"{axis}: module measurement missing {sorted(expected - got)}")
        if not result[axis]:
            raise ValueError(f"{axis}: module conformance produced no checks")
    return result


def expected_quantities(graph) -> set[tuple[str, str]]:
    """Measurable outputs and trainable parameter gradients, excluding first-step structural zeros.

    Autograd tracks an output only if a differentiable path connects it to a trainable parameter.
    Primitive backward-zero rules with nonzero inputs identify those paths without naming op kinds.
    ``tracks`` is forward requires_grad reachability from trainable parameters, distinct from onset's loss-side ``grad``.
    Stream starts stand for a typical layer in onset, but are recorded literally: a frozen stream input
    can therefore be expected to change yet have zero measured delta, making conformance fail loudly.
    """
    def tracked(op, flags):
        cuts, param_zero = of(op).backward_zero(op, [False] * len(op.inputs), False if op.param else None)
        return (any(flags[t.name] and not cut for t, cut in zip(op.inputs, cuts))
                or (op.param is not None and op.param.trainable and param_zero is False))

    tracks = forward_sweep(graph, tracked, lambda name: False, lambda x, rs: x or any(rs))
    outputs = [t for t in graph.tensors.values() if t.producer is not None and of(t.producer).measured]
    forward = {t.name for t in outputs if t.producer.param is None or not t.producer.param.zero_init}
    candidates = ({("forward", name) for name in forward}
                  | {("grad", t.name) for t in outputs if tracks[t.name]}
                  | {("delta", t.name) for t in outputs}
                  | {("param", name) for name, p in graph.params.items() if p.trainable})
    zero = _structural_zeros(graph)
    return {key for key in candidates if not zero(*key)}


def measured(checks: list[Check]) -> set[tuple[str, str]]:
    """The quantities represented by conformance checks."""
    return {(c.quantity, c.name) for c in checks}


def _structural_zeros(graph):
    """Whether onset predicts a measurement identically zero at the first step."""
    o = onset(graph, strict=False)
    first = {"forward": lambda n: o.nonzero[n] != 0, "grad": lambda n: o.grad[n] != 1,
             "delta": lambda n: o.change[n] != 1, "param": lambda n: o.update[n] != 1}
    return lambda quantity, name: first[quantity](name)


def measure_noise_layers(model: GraphModel, inputs: dict, names=None, pairs: int = 2) -> dict[str, list[tuple[float, float]]]:
    """Mask noise and signal of every recorded tensor, per layer (a block's tensors have one entry per layer, any other
    tensor one): ``{name: [(noise_rms, signal_rms), ...]}``.

    Signal: the RMS of the eval-mode (no dropout) forward at the model's current parameters. Noise: the RMS of the
    difference of two training-mode forwards (independent fresh masks) at the same parameters and inputs, divided by
    sqrt(2) (so it is the RMS of one forward's deviation from the other's mean if the two deviate independently),
    over ``pairs`` independent pairs (mean squares averaged). No gradients, no training; the model's training flag is
    restored. ``names``: restrict to these tensors. With no dropout op the noise is exactly 0 (the null)."""
    was_training = model.training
    try:
        with torch.no_grad():
            model.eval()
            _, rec = model(None, record=True, inputs=inputs)
            names = list(rec) if names is None else list(names)
            signal = {n: [x.double().pow(2).mean().item() for x in rec[n]] for n in names}
            model.train()
            noise = {n: [0.0] * len(rec[n]) for n in names}
            for _ in range(pairs):
                _, a = model(None, record=True, inputs=inputs)
                _, b = model(None, record=True, inputs=inputs)
                for n in names:
                    for layer, (x, y) in enumerate(zip(a[n], b[n])):
                        noise[n][layer] += (x - y).double().pow(2).mean().item() / 2 / pairs
    finally:
        model.train(was_training)
    return {n: [(math.sqrt(v), math.sqrt(s)) for v, s in zip(noise[n], signal[n])] for n in names}


def measure_noise(model: GraphModel, inputs: dict, names=None, pairs: int = 2,
                  layers: str = "mean") -> dict[str, tuple[float, float]]:
    """`measure_noise_layers` reduced to one ``(noise_rms, signal_rms)`` per tensor. ``layers``: "mean" (the RMS over
    a block tensor's layers, as `measure` averages them) or "last" (the last layer's: for a residual stream, the final
    stream)."""
    out = {}
    for name, per_layer in measure_noise_layers(model, inputs, names, pairs).items():
        if layers == "last":
            out[name] = per_layer[-1]
        elif layers == "mean":
            out[name] = tuple(math.sqrt(np.mean([v[i] ** 2 for v in per_layer])) for i in (0, 1))
        else:
            raise ValueError(f"layers must be 'mean' or 'last', not {layers!r}")
    return out


# ----- first-step response: the measured counterpart of `step_constants` ------------------------------------------------

@dataclass
class StepMeasure:
    """One seed's first step, measured: per parameter use (name, layer) the first-order loss decrease per unit base lr
    (``gain`` = <G, -dW> / eta, exact), the gradient's l1 norm and squared Frobenius norm, the step's Frobenius norm per unit lr;
    per group of parameters the function-space change of the logits for a step of that group alone: ``aligned`` (the part
    along -dL/df, per unit lr, divided by |dL/df|), ``rms`` (RMS of the whole change over positions and logits, per unit lr);
    and the loss gradient's mean square per logit."""
    gain: dict
    grad_l1: dict
    grad_f2: dict
    step_fro: dict
    aligned: dict
    rms: dict
    loss_gradient_ms: float


def _draw_inputs(graph, shape, batch: int, T: int, data=None, derivation=None) -> dict:
    """A random batch of the graph's inputs (float64): dense inputs standard normal, token inputs i.i.d. from ``data.tokens``
    (uniform by default), position indices as the encoding builds them."""
    from .torch_ops import ENCODINGS
    inputs = {}
    for t in (t for t in graph.tensors.values() if t.producer is None):
        enc = ENCODINGS[t.encoding]
        if enc.build is None:
            inputs[t.name] = torch.randn(batch, *_input_positions(t, graph, shape, T),
                                        *(shape.size(graph, dim.name) for dim in t.dims), dtype=torch.float64)
            continue
        size = shape.size(graph, t.dims[0].name)
        input_shape = (batch, *_input_positions(t, graph, shape, T))
        if enc.from_ids:
            p = None if data is None or data.tokens is None else torch.as_tensor(data.tokens, dtype=torch.float64)
            ids = (torch.randint(0, size, input_shape) if p is None else
                   torch.multinomial(p, math.prod(input_shape), True).view(input_shape))
            inputs[t.name] = enc.build(ids, size).double()
        else:
            inputs[t.name] = enc.build(torch.zeros(input_shape, dtype=torch.long), size).double()
    if derivation is not None:
        for prediction in graph.loss_inputs:
            op = graph.losses[prediction]
            if op.attrs.get("assumed_target_scale"):
                target = op.inputs[1]
                value = inputs[target.name]
                inputs[target.name] = (value / value.square().mean().sqrt()
                                       * derivation.forward[prediction.name].value(shape.ratios))
    return inputs


def measure_spectra(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int = 0,
                    base_depth: dict | None = None, data=None, derivation: Derivation | None = None,
                    init_independent_of=("depth",)):
    """The probe of `assumptions.SpectralProbe`: one forward and backward pass of the shipped model (`GraphModel`, float64, the
    loss of `measure_first_step`), recording for every tensor the eigenvalues of the second-moment matrix
    of its feature vectors over the batch's uses (activations, and loss gradients with respect to them), for the tensors with
    at most as many features as the batch has uses."""
    from .assumptions import SpectralProbe
    from .parameterize import parameterize
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of)
    shape = Shape(base, _ratios_of(ratios), base_depth or {})
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, optimizer), shape).double()
    if len(graph.loss_inputs) != 1:
        raise UnsupportedMeasurementError(
            f"measure_spectra requires one objective, got {len(graph.loss_inputs)}"
        )
    inputs = _draw_inputs(graph, shape, batch, seq, data, d)
    (logits,), rec = model(None, record=True, retain_grad=True, inputs=inputs)
    (t_out,) = graph.loss_inputs
    targets = of(graph.losses[t_out]).validation_target(graph.losses[t_out], logits, data)
    executed = {name: [value] for name, value in inputs.items()}
    executed.update(rec)
    _objective(t_out, logits, targets, batch, executed).backward()

    def eigenvalues(x, tensor):
        """None when the batch has fewer uses than features: the sample covariance then has zero eigenvalues that the
        population's need not (the spectrum is not identified), and the engine keeps the flat default."""
        flat = x.detach().reshape(-1, math.prod(x.shape[1 + tensor.position_axes:]))
        if flat.shape[0] < flat.shape[1]:
            return None
        return (torch.linalg.svdvals(flat) ** 2 / flat.shape[0]).numpy()
    forward, backward = {}, {}
    for name, values in rec.items():
        tensor = graph.tensors[name]
        for layer, x in enumerate(values):
            if x.dim() != 1 + tensor.position_axes + len(tensor.dims):
                raise ValueError(f"measure_spectra tensor '{name}': executed shape {tuple(x.shape)} "
                                 f"does not match {tensor.position_axes} position axes and {len(tensor.dims)} feature axes")
            for table, tensor_ in ((forward, x), (backward, x.grad)):
                spectrum = None if tensor_ is None else eigenvalues(tensor_, tensor)
                if spectrum is not None:
                    table[(name, layer)] = spectrum
    return SpectralProbe(forward, backward)


def measure_first_step(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int = 0,
                       base_depth: dict | None = None, groups: Mapping[str, Sequence[str]] | None = None,
                       eta: float = 1e-6, data=None, derivation: Derivation | None = None,
                       init_independent_of=("depth",)) -> StepMeasure:
    """Measure the first optimizer step in float64 using the registered objective's reduction.

    ``data`` supplies token and target laws (default uniform). ``groups`` maps group names to engine parameter
    names, stepped one group at a time. ``eta`` must be small enough for first-order loss gains.
    """
    from .parameterize import parameterize
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of)
    rules = parameterize(d, optimizer)
    shape = Shape(base, _ratios_of(ratios), base_depth or {})
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, shape).double()
    T = seq
    if len(graph.loss_inputs) != 1:
        raise UnsupportedMeasurementError(
            f"measure_first_step requires one objective, got {len(graph.loss_inputs)}"
        )
    inputs = _draw_inputs(graph, shape, batch, T, data, d)
    (logits,), rec = model(None, record=True, retain_grad=True, inputs=inputs)
    (t_out,) = graph.loss_inputs
    targets = of(graph.losses[t_out]).validation_target(graph.losses[t_out], logits, data)
    executed = {name: [value] for name, value in inputs.items()}
    executed.update(rec)
    loss = _objective(t_out, logits, targets, batch, executed)
    loss.backward()
    dl = rec[t_out.name][0].grad.detach()
    keys = {key: p for key, p in model.params.items() if p.grad is not None}
    grads = {key: p.grad.detach().clone() for key, p in keys.items()}

    def step(active):
        saved = {key: p.detach().clone() for key, p in keys.items()}
        pgroups = param_groups(model, eta, None, optimizer=optimizer)
        for g in pgroups:
            if g["name"] not in active:
                g["lr"] = 0.0
        EngineOptimizer(pgroups).step()
        with torch.no_grad():
            (after,), _ = model(None, inputs=inputs)
        moved = {key: saved[key] - p.detach() for key, p in keys.items()}
        with torch.no_grad():
            for key, p in keys.items():
                p.copy_(saved[key])
        return moved, after.detach()
    moved, _ = step(set(keys))
    split = lambda key: tuple([key.rsplit("__", 1)[0], int(key.rsplit("__", 1)[1])])  # noqa: E731
    gain = {split(k): float((grads[k] * moved[k]).sum()) / eta for k in keys}
    l1 = {split(k): float(grads[k].abs().sum()) for k in keys}
    f2 = {split(k): float(grads[k].pow(2).sum()) for k in keys}
    fro = {split(k): float(moved[k].norm()) / eta for k in keys}
    aligned, rms = {}, {}
    before = logits.detach()
    dl_norm = float(dl.norm())
    for name, params in (groups or {}).items():
        active = {k for k in keys if k.rsplit("__", 1)[0] in set(params)}
        _, after = step(active)
        df = (after - before) / eta
        aligned[name] = float(-(df * dl).sum()) / dl_norm
        rms[name] = float(df.pow(2).mean().sqrt())
    return StepMeasure(gain, l1, f2, fro, aligned, rms, float(dl.pow(2).mean()))


def _ratios_of(ratios: Mapping) -> dict:
    out = _Ones()
    out.update(ratios)
    return out
