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

Conventions matching the engine's: the loss gradient w.r.t. each output entry is O(1), so the loss is
summed over positions (mean over the batch); block tensors are averaged over layers. Finite sizes
bias slopes towards zero; compare with a tolerance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .assumptions import GradientScale
from .exponents import ONE, Mono
from .solve import Derivation, derive_for
from .torch_model import GraphModel, Shape, param_groups
from .torch_optim import EngineOptimizer


@dataclass
class Check:
    quantity: str        # forward / grad / param / delta
    name: str            # tensor or parameter name
    engine: float        # the engine's exponent along the axis
    measured: float      # fitted log-log slope

    @property
    def error(self) -> float:
        return self.measured - self.engine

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
        checks = conformance(self.graph(), optimizer, axis, **dict(self.kwargs))
        known = {key for key, _ in self.expected}
        if not checks:
            return ["no checks measured"]
        return [str(c) for c in checks if abs(c.error) > self.tol and (c.quantity, c.name) not in known
                and (axis, c.quantity, c.name) not in known]


class _Ones(dict):
    def __missing__(self, key):
        return 1.0


def _ratios(graph, axis: str, ratio: float, all_axes: bool = False) -> dict:
    """Every scaling axis at 1 except ``axis``."""
    return _Ones({axis: float(ratio)})


# The base eps of the measured step (times each rule's eps exponent). Small enough to leave every rule's damped
# quantity alone, but well above float32's unit roundoff (1.2e-7) relative to it: a damping below the arithmetic's
# noise is not resolved. SOAP at a rank-one gradient needs it (findings 2026-10-02): the float32 gradient is rank
# one only to ~1e-7 relative and the rotation adds ~1e-7 ||G||_F per coordinate; Adam in the rotated basis makes
# every such noise coordinate above eps O(1) or larger, so at eps / ||G||_F ~ 1e-13 the step is dense and huge.
BASE_EPS = 1e-4


def _rms(xs) -> float:
    return math.sqrt(float(np.mean([x.detach().double().pow(2).mean().item() for x in xs])))


def _positions(seq: int, positions: Mono, ratios) -> int:
    """The number of positions executed: ``seq`` scaled by how the positions grow."""
    return int(round(seq * positions.value(ratios)))


def _inputs(graph, shape: Shape, batch: int, T: int) -> dict:
    """A random value of every graph input, drawn from its encoding (`torch_ops.ENCODINGS`) in graph order: ids
    uniform over the first dim of an input built from ids (one-hot), the position index, unit Gaussian dense
    features."""
    from .torch_ops import ENCODINGS
    values = {}
    for t in (t for t in graph.tensors.values() if t.producer is None):
        build = ENCODINGS[t.encoding].build
        if build is None:
            values[t.name] = torch.randn(batch, T, *(shape.size(graph, d.name) for d in t.dims))
            continue
        size = shape.size(graph, t.dims[0].name)
        from_ids = ENCODINGS[t.encoding].from_ids
        ids = torch.randint(0, size, (batch, T)) if from_ids else torch.zeros(batch, T, dtype=torch.long)
        values[t.name] = build(ids, size)
    return values


def _classes(graph, shape: Shape) -> int:
    """The number of classes of the cross-entropy loss: the size of the loss input's (single) feature dim."""
    (logits,) = graph.loss_inputs
    if len(logits.dims) != 1:
        raise NotImplementedError(f"cross-entropy over {logits.name}'s {len(logits.dims)} feature dims")
    return shape.size(graph, logits.dims[0].name)


def measure(graph, optimizer, axis: str, ratios, base: dict, base_depth: dict, *, seq: int = 16, batch: int = 4,
            base_lr: float = 1e-3, base_eps: float = BASE_EPS, seeds: int = 3, assumptions=None,
            init_independent_of=("depth",), derivation: Derivation | None = None, positions: Mono = ONE):
    """Per ratio along ``axis``: RMS of every quantity, averaged over seeds. Returns
    (derivation, rules, {ratio: {(quantity, name): value}}).

    ``positions``: how the number of positions executed grows with the axes (``seq`` at the base), e.g.
    ``Mono.of(seq=1)`` along a sequence-length axis; default fixed. Every graph input is drawn from its encoding
    (`_inputs`) and the loss is cross-entropy against uniform random classes of the loss input (`_classes`)."""
    from .parameterize import parameterize
    kwargs = {} if assumptions is None else {"assumptions": assumptions}
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of, **kwargs)
    rules = parameterize(d, optimizer)
    out = {}
    for ratio in ratios:
        shape = Shape(base, _ratios(graph, axis, ratio), base_depth)
        T = _positions(seq, positions, shape.ratios)
        acc: dict[tuple[str, str], list[float]] = {}
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape)
            inputs = _inputs(graph, shape, batch, T)
            targets = torch.randint(0, _classes(graph, shape), (batch, T))

            def loss_of(logits):
                (y,) = logits
                return F.cross_entropy(y.flatten(0, 1), targets.flatten(), reduction="sum") / batch

            logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
            loss_of(logits).backward()
            for name, xs in rec.items():
                acc.setdefault(("forward", name), []).append(_rms(xs))
                if all(x.grad is not None for x in xs):
                    acc.setdefault(("grad", name), []).append(_rms([x.grad for x in xs]))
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
                acc.setdefault(("delta", name), []).append(_rms([a - b for a, b in zip(xs, before[name])]))
        out[ratio] = {k: (math.sqrt(np.mean(v)) if k[0] == "param" else float(np.mean(v))) for k, v in acc.items()}
    return d, rules, out


def conformance(graph, optimizer, axis: str, ratios=(1, 2, 4), base: dict | None = None,
                base_depth: dict | None = None, gradient_scale: GradientScale | str = GradientScale.TRAINING, **kwargs) -> list[Check]:
    """Engine exponent vs measured slope along ``axis`` for every tensor and parameter.

    Gradients are measured at init. ``gradient_scale="init"`` compares them with the engine's init-scale
    gradients (sums over independent terms, CLT); the default "training" scale assumes training has
    correlated those sums, which a measurement at init cannot confirm."""
    d, rules, data = measure(graph, optimizer, axis, ratios, base, base_depth or {}, **kwargs)
    grads = d
    if gradient_scale != d.assumptions.gradient_scale:
        from dataclasses import replace
        grads = derive_for(graph, optimizer, replace(d.assumptions, gradient_scale=gradient_scale),
                           init_independent_of=kwargs.get("init_independent_of", ("depth",)))
    x = np.log(np.array(ratios, dtype=float))
    positions = kwargs.get("positions", ONE)
    if positions.get(axis) != 0:   # the executed (rounded) positions, in units of the axis
        x = np.log(np.array([_positions(kwargs.get("seq", 16), positions, _ratios(graph, axis, r)) for r in ratios],
                            dtype=float)) / float(positions.get(axis))
    checks = []
    for key in data[ratios[0]]:
        quantity, name = key
        ys = [data[r].get(key) for r in ratios]
        if any(y is None or not y > 0 for y in ys):
            continue
        slope = float(np.polyfit(x, np.log(ys), 1)[0])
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
            continue
        # the engine's slope over the same range (an envelope's slope can vary along the axis)
        engine = float(np.polyfit(np.log(np.array(ratios, dtype=float)),
                                  [math.log(m.value(_ratios(graph, axis, r, all_axes=True))) for r in ratios], 1)[0])
        checks.append(Check(quantity, name, engine, slope))
    return checks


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
