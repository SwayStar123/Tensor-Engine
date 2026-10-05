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
from .onset import forward_sweep, onset
from .primitives import of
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


def _objective(t, y, targets, batch: int):
    """The loss of one loss input ``t`` (executed value ``y``), summed over positions and averaged over the batch:
    cross-entropy over its classes (its one feature dim) against ``targets`` (uniform random classes, drawn now if
    None; the first positions if ``y`` has fewer, e.g. after a `pool`), or, for a pairwise (batch, queries, keys,
    *dims) tensor such as a top-k selector's scores (`keymask.objective`), cross-entropy over the keys against a
    uniform random visible (finite) key per row (rows without one are left out)."""
    if y.dim() == 3 + len(t.dims):
        rows = y.movedim(2, -1).reshape(-1, y.shape[2])
        finite = torch.isfinite(rows)
        keep = finite.any(dim=1)
        rows, finite = rows[keep], finite[keep]
        chosen = torch.multinomial(finite.double(), 1).squeeze(1)
        return F.cross_entropy(rows, chosen, reduction="sum") / batch
    if len(t.dims) != 1:
        raise NotImplementedError(f"cross-entropy over {t.name}'s {len(t.dims)} feature dims")
    if targets is None:
        targets = torch.randint(0, y.shape[-1], y.shape[:2])
    targets = targets[:, :y.shape[1]]
    return F.cross_entropy(y.flatten(0, 1), targets.flatten(), reduction="sum") / batch


def measure(graph, optimizer, axis: str, ratios, base: dict, base_depth: dict, *, seq: int = 16, batch: int = 4,
            base_lr: float = 1e-3, base_eps: float = BASE_EPS, seeds: int = 3, assumptions=None,
            init_independent_of=("depth",), derivation: Derivation | None = None, positions: Mono = ONE):
    """Per ratio along ``axis``: RMS of every quantity, averaged over seeds. Returns
    (derivation, rules, {ratio: {(quantity, name): value}}).

    ``positions``: how the number of positions executed grows with the axes (``seq`` at the base), e.g.
    ``Mono.of(seq=1)`` along a sequence-length axis; default fixed. Every graph input is drawn from its encoding
    (`_inputs`) and the loss is cross-entropy against uniform random classes of the loss input (`_classes`); with
    several loss inputs (an auxiliary objective, `Graph.loss`), the sum of each one's (`_objective`)."""
    from .parameterize import parameterize
    kwargs = {} if assumptions is None else {"assumptions": assumptions}
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of, **kwargs)
    rules = parameterize(d, optimizer)
    out = {}
    for ratio in ratios:
        shape = Shape(base, _ratios(axis, ratio), base_depth)
        T = _positions(seq, positions, shape.ratios)
        acc: dict[tuple[str, str], list[float]] = {}
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape)
            inputs = _inputs(graph, shape, batch, T)
            # one loss input: its targets drawn before the forward pass (as always); several: each drawn after it
            single = len(graph.loss_inputs) == 1 and len(graph.loss_inputs[0].dims) == 1
            targets = torch.randint(0, _classes(graph, shape), (batch, T)) if single else None

            logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
            sum(_objective(t, y, targets, batch) for t, y in zip(graph.loss_inputs, logits)).backward()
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
    """Engine exponent vs measured slope along ``axis`` for every tensor and parameter.

    Gradients are measured at init. ``gradient_scale="init"`` compares them with the engine's init-scale
    gradients (sums over independent terms, CLT); the default "training" scale assumes training has
    correlated those sums, which a measurement at init cannot confirm. Stream starts are recorded literally,
    whereas onset models a typical layer including earlier residual updates: freezing the stream input
    can raise unexpected zero RMS for its delta (see ``expected_quantities``)."""
    d, rules, data = measure(graph, optimizer, axis, ratios, base, base_depth or {}, **kwargs)
    keys = set(data[ratios[0]])
    for ratio in ratios:
        if set(data[ratio]) != keys:
            raise ValueError(f"quantities not measured at every ratio {tuple(ratios)} along {axis}: "
                             f"ratio {ratio}, missing {keys - set(data[ratio])}, extra {set(data[ratio]) - keys}")
    grads = d
    if gradient_scale != d.assumptions.gradient_scale:
        from dataclasses import replace
        grads = derive_for(graph, optimizer, replace(d.assumptions, gradient_scale=gradient_scale),
                           init_independent_of=kwargs.get("init_independent_of", ("depth",)))
    x = np.log(np.array(ratios, dtype=float))
    positions = kwargs.get("positions", ONE)
    if positions.get(axis) != 0:   # the executed (rounded) positions, in units of the axis
        x = np.log(np.array([_positions(kwargs.get("seq", 16), positions, _ratios(axis, r)) for r in ratios],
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
    outputs = [t for t in graph.tensors.values() if t.producer is not None]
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
