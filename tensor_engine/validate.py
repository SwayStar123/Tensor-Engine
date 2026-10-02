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


def measure(graph, optimizer, axis: str, ratios, base: dict, base_depth: dict, *, seq: int = 16, batch: int = 4,
            base_lr: float = 1e-3, base_eps: float = BASE_EPS, seeds: int = 3, assumptions=None,
            init_independent_of=("depth",), derivation: Derivation | None = None):
    """Per ratio along ``axis``: RMS of every quantity, averaged over seeds. Returns
    (derivation, rules, {ratio: {(quantity, name): value}})."""
    from .parameterize import parameterize
    kwargs = {} if assumptions is None else {"assumptions": assumptions}
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of, **kwargs)
    rules = parameterize(d, optimizer)
    # token ids feed the one-hot inputs (`GraphModel.forward`; dense inputs are not generated here) and are
    # also the targets, i.e. the loss is assumed to predict the token vocabulary
    vocab_dim = next(t.dims[0].name for t in graph.tensors.values() if t.encoding == "one_hot")
    out = {}
    for ratio in ratios:
        shape = Shape(base, _ratios(graph, axis, ratio), base_depth)
        T = int(round(seq * ratio)) if axis == "seq" else seq
        acc: dict[tuple[str, str], list[float]] = {}
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape)
            vocab = shape.size(graph, vocab_dim)
            tokens = torch.randint(0, vocab, (batch, T))
            targets = torch.randint(0, vocab, (batch, T))

            def loss_of(logits):
                (y,) = logits
                return F.cross_entropy(y.flatten(0, 1), targets.flatten(), reduction="sum") / batch

            logits, rec = model(tokens, record=True, retain_grad=True)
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
                _, rec2 = model(tokens, record=True)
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
    if axis == "seq":
        x = np.log(np.array([int(round(kwargs.get("seq", 16) * r)) for r in ratios], dtype=float))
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
