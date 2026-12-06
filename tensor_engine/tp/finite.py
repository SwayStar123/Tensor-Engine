"""The same training run at finite width (GraphModel + EngineOptimizer), to check the limit against.

Records, per step, every tensor (block tensors per layer) and its loss gradient, with the same
semantics as `LimitModel.train`: values[t] is the forward pass before update t+1, grads[t] its
gradients. Loss: the declared objective over the batch and positions (`validate.mean_loss`). float32 (GraphModel's
one-hot inputs).
"""
from __future__ import annotations

import torch

from . import BASE_EPS
from ..exponents import AxisRatios
from ..torch_model import GraphModel, Shape, _measuring_param_groups
from ..validate import mean_loss
from ..torch_optim import DEFAULT_EPS, EngineOptimizer


def finite_trace(graph, derivation, rules, optimizer, base: dict, ratios: dict, tokens, targets, steps: int, *,
                 base_depth: dict | None = None, base_lr: float = 1e-2, base_eps: float | None = BASE_EPS,
                 betas=(0.9, 0.99), momentum: float | None = None, seed: int = 0, inputs: dict | None = None) -> dict:
    """``inputs``: graph inputs not built from ``tokens`` (dense ones), as `GraphModel.forward`.

    ``base_eps`` scales the engine epsilon; the zero-gradient limit assumes damping dominates finite-width noise.
    None: the damping-free limit, run at `torch_optim.DEFAULT_EPS` (times each rule's eps exponent); the result's
    ``base_eps`` is the value run.
    """
    torch.manual_seed(seed)
    base_seq = base_batch = None
    if tokens is not None:
        if all(ratios.get(axis, 1) == 1 for axis in graph.seq.axes):
            base_seq = tokens.shape[1]
        if all(ratios.get(axis, 1) == 1 for axis in graph.batch.axes):
            base_batch = tokens.shape[0]
    model = GraphModel(graph, derivation, rules, Shape(base, AxisRatios(ratios), base_depth or {},
                                                       base_seq=base_seq, base_batch=base_batch))
    base_eps = DEFAULT_EPS if base_eps is None else base_eps
    groups = _measuring_param_groups(model, base_lr, base_eps, optimizer=optimizer, base_betas=betas)
    opt = EngineOptimizer(groups, momentum=momentum)
    values, grads, params = [], [], []
    for t in range(steps + 1):
        logits, rec = model(tokens, record=True, retain_grad=t < steps, inputs=inputs, fold=True)
        values.append({(name, i): x.detach().clone() for name, xs in rec.items() for i, x in enumerate(xs)})
        params.append({k: p.detach().clone() for k, p in model.params.items()})
        if t == steps:
            break
        opt.zero_grad()
        mean_loss(graph, logits, targets, targets.shape[0], model.shape.ratios).backward()
        grads.append({(name, i): x.grad.detach().clone() for name, xs in rec.items() for i, x in enumerate(xs)
                      if x.grad is not None})
        opt.step()
    mult = {k: model.multiplier(k.rsplit("__", 1)[0]) for k in model.params}
    return {"values": values, "grads": grads, "params": params, "mult": mult, "base_eps": base_eps}


def rms(x: torch.Tensor) -> float:
    return x.double().pow(2).mean().sqrt().item()
