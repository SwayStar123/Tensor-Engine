"""The same training run at finite width (GraphModel + EngineOptimizer), to check the limit against.

Records, per step, every tensor (block tensors per layer) and its loss gradient, with the same
semantics as `LimitModel.train`: values[t] is the forward pass before update t+1, grads[t] its
gradients. Loss: mean cross-entropy (`torch_model.loss_fn`). float32 (GraphModel's one-hot inputs).
"""
from __future__ import annotations

import torch

from . import BASE_EPS
from ..torch_model import GraphModel, Shape, loss_fn, param_groups
from ..validate import _objective
from ..torch_optim import EngineOptimizer


class _Ones(dict):
    """Axis ratios, 1 for axes not given."""
    def __missing__(self, key):
        return 1.0


def finite_trace(graph, derivation, rules, optimizer, base: dict, ratios: dict, tokens, targets, steps: int, *,
                 base_depth: dict | None = None, base_lr: float = 1e-2, base_eps: float | None = BASE_EPS,
                 betas=(0.9, 0.99), momentum: float = 0.95, seed: int = 0, inputs: dict | None = None,
                 step_hook=None) -> dict:
    """``inputs``: graph inputs not built from ``tokens`` (dense ones), as `GraphModel.forward`.

    ``base_eps`` scales the engine epsilon; the zero-gradient limit assumes damping dominates finite-width noise.
    """
    torch.manual_seed(seed)
    model = GraphModel(graph, derivation, rules, Shape(base, _Ones(ratios), base_depth or {}))
    groups = param_groups(model, base_lr, base_eps, optimizer=optimizer)
    opt = EngineOptimizer(groups, betas=betas, momentum=momentum)
    group_names = [group["name"] for group in opt.param_groups]
    values, grads, params, param_grads, step_observations = [], [], [], [], []
    for t in range(steps + 1):
        logits, rec = model(tokens, record=True, retain_grad=t < steps, inputs=inputs)
        values.append({(name, i): x.detach().clone() for name, xs in rec.items() for i, x in enumerate(xs)})
        params.append({k: p.detach().clone() for k, p in model.params.items()})
        if t == steps:
            break
        opt.zero_grad()
        loss = loss_fn(logits, targets) if len(logits) == 1 else sum(
            _objective(t, y, targets, targets.shape[0]) for t, y in zip(graph.loss_inputs, logits))
        loss.backward()
        param_grads.append({name: parameter.grad.detach().clone() for name, parameter in model.params.items()
                            if parameter.grad is not None})
        grads.append({(name, i): x.grad.detach().clone() for name, xs in rec.items() for i, x in enumerate(xs)
                      if x.grad is not None})
        opt.step()
        if step_hook is not None:
            step_observations.append(step_hook(opt, t + 1))
    mult = {k: model.multiplier(k.rsplit("__", 1)[0]) for k in model.params}
    return {"values": values, "grads": grads, "params": params, "param_grads": param_grads, "mult": mult,
            "group_names": group_names, "step_observations": step_observations}


def rms(x: torch.Tensor) -> float:
    return x.double().pow(2).mean().sqrt().item()
