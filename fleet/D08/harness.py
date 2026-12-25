"""Differential: a torch.optim optimizer's own trajectory vs the engine's reading of it executed by EngineOptimizer
at the reference scale (every coefficient 1), on identical gradients."""
import copy
import sys

import torch
from torch import nn

from fractions import Fraction

from tensor_engine import MSE, Mono, derive_for, parameterize, trace
from tensor_engine.sde import TrainingScale
from tensor_engine.stock_reading import read_optimizer
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_optim import EngineOptimizer


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width)
        self.fc2 = nn.Linear(width, 2)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


X = torch.randn(16, 8)
_TRACED = None


def traced():
    global _TRACED
    if _TRACED is None:
        _TRACED = trace(MLP, lambda model: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    return _TRACED


def run(build, steps=6, between=None, base_betas=None, stock=False, mutate=None):
    """max |torch - engine| over parameters after ``steps``; ``build(model) -> (optimizer, extra)``; ``between(opt,
    extra, model)`` runs around each torch step in place of a plain ``opt.step()``. Returns (gap, reading)."""
    torch.manual_seed(0)
    theirs = MLP(4)
    ours = copy.deepcopy(theirs)
    optimizer, extra = build(theirs)
    if mutate:
        mutate(optimizer)
    reading = read_optimizer(optimizer, traced(), theirs)
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                             mean_noise_ratio=1, duration_exponent=Fraction(-1, 2))
    rules = parameterize(derive_for(traced().graph, reading.optimizer), reading.optimizer, training=training)
    bases = dict(reading.bases)
    if "base_betas" not in bases:
        bases["base_betas"] = base_betas or (0.9, 0.999)
    ratios = {"width": 1, "batch": 1, "tokens": 1}
    groups = param_groups(dict(ours.named_parameters()), rules, ratios, optimizer=reading.optimizer, graph=traced().graph,
                          stock=stock, **bases)
    engine = EngineOptimizer(groups) if not stock else getattr(torch.optim, groups[0]["stock"])(groups)
    torch.manual_seed(1)
    for step in range(steps):
        grads = [torch.randn_like(p) for p in theirs.parameters()]
        for model in (theirs, ours):
            for p, g in zip(model.parameters(), grads):
                p.grad = g.clone()
        if between:
            between(optimizer, extra, theirs)
        else:
            optimizer.step()
        engine.step()
    gap = max((a - b).abs().max().item() for a, b in zip(theirs.parameters(), ours.parameters()))
    return gap, reading


def report(label, *args, **kwargs):
    try:
        gap, reading = run(*args, **kwargs)
        print(f"{label}: gap {gap:.3e}  bases {reading.bases}")
    except Exception as error:
        print(f"{label}: {type(error).__name__}: {str(error)[:160]}")
