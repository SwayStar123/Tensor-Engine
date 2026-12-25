"""Shared setup for F200-V31: O4's setting on the shipped path (`experiments/eps_onset_check.py`'s transformer case)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.model_zoo import models as M
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _classes, _inputs, _ratios, at_measurement

BASE = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
SEQ = 16
RATIOS = (1, 2, 4, 8, 16, 32, 64, 128)     # d_model 16 .. 2048 (16 only for O4's own window)
SEEDS = (0, 1, 2)
BATCHES = (2, 8, 32)
GAINS = ("ln_f", "ln_attn0", "ln_attn1", "ln_mlp0", "ln_mlp1")
LOW, HIGH, O4 = (32, 64, 128, 256), (256, 512, 1024, 2048), (16, 32, 64, 128)


def derivation(batch: int):
    d = derive_for(at_measurement(M.transformer(), BASE, {}, batch=batch, seq=SEQ), ADAM)
    return d, parameterize(d, ADAM)


def draw(d, rules, ratio: int, seed: int, batch: int):
    """The model at its init and one batch of inputs and uniform targets."""
    torch.manual_seed(seed)
    shape = Shape(BASE, _ratios("width", ratio), {})
    model = GraphModel(d.graph, d, rules, shape)
    inputs = _inputs(d.graph, shape, batch, SEQ)
    targets = torch.randint(0, _classes(d.graph, shape), (batch, SEQ))
    return model, shape, inputs, targets


def gain_params(model, name: str) -> list:
    return [p for key, p in model.params.items() if key.rsplit("__", 1)[0] == name]


def slope(widths, values, keep) -> float:
    """Least-squares slope of log value on log width over the widths in ``keep``."""
    idx = [i for i, w in enumerate(widths) if round(w) in keep]
    return float(np.polyfit(np.log([widths[i] for i in idx]), np.log([values[i] for i in idx]), 1)[0])


def crossover(widths, rho) -> float:
    """The width where rho = 1, log-interpolated between (or extrapolated from) the nearest two widths."""
    lw, lr = np.log(widths), np.log(rho)
    i = next((i for i in range(len(rho) - 1) if lr[i] >= 0 > lr[i + 1]), 0 if lr[0] < 0 else len(rho) - 2)
    return float(np.exp(lw[i] - lr[i] * (lw[i + 1] - lw[i]) / (lr[i + 1] - lr[i])))
