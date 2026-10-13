"""Simulated pure-noise walk: the test oracle for the derived walk (`tensor_engine.walk.noise_walk`)."""
from __future__ import annotations

import math

import torch

from tensor_engine.torch_optim import EngineOptimizer, _angle


def noise_walk(shape, group: dict, windows, steps: int = 600, eta: float = 1e-3, seed: int = 0, device="cpu",
               **kwargs) -> dict:
    """Simulate pure-noise updates and return each window's angle in step-angle units."""
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.nn.Parameter(torch.randn(*shape, generator=gen, device=device) / math.sqrt(shape[1]))
    opt = EngineOptimizer([{**group, "params": [w], "lr": eta, "out_ndim": 1}], **kwargs)
    snaps = []
    for _ in range(steps):
        w.grad = torch.randn(*shape, generator=gen, device=device)
        opt.step()
        snaps.append(w.detach().clone())
    burn = steps // 3
    return {k: sum(_angle(snaps[t], snaps[t - k]) for t in range(burn + k, steps, 7))
            / len(range(burn + k, steps, 7)) / eta for k in windows}
