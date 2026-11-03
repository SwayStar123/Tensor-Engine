"""Simulated pure-noise walk: the test oracle for the derived walk (`tensor_engine.walk.noise_walk`)."""
from __future__ import annotations

import math

import torch

from tensor_engine.torch_optim import EngineOptimizer, _angle
from tensor_engine.walk import BETAS


def noise_walk(shape, group: dict, windows, steps: int = 600, eta: float = 1e-3, seed: int = 0, device="cpu",
               betas=BETAS, **kwargs) -> dict:
    """Simulate pure-noise updates and return each window's angle in step-angle units (``betas``: as the derived
    walk's)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.nn.Parameter(torch.randn(*shape, generator=gen, device=device) / math.sqrt(shape[1]))
    opt = EngineOptimizer([{**group, "params": [w], "lr": eta, "out_ndim": 1, "betas": betas}], **kwargs)
    burn = steps // 3
    comparisons = {k: tuple(range(burn + k, steps, 7)) for k in windows}
    needed = {t for k, times in comparisons.items() for t in times for t in (t, t - k)}
    snaps = {}
    for t in range(steps):
        w.grad = torch.randn(*shape, generator=gen, device=device)
        opt.step()
        if t in needed:
            snaps[t] = w.detach().clone()
    return {k: sum(_angle(snaps[t], snaps[t - k]) for t in times) / len(times) / eta
            for k, times in comparisons.items()}
