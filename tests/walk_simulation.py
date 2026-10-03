"""Simulated pure-noise walk: the test oracle for the derived walk (`tensor_engine.walk.noise_walk`)."""
from __future__ import annotations

import math

import torch

from tensor_engine.torch_optim import EngineOptimizer, _angle


def _z_step(opt: EngineOptimizer, w: torch.Tensor, z: torch.Tensor, state: dict) -> None:
    """One step of the schedule-free z iterate (the transform's step without a first moment, normalised to the
    sphere and retracted), as `EngineOptimizer` took it before schedule-free training was removed from it: the
    oracle for the derived schedule-free walk (`walk.noise_walk(..., schedule_free=True)`), which has no
    shipped optimizer mode left to simulate."""
    group = opt.param_groups[0]
    if not state:
        state["t"], state["radius"] = 0, opt._norms(w, group["per"], group["side"]).clone()
    state["t"] += 1
    u = group["transform"].execute(w.grad, state, state["t"], group["betas"], group["eps"], True)
    if group["sphere"] and group["step"] == "normalized":
        u = u * state["radius"] / opt._norms(u, group["per"], group["side"]).clamp_min(1e-12)
    z.sub_(u, alpha=group["lr"])
    if group["sphere"]:
        z.mul_(state["radius"] / opt._norms(z, group["per"], group["side"]).clamp_min(1e-12))


def noise_walk(shape, group: dict, windows, steps: int = 600, eta: float = 1e-3, seed: int = 0, device="cpu",
               schedule_free: bool = False, **kwargs) -> dict:
    """Angle moved over each window of steps, in units of the step angle, by an `EngineOptimizer` step
    configured like ``group`` (direction, sphere, ...) on pure-noise gradients, simulated: the test
    oracle for the derived walk (`walk.noise_walk`). Step-angle units presume normalised steps; with
    raw steps the result is the angle per unit lr at this simulation's radius (~1 per row), which is
    why lr_free rejects them (`EngineOptimizer`). ``schedule_free``: the z iterate (`_z_step`)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.nn.Parameter(torch.randn(*shape, generator=gen, device=device) / math.sqrt(shape[1]))
    opt = EngineOptimizer([{**group, "params": [w], "lr": eta, "out_ndim": 1}], **kwargs)
    z, z_state, snaps = w.detach().clone(), {}, []
    for _ in range(steps):
        w.grad = torch.randn(*shape, generator=gen, device=device)
        if schedule_free:
            _z_step(opt, w, z, z_state)
        else:
            opt.step()
        snaps.append((z if schedule_free else w).detach().clone())
    burn = steps // 3
    return {k: sum(_angle(snaps[t], snaps[t - k]) for t in range(burn + k, steps, 7))
            / len(range(burn + k, steps, 7)) / eta for k in windows}
