"""Shared estimator and Adam driver for F200-V06."""
import math

import torch

BETAS = (0.0, 0.5, 0.9, 0.95)
STEPS = 400
RECORD = (1, 2, 3, 5, 10, 20, 50, 100, 200, 400)
TWO_OVER_PI = 2 / math.pi


def energies(update, entries):
    """Junk and bias-corrected coherent energy of `update` (replicas, entries) on an entry mask."""
    replicas = update.shape[0]
    mean = update.mean(0)[entries]
    var = update.var(0, unbiased=True)[entries]
    return var.sum().item(), (mean**2 - var / replicas).sum().item()


def make_adam(params, beta1, lr):
    return torch.optim.Adam(params, lr=lr, betas=(beta1, 0.999), eps=1e-30)


def executed_update(optimizer, params, lr, measure):
    """Run one optimizer step; when `measure`, return the executed update, flattened per replica."""
    if not measure:
        optimizer.step()
        return None
    before = [p.detach().clone() for p in params]
    optimizer.step()
    return torch.cat([((b - p.detach()) / lr).reshape(len(p), -1) for b, p in zip(before, params)], dim=1)


def summarise(ratio_by_step, beta1):
    """Law statistic S / (2/pi) at each recorded step, and the finite-t form's prediction of it."""
    q1 = ratio_by_step[1]
    rows = {}
    for step, q in ratio_by_step.items():
        stat = q / q1 * (1 + beta1) / (1 - beta1) / TWO_OVER_PI
        finite = (1 + beta1**step) / (1 - beta1**step) if beta1 else 1.0
        rows[step] = {"q": q, "S_over_2pi": stat, "finite_t_prediction": finite}
    return rows
