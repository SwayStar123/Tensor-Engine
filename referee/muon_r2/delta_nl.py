"""Delta_NL on the frozen 8x8 quadratic: the shipped EngineOptimizer's Muon slope minus a linear surrogate's, paired.

Muon arm: `experiments.fuzz.optimum.slope` (the shipped harness and EngineOptimizer, Nesterov momentum `mom`).
Linear arm: the same harness flow (`_slope_with`, checked to reproduce `optimum.slope` on the Muon arm), the same
noise stream (`quadratic.losses`'s generator and `Quadratic.noise`), the step u_t / (sqrt(v_t) sigma sqrt(d)): Muon's
filter, lag and zero-init startup with no nonlinearity. slope = d log2 lr* / d log2 B along fixed_tokens (B = 1, 2, 4), or / d log2 D along fixed_batch (force-scaled H).
usage: delta_nl.py MOM K0 SEED [KIND [check]]   (KIND fixed_tokens (default) or fixed_batch)
"""
import json
import math
import sys
import time

import numpy as np
import torch

from experiments.fuzz import optimum as opt
from experiments.fuzz.quadratic import Condition, Quadratic, measured, path, render, stream_seed
from tensor_engine.calculus import Chain, Orthogonal

torch.set_num_threads(1)
RATIO = 0.1


def linear_losses(quad, condition, base, mom, log2_multipliers, seeds, seed, lr0):
    """`quadratic.losses` with the step replaced by Muon's linear response (same noise stream)."""
    h = quad.curvature(condition.tokens / base.tokens)
    start = quad.offset(condition.tokens / base.tokens)
    lrs = lr0 * 2.0 ** torch.as_tensor(np.asarray(log2_multipliers, dtype=float))[:, None, None, None]
    x = start.expand(len(lrs), seeds, *quad.shape).clone()
    m = torch.zeros_like(x)
    sigma = 1 / math.sqrt(condition.batch)
    generator = torch.Generator().manual_seed(stream_seed(seed, condition.batch, condition.steps))
    for t in range(condition.steps):
        xi = quad.noise(generator, seeds, condition.batch)
        g = h * x + xi
        m = mom * m + g
        u = g + mom * m
        v = (1 + mom) ** 2 + mom ** 4 * (1 - mom ** (2 * t)) / (1 - mom ** 2)
        x = x - lrs * u / (math.sqrt(v) * sigma * quad.n)
    initial = float((h * start ** 2).sum()) / 2
    final = (h * x ** 2).flatten(2).sum(2).numpy() / 2 / initial
    return np.where(np.isfinite(final), final, np.inf)


def _slope_with(measure_for, conditions, base, seed, kind):
    """`optimum.slope`'s flow (lr, no held quantities) on a pluggable measure."""
    centre = opt.base_centre(measure_for(base, opt._coarse_seeds(opt.SEEDS)), "lr")
    optima = [opt.optimum(measure_for(c, opt.SEEDS), centre, opt._rng(seed, c)) for c in conditions]
    return opt._slope("lr", kind, base, conditions, optima, None, None)


PRED = {"fixed_tokens": 0.5, "fixed_batch": -0.5}     # the engine's lr exponent along each path (sqrt(B/D))


def run(mom, k0, seed, check=False, kind="fixed_tokens"):
    chain = Chain(Orthogonal(momentum=mom))
    quad = Quadratic(ratio=RATIO)
    base = Condition(1, k0)
    conditions = path(kind, base)
    training = quad.training(conditions, base)
    rendered = {c: render(chain, quad, c, base, training) for c in conditions}
    t0 = time.time()
    muon = opt.slope(chain, quad, kind, base, seed=seed)
    out = dict(mom=mom, k0=k0, seed=seed, kind=kind, muon=muon.measured, muon_sd=muon.sd, muon_optima=muon.optima,
               muon_boundary=muon.boundary)
    if check:   # the pluggable flow reproduces the shipped slope on the Muon arm
        mine = _slope_with(lambda c, s: measured(rendered[c], quad, c, base, "lr", s, seed), conditions, base, seed,
                           kind)
        out["check_muon_reproduced"] = [mine.residual + PRED[kind], muon.measured]
    lr0 = rendered[base].group["lr"]
    lin = _slope_with(lambda c, s: (lambda grid: linear_losses(
        quad, c, base, mom, grid, s, seed, lr0 * math.sqrt(c.batch * base.tokens / c.tokens))), conditions, base, seed,
        kind)
    out |= dict(linear=lin.residual + PRED[kind], linear_sd=lin.sd, linear_optima=lin.optima,
                linear_boundary=lin.boundary, delta_nl=muon.measured - (lin.residual + PRED[kind]),
                secs=round(time.time() - t0))
    return out


if __name__ == "__main__":
    kind = sys.argv[4] if len(sys.argv) > 4 else "fixed_tokens"
    print(json.dumps(run(float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) > 5, kind)), flush=True)
