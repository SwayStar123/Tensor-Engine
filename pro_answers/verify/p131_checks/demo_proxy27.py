"""The answer's strongest cheap construction for the demo: the discrete finite-horizon additive-noise objective (27) of the
frozen quadratic model, with Adam's frozen linear response (P0 = 1/sqrt(v0), §9.2), the joint operator of all groups
(one global multiplier, §11.1), the demos' schedule and Adam's momentum (bias-corrected EMA) propagated exactly per
spectral node. Theory-only: gradients and GGN products at init on data batches, no training step.

Bias: Gauss rule of the h-measure (Lanczos from h = P^1/2 g); per node a scalar linear recursion (mean of y, m).
Noise: Gauss rules from NZ noise vectors z = P^1/2 (g_b - g_b')/sqrt2 (covariance = the minibatch covariance at init),
per node the 2x2 second-moment recursion. Risk(c) = bias + noise on the GGN quadratic; argmin over a 1/8-octave grid.
Also reports the continuous D-root (6) from the same rule and the frozen stability edge.
Usage: python demo_proxy27.py SEED PILOT K NZ ARCH...   -> results/proxy27.jsonl
"""
import json
import sys
import time

import numpy as np
import torch

from demo_common import BATCH, BETAS, STEPS, batch, ce, lr_at, make_model, pilot_set
from demo_proxies import GGN, droot, flat, lanczos
from demo_run import frozen_precond

torch.set_num_threads(1)
SCHED = np.array([lr_at(s, 1.0) for s in range(STEPS)])


def mode_recursion(lam, c):
    """Per node: y = phi*h for the mean (unit h), and the noise variance gain per unit step-noise variance.
    Adam with frozen P in whitened coordinates: m <- b m + (1-b) grad; y <- y - c s_t m / (1 - b^(t+1))."""
    b = BETAS[0]
    n = len(lam)
    y, m = np.zeros(n), np.zeros(n)
    S = np.zeros((n, 2, 2))                                   # cov of (y, m) from noise
    for t, s in enumerate(SCHED):
        k = c * s / (1 - b ** (t + 1))
        # m' = b m + (1-b)(h + lam y + z);  y' = y - k m'
        A = np.zeros((n, 2, 2))
        A[:, 1, 0], A[:, 1, 1] = (1 - b) * lam, b
        A[:, 0, 0], A[:, 0, 1] = 1 - k * (1 - b) * lam, -k * b
        u = np.stack([-k * (1 - b) * np.ones(n), (1 - b) * np.ones(n)], 1)   # coefficient of (h + z)
        m_new = b * m + (1 - b) * (1 + lam * y)
        y = y - k * m_new
        m = m_new
        S = A @ S @ A.transpose(0, 2, 1) + u[:, :, None] * u[:, None, :]
    return y, S[:, 0, 0]


def risk(c, bias_rule, noise_rules):
    lam, w = bias_rule
    phi, _ = mode_recursion(lam, c)
    bias = np.sum(w * (phi + 0.5 * lam * phi ** 2))
    noise = 0.0
    for lz, wz in noise_rules:
        _, var = mode_recursion(lz, c)
        noise += 0.5 * np.sum(wz * lz * var) / len(noise_rules)
    return bias + noise, bias, noise


def main():
    seed, pilot, K, NZ = (int(a) for a in sys.argv[1:5])
    for arch in sys.argv[5:]:
        t0 = time.time()
        model = make_model(arch, seed)
        P = frozen_precond(model, seed)
        sq = flat(P.values()).sqrt()
        xp, yp = pilot_set(pilot)
        op = GGN(model, xp, yp)
        g = op.grad()
        mv = lambda v: sq * op.mv(sq * v)
        brule = lanczos(mv, sq * g, K)(K)
        gen = torch.Generator().manual_seed(40_000 + seed)
        nrules, qs = [], []
        for _ in range(NZ):
            gb = []
            for _ in range(2):
                x, y = batch(gen, BATCH)
                model.zero_grad()
                ce(model(x), y).backward()
                gb.append(flat([p.grad for p in model.parameters()]))
            z = sq * (gb[0] - gb[1]) / 2 ** 0.5
            qs.append(0.25 * float(z @ z))
            nrules.append(lanczos(mv, z, K // 2)(K // 2))
        q = float(np.mean(qs))
        Heff = SCHED.sum()
        grid = 2.0 ** np.arange(-14, -1.99, 0.125)
        R = [risk(c, brule, nrules) for c in grid]
        tot = np.array([r[0] for r in R])
        tot = np.where(np.isfinite(tot), tot, np.inf)
        i = int(np.argmin(tot))
        lmax = float(brule[0].max())
        rec = dict(arch=arch, seed=seed, pilot=pilot, K=K, NZ=NZ, q=q, lam_max=lmax,
                   c27=float(grid[i]), log2_c27=float(np.log2(grid[i])), risk27=float(tot[i]),
                   Droot=droot(*brule, q, Heff), edge_gd=2 / lmax, edge_momentum=2 * (1 + BETAS[0]) / lmax,
                   curve={f"{np.log2(c):.3f}": [float(x) for x in r] for c, r in zip(grid[::4], R[::4])},
                   secs=time.time() - t0)
        rec["log2_Droot"] = float(np.log2(rec["Droot"]))
        print(json.dumps(rec), flush=True)
        with open("results/proxy27.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
