"""Claims 5-6 and the sensitivity formula against the in-run drift (prompt addendum / PR #308 findings):
executed Muon (Nesterov mu = 0.95, NS5 (a, b, c), eps 1e-7, zero momentum init) on Y_{t+1} = Y_t - eta NS5(X_t),
g = kappa Y + xi (unit noise per entry), per-entry per-step ratio kappa rms(Y_0) = 0.5 / sqrt(k), T = 64 k steps,
k = 1, 2, 4, 8, 16 (the iso-horizon family, B/D = 1 / T; Prop 20: only B/D matters). Loss: ||Y_T||^2 / ||Y_0||^2.
The lr optimum of the mean final loss per k (coarse then fine grid, common random numbers across lrs, parabola
vertex); local exponents per halving of B/D. Compared with: PR #308's surrogate (`linear_lag.optimum(rms=True)`,
the arrival cusp `run_dominance` reads), and the base-point drift calibration (14.4) alpha = 1 - rho a'/(2a) with a
the engine's weighted NS5 response at the filtered state (`validate._family`'s Delta)."""
import math
import os
import sys
import time

import numpy as np
import torch

from common import A, B, C, EPS, engine

torch.set_num_threads(4)
DT = torch.float64
MU = 0.95
T0, KS, R0 = 64, (1, 2, 4, 8, 16), 0.5
SHAPES = [(32, 32, "flat"), (32, 32, "k^-1"), (32, 32, "rank1"), (32, 96, "flat")]
if len(sys.argv) > 1:
    SHAPES = [s for s in SHAPES if f"{s[0]}x{s[1]}:{s[2]}" in sys.argv[1:]]


def offset(n, m, kind):
    g = torch.Generator().manual_seed(0)
    u = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=DT))[0]
    v = torch.linalg.qr(torch.randn(m, m, generator=g, dtype=DT))[0]
    k = torch.arange(1, min(n, m) + 1, dtype=DT)
    s = {"flat": torch.ones_like(k), "k^-1": 1 / k, "rank1": (k == 1).to(DT)}[kind]
    y = u[:, :len(s)] @ torch.diag(s) @ v[:, :len(s)].T
    return y / y.square().mean().sqrt()


def ns5(x):
    y = x / (torch.linalg.matrix_norm(x, keepdim=True) + EPS)
    for _ in range(5):
        g = y @ y.transpose(-1, -2)
        y = A * y + (B * g + C * g @ g) @ y
    return y


def final_losses(y0, kappa, steps, log2_eta, seeds, seed):
    """(lrs, seeds) final normalised losses, common noise across lrs."""
    eta = (2.0 ** torch.tensor(log2_eta, dtype=DT)).view(-1, 1, 1, 1)
    y = y0.expand(len(log2_eta), seeds, *y0.shape).clone()
    mom = torch.zeros_like(y)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        g = kappa * y + torch.randn((seeds, *y0.shape), generator=gen, dtype=DT)
        mom = MU * mom + g
        y = y - eta * ns5(g + MU * mom)
    return (y.square().sum((-1, -2)) / y0.square().sum()).numpy()


def optimum(y0, kappa, steps, n, m):
    """log2 eta* of the mean final loss: coarse grid (1/4 octave, 24 seeds), fine (1/16, 96 seeds), parabola."""
    centre = math.log2(math.sqrt(m) / steps)
    coarse = np.arange(centre - 4, centre + 4.01, 0.25)
    lc = np.log(final_losses(y0, kappa, steps, coarse, 24, 1).mean(1))
    best = coarse[int(np.argmin(lc))]
    if best in (coarse[0], coarse[-1]):
        raise ValueError("coarse optimum at the grid's edge")
    fine = best + np.arange(-8, 9) / 16
    lf = np.log(final_losses(y0, kappa, steps, fine, 96, 2).mean(1))
    i = min(max(int(np.argmin(lf)), 2), len(fine) - 3)
    coef = np.polyfit(fine[i - 2:i + 3], lf[i - 2:i + 3], 2)
    vertex = -coef[1] / (2 * coef[0]) if coef[0] > 0 else fine[i]
    return float(vertex), float(np.exp(lf.min())), lf


om, Orth = engine()
sys.path.insert(0, os.environ.get("TE_PR308", "/tmp/claude-0/wt308"))
from tensor_engine.calculus import Chain, Orthogonal          # noqa: E402
from tensor_engine.linear_lag import optimum as surrogate     # noqa: E402
FILTER = Chain(Orthogonal(momentum=MU)).transform.momentum_filter(None)
QUINTIC = next(o for o in Orth if o is not Orth.EXACT_POLAR)
H, V = 1 / (1 - MU), (1 + MU) ** 2 + MU ** 4 / (1 - MU ** 2)

for n, m, kind in SHAPES:
    y0 = offset(n, m, kind)
    sv = torch.linalg.svdvals(y0).numpy()
    start = time.time()
    rows = []
    for k in KS:
        ratio = R0 / math.sqrt(k)
        steps = T0 * k
        log2_eta, loss, _ = optimum(y0, ratio, steps, n, m)
        sur = surrogate(FILTER, ratio, steps, rms=True)
        # base-point drift calibration: engine NS5 weighted response at the filtered state, d log a / d log(B/D)
        def a(scale):
            theta = H * ratio * scale * sv / math.sqrt(V)
            return om.expected_step(om.Spectrum(theta, n, m, 1.0), QUINTIC).weighted_response
        delta = (math.log(a(math.exp(-0.025))) - math.log(a(math.exp(0.025)))) / 0.1   # d log a / d log x, rho ~ sqrt x
        rows.append((k, log2_eta, loss, sur, 1 + delta))
        print(f"  {n}x{m} {kind} k={k:2d} T={steps:5d} ratio {ratio:.4f}: log2 eta* {log2_eta:+.4f} (loss {loss:.4g}); "
              f"surrogate log2 eta* {sur:+.4f}; base-point (14.4) exponent {1 + delta:.3f}", flush=True)
    rows = np.array(rows)
    executed = rows[:-1, 1] - rows[1:, 1]                       # per halving of B/D (k doubles)
    surr = (rows[:-1, 3] - np.log2(R0 / np.sqrt(rows[:-1, 0]))) - (rows[1:, 3] - np.log2(R0 / np.sqrt(rows[1:, 0])))
    print(f"{n}x{m} {kind}: executed local exponents per halving {np.round(executed, 3)}")
    print(f"{n}x{m} {kind}: #308 surrogate (arrival cusp) exponents {np.round(surr, 3)}")
    print(f"{n}x{m} {kind}: base-point (14.4) exponents at k = {KS[:-1]}: {np.round(rows[:-1, 4], 3)}")
    print(f"  ({time.time() - start:.0f} s)", flush=True)
