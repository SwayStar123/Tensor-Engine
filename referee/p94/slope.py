"""P94 referee: does the nonlinear window explain the beta = 0.95 fixed_tokens lr slope?

Re-runs the break-it quadratic (8x8, H = ratio * I, offset ~ N(0,1) unit RMS, per-entry noise 1/sqrt(B), Nesterov
zero-init state, lr = 2^m sqrt(B) along fixed_tokens) with the harness's own optimum search (`experiments.fuzz.optimum`)
for two steps on the same noise:
  muon    Phi(m), the damped 5-step quintic (as `newton_schulz.orthogonalise`, eps 1e-7)
  linear     m / (sqrt(v_t) sigma sqrt(d)): Muon's linear response with no nonlinearity (same filter, lag, startup)
  meanfield  linear, but the filtered mean's response scaled by the measured efficiency L(rho_t |mu_bar| / sigma)
             (the answer's F(rho mu_bar), efficiency.json): the cubic-and-beyond mean-response theory alone
  meanvar    meanfield plus Muon's measured update-noise level: E|Phi - F|^2 = V(a) E|Phi(G)|^2 (efficiency.json)
  linnoise   linear with Muon's zero-signal noise level (meanvar at L = V = 1): isolates the constant noise share
Slope = 1/2 + d log2 c* / d log2 B. Also logs the filtered SNR rho_t s_t along the optimum runs.
usage: slope.py MOMENTUM K0 RATIO STEP SEED
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from experiments.fuzz.optimum import SEEDS, _coarse_seeds, base_centre, optimum, _rng
from experiments.fuzz.quadratic import Condition, path, stream_seed

COEF = (3.4445, -4.7750, 2.0315)
EFF = json.load(open(Path(__file__).with_name("efficiency.json")))   # efficiency.py
N = 8


def quintic(m, eps=1e-7):
    x = m / (np.linalg.norm(m, axis=(-2, -1), keepdims=True) + eps)
    for _ in range(5):
        s = x @ np.swapaxes(x, -1, -2)
        x = COEF[0] * x + (COEF[1] * s + COEF[2] * s @ s) @ x
    return x


def run(step, mom, ratio, cond, lrs, seeds, seed, log=None):
    """(len(lrs), seeds) final loss over initial; ``log``: per-step mean filtered SNR rho_t * |mu_bar| / sqrt(tr Sigma)."""
    offset = np.random.default_rng(0).standard_normal((N, N))
    offset /= np.sqrt((offset ** 2).mean())
    h, sigma = ratio, 1 / math.sqrt(cond.batch)
    lrs = np.asarray(lrs, dtype=float)[:, None, None, None]
    x = np.broadcast_to(offset, (lrs.shape[0], seeds, N, N)).copy()
    m = np.zeros_like(x)
    mbar = np.zeros_like(x)          # filtered mean (noise-free part of the filter input)
    rng = np.random.default_rng(stream_seed(seed, cond.batch, cond.steps) % 2 ** 63)
    snr = []
    for t in range(cond.steps):
        xi = rng.standard_normal((seeds, N, N)) * sigma
        mu = h * x
        m = mom * m + mu + xi
        mbar = mom * mbar + mu
        u = mu + xi + mom * m
        v = (1 + mom) ** 2 + mom ** 4 * (1 - mom ** (2 * t)) / (1 - mom ** 2)      # startup v_t (10.5)
        filt = mu + mom * mbar                           # Nesterov-filtered true gradient
        scale = math.sqrt(v) * sigma
        if log is not None:
            snr.append(float(np.linalg.norm(filt, axis=(-2, -1)).mean(1)[0] / (scale * N)))
        if step == "muon":
            upd = quintic(u)
        elif step == "linear":
            upd = u / (scale * N)
        else:
            a = np.linalg.norm(filt, axis=(-2, -1), keepdims=True) / scale
            eff = 1.0 if step == "linnoise" else np.interp(a, EFF["a"], EFF["L"])
            if step == "meanfield":                      # mean response F(rho mu_bar), noise linear
                upd = (u + (eff - 1) * filt) / (scale * N)
            else:                                        # meanvar: and Muon's noise level V(a) / linear fraction
                noise = np.sqrt((1.0 if step == "linnoise" else np.interp(a, EFF["a"], EFF["V"])) / EFF["linear_fraction"])
                upd = (eff * filt + noise * (u - filt)) / (scale * N)
        x = x - lrs * upd
    if log is not None:
        log.extend(snr)
    final = (h * x ** 2).sum((-2, -1)) / 2 / ((h * offset ** 2).sum() / 2)
    return np.where(np.isfinite(final), final, np.inf)


def slope(step, mom, k0, ratio, seed):
    base = Condition(1, k0)
    conds = path("fixed_tokens", base)

    def measure(cond, seeds):
        return lambda grid: run(step, mom, ratio, cond, 2.0 ** np.asarray(grid) * math.sqrt(cond.batch), seeds, seed)

    centre = base_centre(measure(base, _coarse_seeds(SEEDS)), "lr")
    optima = [optimum(measure(cd, SEEDS), centre, _rng(seed, cd)) for cd in conds]
    pts = [o.log2_c for o in optima]
    x = np.log2([cd.batch for cd in conds])
    draws = np.stack([o.draws for o in optima])
    ok = np.isfinite(draws).all(0)
    sd = float(np.std(np.polyfit(x, draws[:, ok], 1)[0], ddof=1))
    snr = []
    for cd, o in zip(conds, optima):
        log = []
        run(step, mom, ratio, cd, [2.0 ** o.log2_c * math.sqrt(cd.batch)], 1, seed, log)
        snr.append([round(log[i], 4) for i in (0, len(log) // 8, len(log) // 4, len(log) // 2, len(log) - 1)])
    return dict(step=step, mom=mom, k0=k0, ratio=ratio, seed=seed, slope=0.5 + float(np.polyfit(x, pts, 1)[0]),
                sd=sd, optima=[round(p, 3) for p in pts], reasons=[o.reason for o in optima],
                rho_s_at_0_1_8_1_4_1_2_end=snr)


if __name__ == "__main__":
    mom, k0, ratio, step, seed = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5])
    print(json.dumps(slope(step, mom, k0, ratio, seed)), flush=True)
