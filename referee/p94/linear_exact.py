"""P94 referee: the exact (no Monte Carlo) linear-response prediction of the fixed_tokens lr slope.

Muon replaced by its linear response m / (sqrt(v_t) sigma sqrt(d)) (slope.py's "linear" step) is a linear system per
entry: z = (x, m), z' = A_t z + b_t xi. The expected loss ratio is r_K^2 + P_K[x, x] (mean and covariance recursions),
minimised over log2 lr exactly. Its slope is what linear response, lag and zero-init startup alone predict.
Also prints, along the optimum run: the drift statistic of the answer's section 10, tau_t |d_t| / |mu_t| (mean path),
and the filtered SNR rho_t s_t = rms(f_t) / (sqrt(v_t) sigma), f_t the Nesterov-filtered true gradient h x, from the
exact second moments (signal plus the iterate's own noise-driven fluctuation, which the answer's iid model omits).
"""
import math

import numpy as np
from scipy.optimize import minimize_scalar


def loss(log2_lr, mom, h, batch, steps, n=8, drift=False):
    sigma = 1 / math.sqrt(batch)
    lr = 2.0 ** log2_lr * math.sqrt(batch)
    z = np.array([1.0, 0.0, 0.0])           # (x, m, mbar): iterate, momentum buffer, buffer of the true gradient h x
    P = np.zeros((3, 3))
    lag, snr = [], []
    for t in range(steps):
        v = (1 + mom) ** 2 + mom ** 4 * (1 - mom ** (2 * t)) / (1 - mom ** 2)
        eta = lr / (math.sqrt(v) * sigma * n)
        A = np.array([[1 - eta * (1 + mom) * h, -eta * mom ** 2, 0], [h, mom, 0], [h, 0, mom]])
        b = np.array([-eta * (1 + mom), 1.0, 0.0])
        if drift:
            f = np.array([h * (1 + mom), 0, mom ** 2])     # f_t = h x_t + mom (mom mbar_{t-1} + h x_t)
            snr.append(math.sqrt(f @ (P + np.outer(z, z)) @ f) / (math.sqrt(v) * sigma))
        x_old = z[0]
        z = A @ z
        P = A @ P @ A.T + sigma ** 2 * np.outer(b, b)
        if drift:
            cT = (1 - mom ** (t + 2)) / (1 - mom)
            l1 = mom ** 2 / (1 - mom) ** 2 - mom ** (t + 2) * ((t + 1) / (1 - mom) + mom / (1 - mom) ** 2)
            lag.append((l1 / cT) * abs(z[0] - x_old) / abs(z[0]))
    out = z[0] ** 2 + P[0, 0]
    out = out if np.isfinite(out) else math.inf
    return (out, lag, snr) if drift else out


def optimum(mom, h, batch, steps):
    grid = np.arange(-16, 8.01, 0.25)
    with np.errstate(all="ignore"):
        vals = [math.log(loss(g, mom, h, batch, steps)) for g in grid]
    g0 = grid[int(np.argmin(vals))]
    assert 0 < np.argmin(vals) < len(grid) - 1, "optimum at the grid edge"
    res = minimize_scalar(lambda g: math.log(loss(g, mom, h, batch, steps)), bounds=(g0 - 0.5, g0 + 0.5),
                          method="bounded", options={"xatol": 1e-6})
    return res.x


if __name__ == "__main__":
    for mom in (0.5, 0.95):
        for ratio in (0.1, 0.025):
            for k0 in (128, 512, 2048, 8192):
                bs = [1, 2, 4]
                opt = [optimum(mom, ratio, b, k0 // b) for b in bs]
                sl = 0.5 + np.polyfit(np.log2(bs), opt, 1)[0]
                lags, snrs = [], []
                for b, o in zip(bs, opt):
                    _, lag, snr = loss(o, mom, ratio, b, k0 // b, drift=True)
                    lags.append(round(float(np.mean(lag)), 3))
                    snrs.append([round(snr[i], 3) for i in (0, len(snr) // 4, len(snr) // 2, -1)] + [round(float(np.mean(snr)), 3)])
                print(f"mom={mom} ratio={ratio} K0={k0:5d}  exact linear slope = {sl:.3f}  log2 c* = "
                      f"{[round(float(o), 3) for o in opt]}  mean tau|d|/|mu| per B = {lags}")
                print(f"    rho_t s_t per B at t = 0, K/4, K/2, end, and its run mean: {snrs}")
