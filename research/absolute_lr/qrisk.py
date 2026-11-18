"""Model (Q) for a frozen-preconditioner optimizer: per kernel mode i (curvature lam_i per unit base constant c,
residual mass mu_i = (v_i . e)^2 / 2N, gradient-noise variance nu_i per sample), the exact terminal risk of EMA
momentum (beta1, bias-corrected) with a warmup schedule, plus (Q)'s power-law closed form.
"""
import math

import numpy as np


def schedule(steps: int, warmup: int):
    t = np.arange(1, steps + 1)
    return np.minimum(1.0, t / max(warmup, 1))


def exact_risk(c_grid, lam, mu, nu, batch: int, steps: int, warmup: int, beta1: float):
    """Terminal excess loss sum_i 1/2 lam_i E[x_i(T)^2] for every c in c_grid: (len(c_grid),) array (inf if
    divergent). Exact second-moment recursion of m' = b m + (1-b)(lam x + xi), x' = x - c_t m' / (1 - b^t)."""
    c = np.asarray(c_grid, float)[:, None]
    lam, mu, nu = (np.asarray(a, float)[None, :] for a in (lam, mu, nu))
    keep = lam > 0
    lam_s = np.where(keep, lam, 1.0)
    xx = np.where(keep, 2 * mu / lam_s, 0.0) * np.ones_like(c)
    xm = np.zeros_like(xx)
    mm = np.zeros_like(xx)
    s = (1 - beta1) ** 2 * nu / batch
    b = beta1
    with np.errstate(over="ignore", invalid="ignore"):
        for t, w in enumerate(schedule(steps, warmup), start=1):
            k = c * w / (1 - b**t) if b > 0 else c * w
            uu = b * b * mm + 2 * b * (1 - b) * lam * xm + (1 - b) ** 2 * lam**2 * xx
            xu = b * xm + (1 - b) * lam * xx
            xx, xm, mm = xx - 2 * k * xu + k * k * uu + k * k * s, xu - k * uu - k * s, uu + s
    risk = 0.5 * (lam * xx * keep).sum(1)
    return np.where(np.isfinite(risk), risk, np.inf)


def argmin_c(c_grid, risk):
    """Grid argmin refined by a parabola in log c through the three points around it."""
    i = int(np.argmin(risk))
    if i in (0, len(risk) - 1) or not np.isfinite(risk[i - 1 : i + 2]).all():
        return float(c_grid[i]), True
    x = np.log(c_grid[i - 1 : i + 2])
    y = risk[i - 1 : i + 2]
    a, bb, _ = np.polyfit(x, y, 2)
    return float(np.exp(-bb / (2 * a))), False


def powerlaw_fit(lam, mu, lo: float, hi: float):
    """Least squares of log mu([0,x]) = log M + alpha log x over eigenvalues in [lo, hi]."""
    order = np.argsort(lam)
    lam_s, cum = lam[order], np.cumsum(mu[order])
    sel = (lam_s >= lo) & (lam_s <= hi) & (cum > 0)
    if sel.sum() < 5:
        return math.nan, math.nan, int(sel.sum())
    alpha, logm = np.polyfit(np.log(lam_s[sel]), np.log(cum[sel]), 1)
    return float(np.exp(logm)), float(alpha), int(sel.sum())


def closed_form(lam, mu, nu, batch: int, steps: int, c0: float, iters: int = 20):
    """(Q)'s rho* = (alpha a B / b)^(1/(alpha+1)), a = M Gamma(alpha+1) (2T)^-alpha, M, alpha fitted on the decade
    window centred on 1/(2 c T), b = sum nu_i / 4 over modes with c lam_i T > 1; iterated from c0 to a fixed point."""
    c = c0
    for _ in range(iters):
        centre = 1 / (2 * c * steps)
        m, alpha, n = powerlaw_fit(lam, mu, centre / math.sqrt(10), centre * math.sqrt(10))
        b = nu[lam * c * steps > 1].sum() / 4
        if not (np.isfinite(alpha) and alpha > 0 and b > 0):
            return dict(c=math.nan, M=m, alpha=alpha, b=b, n_window=n)
        a = m * math.gamma(alpha + 1) * (2 * steps) ** -alpha
        c_new = (alpha * a * batch / b) ** (1 / (alpha + 1))
        if abs(math.log(c_new / c)) < 1e-4:
            c = c_new
            break
        c = math.sqrt(c * c_new)
    return dict(c=c, M=m, alpha=alpha, b=b, n_window=n)
