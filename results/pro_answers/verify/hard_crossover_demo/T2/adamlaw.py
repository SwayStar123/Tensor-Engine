"""Scalar Adam laws on z_t = r + xi_t (unit noise), bias-corrected, eps = 0.

Quadratures (Laplace representation, extends P161's F_s) and a scalar-chain evaluator.
"""
import numpy as np

X = np.linspace(-45.0, 45.0, 9001)
T_GRID = np.exp(X)
DX = X[1] - X[0]


def taps(b1, b2, s, lags=600):
    """Bias-corrected taps p_l, b_l at step s (s=None: stationary, truncated)."""
    if s is None:
        l = np.arange(lags)
        return (1 - b1) * b1**l, (1 - b2) * b2**l
    l = np.arange(s)
    return (1 - b1) * b1**l / (1 - b1**s), (1 - b2) * b2**l / (1 - b2**s)


def _integrate(f):
    return float(np.sum(f * T_GRID) * DX)  # dt = t dx


def moments(b1, b2, s=None):
    """r = 0: g_l = E[d u/d z_{s-l}], E u^2, c = sum g_l = F'(0), E v^-1/2."""
    p, b = taps(b1, b2, s)
    t = T_GRID
    logprod = np.sum(np.log1p(2 * np.outer(t, b)), axis=1)
    base = np.exp(-0.5 * logprod)
    inv = 1.0 / (1 + 2 * np.outer(t, b))  # (grid, lags)
    # g_l = p_l pi^-1/2 int t^-1/2 Prod^-1/2 / (1+2 t b_l) dt
    g = p * (np.sum((base * np.sqrt(t))[:, None] * inv, axis=0) * DX) / np.sqrt(np.pi)
    # E u^2 = sum_k p_k^2 int Prod^-1/2 /(1+2 t b_k) dt
    eu2 = float(np.sum(p**2 * (np.sum((base * t)[:, None] * inv, axis=0) * DX)))
    ev = _integrate(base / np.sqrt(t)) / np.sqrt(np.pi)
    return dict(g=g, eu2=eu2, c=float(g.sum()), kappa=float(g[0]), sumg2=float(np.sum(g**2)), ev_mhalf=ev)


def mean_readout(r, b1, b2, s=None):
    """P161's F_s(r) = E[u_s | r]."""
    p, b = taps(b1, b2, s)
    t = T_GRID
    q = 1 + 2 * np.outer(t, b)
    logprod = np.sum(np.log(q), axis=1)
    expo = -t * r * r * np.sum(b / q, axis=1)
    w = np.sum(p / q, axis=1)
    return r / np.sqrt(np.pi) * _integrate(np.exp(expo - 0.5 * logprod) / np.sqrt(t) * w)


def chain(rho2, T, omega=None, b1=0.9, b2=0.95, n=200_000, chunks=5, seed=0, checkpoints=None):
    """Scalar chain with r ~ N(0, rho2) per replica. Returns per checkpoint the functionals the
    matrix law reads: accumulated f_T = sum_t omega_t u_t and single step u_T.
      ef2, g[t] = E[xi_t f_T], drift2 = E[Phi(r)^2] estimate via two-replica product is skipped (ef2 is total)
    """
    rng = np.random.default_rng(seed)
    omega = np.ones(T) if omega is None else np.asarray(omega, float)
    cps = [T] if checkpoints is None else list(checkpoints)
    out = {c: dict(ef2=0.0, g=np.zeros(c), eu2=0.0, gs=np.zeros(c), ef=0.0, erf=0.0, eru=0.0) for c in cps}
    for _ in range(chunks):
        r = np.sqrt(rho2) * rng.standard_normal(n)
        xi = rng.standard_normal((T, n), dtype=np.float32)
        m = np.zeros(n)
        v = np.zeros(n)
        f = np.zeros(n)
        for t in range(1, T + 1):
            z = r + xi[t - 1]
            m = b1 * m + (1 - b1) * z
            v = b2 * v + (1 - b2) * z * z
            with np.errstate(invalid='ignore', divide='ignore'):
                u = np.where(v > 0, (m / (1 - b1**t)) / np.sqrt(v / (1 - b2**t)), 0.0)
            f = f + omega[t - 1] * u
            if t in out:
                o = out[t]
                o["ef2"] += np.mean(f * f) / chunks
                o["eu2"] += np.mean(u * u) / chunks
                o["g"] += (xi[:t] @ f) / n / chunks
                o["gs"] += (xi[:t] @ u) / n / chunks
                o["erf"] += np.mean(r * f) / chunks
                o["eru"] += np.mean(r * u) / chunks
    return out
