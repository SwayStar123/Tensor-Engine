"""Target 5: `linear_lag.slope_lin` recomputed independently. Per coordinate (units sigma / h): g_t = y_t + xi_t, the
filter's state written out by hand (Nesterov: m_t = mu m_{t-1} + g_t, u_t = g_t + mu m_t, so h_0 = 1 + mu,
h_k = mu^(k+1); EMA: u_t = mu u_{t-1} + (1 - mu) g_t), the readout u_t / sqrt(v_t), v_t = sum_{k<=t} h_k^2, and
y_{t+1} = y_t - eta u_t / sqrt(v_t). Exact mean / covariance of the 2-state (y, m) propagated; the optimum eta by
scipy bounded minimisation of E y_K^2 on log2 eta; the slope over B = 1, 2, 4 at D = K0, y_0 = ratio sqrt(B), minus
1/2. A Monte Carlo (20000 paths) checks the loss at one point."""
import math
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, __file__.rsplit("/breakit2", 1)[0])
from tensor_engine.calculus import MUON  # noqa: E402
from tensor_engine.linear_filter import Filter  # noqa: E402
from tensor_engine.linear_lag import slope_lin  # noqa: E402


def taps(kind, mu, steps):
    k = np.arange(steps)
    if kind == "nesterov":
        h = mu ** (k + 1.0)
        h[0] = 1 + mu
    else:
        h = (1 - mu) * mu ** k
    return h


def loss(kind, mu, y0, steps, log2_eta):
    eta = 2.0 ** log2_eta
    v = np.cumsum(taps(kind, mu, steps) ** 2)
    # state s = (y, m); xi enters g. Write s' = A s + b xi.
    mean = np.array([y0, 0.0])
    cov = np.zeros((2, 2))
    for t in range(steps):
        c = eta / math.sqrt(v[t])
        if kind == "nesterov":
            # m' = mu m + g, u = g + mu m' = (1 + mu) g + mu^2 m, g = y + xi
            a = np.array([[1 - c * (1 + mu), -c * mu * mu], [1.0, mu]])
            b = np.array([-c * (1 + mu), 1.0])
        else:
            # m' = mu m + (1 - mu) g, u = m'
            a = np.array([[1 - c * (1 - mu), -c * mu], [1 - mu, mu]])
            b = np.array([-c * (1 - mu), 1 - mu])
        mean = a @ mean
        cov = a @ cov @ a.T + np.outer(b, b)
        if not np.isfinite(cov[0, 0]) or cov[0, 0] > 1e12:
            return np.inf
    return mean[0] ** 2 + cov[0, 0]


def optimum(kind, mu, y0, steps):
    grid = np.arange(-24, 6.01, 0.25)
    values = [loss(kind, mu, y0, steps, x) for x in grid]
    best = int(np.argmin(values))
    found = minimize_scalar(lambda x: loss(kind, mu, y0, steps, x), bounds=(grid[best] - 0.5, grid[best] + 0.5),
                            method="bounded", options={"xatol": 1e-7})
    return found.x


def slope(kind, mu, ratio, tokens, batches=(1, 2, 4)):
    etas = [optimum(kind, mu, ratio * math.sqrt(b), round(tokens / b)) for b in batches]
    return float(np.polyfit(np.log2(batches), etas, 1)[0]) - 0.5


def monte_carlo(kind, mu, y0, steps, log2_eta, paths=20000, seed=0):
    rng = np.random.default_rng(seed)
    h = taps(kind, mu, steps)
    v = np.cumsum(h ** 2)
    y, m = np.full(paths, y0), np.zeros(paths)
    for t in range(steps):
        g = y + rng.standard_normal(paths)
        if kind == "nesterov":
            m = mu * m + g
            u = g + mu * m
        else:
            m = mu * m + (1 - mu) * g
            u = m
        y = y - 2.0 ** log2_eta * u / math.sqrt(v[t])
    return (y ** 2).mean(), (y ** 2).std() / math.sqrt(paths)


if __name__ == "__main__":
    nesterov = MUON.transform.momentum_filter(None)
    print("engine Nesterov taps", [round(float(x), 6) for x in nesterov(np.arange(4))], "mine",
          taps("nesterov", 0.95, 4).round(6).tolist())
    for k0 in (128, 512, 2048):
        print(f"nesterov 0.95 ratio 0.1 K0 {k0}: independent slope {slope('nesterov', 0.95, 0.1, k0):.4f}, engine "
              f"{slope_lin(nesterov, 0.1, k0):.4f}", flush=True)
    ema = Filter.ema(0.9)
    print("engine EMA taps", [round(float(x), 6) for x in ema(np.arange(4))], "mine",
          taps("ema", 0.9, 4).round(6).tolist())
    for ratio, k0 in ((0.1, 128), (0.1, 512), (0.025, 512)):
        print(f"ema 0.9 ratio {ratio} K0 {k0}: independent slope {slope('ema', 0.9, ratio, k0):.4f}, engine "
              f"{slope_lin(ema, ratio, k0):.4f}", flush=True)
    x = optimum("nesterov", 0.95, 0.1 * 2, 128)
    print(f"MC check nesterov y0 0.2 K 128 at its optimum log2 eta {x:.4f}: exact {loss('nesterov', 0.95, 0.2, 128, x):.5f}"
          f", Monte Carlo {monte_carlo('nesterov', 0.95, 0.2, 128, x)}")
    x = optimum("ema", 0.9, 0.1, 512)
    print(f"MC check ema y0 0.1 K 512 at its optimum log2 eta {x:.4f}: exact {loss('ema', 0.9, 0.1, 512, x):.5f}, "
          f"Monte Carlo {monte_carlo('ema', 0.9, 0.1, 512, x)}")
