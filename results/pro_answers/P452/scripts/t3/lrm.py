"""T3 item 2: linear-readout model (LRM) under fresh batches.

LRM: x(xi) = U xi (U n x d iid N(0,1), frozen), W n x n trained (iid N(0,1/n)), f = <v, W x>/n, v frozen N(0,1),
loss (f - y)^2/2.  For odd, positively 0-homogeneous Q (sign, Adam eps=0, Lion) the update is exactly rank one:
W_m = W_0 - (t/n) sign(v) q_m^T, q_m = sum_{l<=m} Q_l (column vectors).  So only n-vectors are simulated:
g := W_0^T v ~ N(0, |v|^2/n I) given v, f_m(xi) = <g, x>/n - t mean|v| <q_m, x>/n.
rho(DW x') = |<q, x'>/n| / (rms q rms x').

E1: xi1 = e1, xi2 = e2, xi' = (e1 - e2)/sqrt2, labels +1, k = 3 (two steps): sign gives rho_* = 0, Adam does not.
E2: one-hot, same token twice, labels +1 then -1: accumulated q_2 / |q_1| -> 0 (sign), 2 b1/(1+b1) (Adam), Lion 0 or 2.
"""
import numpy as np
from scipy import integrate

SQ2PI = np.sqrt(2 / np.pi)


def adam_w(m, b1, b2):
    a = np.array([(1 - b1) * b1 ** (m - l) / (1 - b1 ** m) for l in range(1, m + 1)])
    b = np.array([(1 - b2) * b2 ** (m - l) / (1 - b2 ** m) for l in range(1, m + 1)])
    return a, b


def Q(hist, opt, b1=0.9, b2=0.999):
    """hist: list of arrays g_1..g_m (per column). Returns Q_m."""
    m = len(hist)
    H = np.stack(hist)
    if opt == "sign":
        return np.sign(H[-1])
    if opt == "adam":
        a, b = adam_w(m, b1, b2)
        num = (a[:, None] * H).sum(0)
        den = np.sqrt((b[:, None] * H ** 2).sum(0))
        return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    if opt == "lion":
        M = np.zeros_like(H[0])
        for l in range(m - 1):
            M = b2 * M + (1 - b2) * H[l]
        return np.sign(b1 * M + (1 - b1) * H[-1])
    raise ValueError(opt)


def run_lrm(n, xis, ys, xi_read, t, opt, seed, **kw):
    rng = np.random.default_rng(seed)
    d = len(xi_read)
    U = rng.standard_normal((n, d))
    v = rng.standard_normal(n)
    g = rng.standard_normal(n) * np.sqrt(v @ v / n)
    mabs = np.abs(v).mean()
    X = [U @ xi for xi in xis]
    q = np.zeros(n)
    hist = []
    chis = []
    for m, (x, y) in enumerate(zip(X, ys)):
        f = g @ x / n - t * mabs * (q @ x) / n
        chi = f - y
        chis.append(chi)
        hist.append(chi * x)
        q = q + Q(hist, opt, **kw)
    xr = U @ xi_read
    rho = abs(q @ xr / n) / (np.sqrt((q ** 2).mean()) * np.sqrt((xr ** 2).mean()))
    return rho, q, chis


def e1_limit(opt, b1=0.9, b2=0.999, N=4_000_000, seed=0):
    """Limit rho_* at k=3, t->0 (chi -> -1): Monte Carlo over (s1, s2) iid N(0,1)."""
    rng = np.random.default_rng(seed)
    s1, s2 = rng.standard_normal(N), rng.standard_normal(N)
    hist = [-s1, -s2]
    q = Q(hist[:1], opt, b1, b2) + Q(hist, opt, b1, b2)
    sp = (s1 - s2) / np.sqrt(2)
    return abs((q * sp).mean()) / np.sqrt((q ** 2).mean())


def e1_adam_numerator(b1, b2):
    """Exact numerator sqrt(2/pi) + a1 E[s1^2/N] - a2 E[s2^2/N], N = sqrt(c1 s1^2 + c2 s2^2) (polar quadrature)."""
    a, b = adam_w(2, b1, b2)
    # E[s_i^2 / N] = E[r] * E_theta[cos^2 / sqrt(c1 cos^2 + c2 sin^2)], E[r] = sqrt(pi/2) for 2D std normal
    Er = np.sqrt(np.pi / 2)
    f1 = integrate.quad(lambda th: np.cos(th) ** 2 / np.sqrt(b[0] * np.cos(th) ** 2 + b[1] * np.sin(th) ** 2), 0, 2 * np.pi)[0] / (2 * np.pi)
    f2 = integrate.quad(lambda th: np.sin(th) ** 2 / np.sqrt(b[0] * np.cos(th) ** 2 + b[1] * np.sin(th) ** 2), 0, 2 * np.pi)[0] / (2 * np.pi)
    return SQ2PI + a[0] * Er * f1 - a[1] * Er * f2


if __name__ == "__main__":
    e1, e2 = np.eye(3)[0], np.eye(3)[1]
    xr = (e1 - e2) / np.sqrt(2)
    print("== E1: xi1=e1, xi2=e2, read (e1-e2)/sqrt2, labels +1, k=3")
    for opt, kw in [("sign", {}), ("adam", dict(b1=0.9, b2=0.999)), ("adam", dict(b1=0.0, b2=0.999)),
                    ("adam", dict(b1=0.5, b2=0.5)), ("lion", dict(b1=0.9, b2=0.99))]:
        lim = e1_limit(opt, **kw)
        fin = [run_lrm(400_000, [e1, e2], [1.0, 1.0], xr, 1e-3, opt, s, **kw)[0] for s in range(3)]
        print(f"{opt:5s} {kw}: limit rho_* = {lim:.4f}; finite n=4e5, t=1e-3, 3 seeds: {np.round(fin, 4)}")
    for b1, b2 in [(0.9, 0.999), (0.0, 0.999), (0.5, 0.5), (0.0, 1e-9)]:
        print(f"Adam exact numerator (b1,b2)=({b1},{b2}): {e1_adam_numerator(b1, b2):+.5f}")
    print("== E2: one-hot token e1 twice, labels +1, -1; ratio rms(q_2)/rms(Q_1) at small t")
    for opt, kw, pred in [("sign", {}, 0.0), ("adam", dict(b1=0.9, b2=0.999), 2 * 0.9 / 1.9),
                          ("adam", dict(b1=0.0, b2=0.999), 0.0), ("lion", dict(b1=0.9, b2=0.99), 0.0),
                          ("lion", dict(b1=0.99, b2=0.9), 2.0)]:
        out = []
        for t in [1e-2, 1e-3]:
            rho, q, chis = run_lrm(200_000, [e1, e1], [1.0, -1.0], e1, t, opt, 1, **kw)
            out.append(np.sqrt((q ** 2).mean()))
        print(f"{opt:5s} {kw}: rms(q_2) at t=1e-2,1e-3: {np.round(out, 5)}; t->0 prediction {pred:.5f}")
