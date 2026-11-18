"""Shared nGPT-block helpers for the P55 counterexample checks (numpy, dtype-generic)."""
import numpy as np


def act(x, kind):
    if kind == "astra":  # sin(x^2) + (x_+)^4 exp(-x^2)
        xp = np.where(x > 0, x, 0)
        return np.sin(x * x) + xp**4 * np.exp(-x * x)
    return np.sin(x * x)


def dact(x, kind):
    d = 2 * x * np.cos(x * x)
    if kind == "astra":
        d = d + np.where(x > 0, (4 * x**3 - 2 * x**5) * np.exp(-x * x), 0)
    return d


def block_fwd(h, a, Wa, Wb, c, rho, kind):
    """h: (n, k) stream columns. Returns output and a cache for backprop."""
    n = h.shape[0]
    z = Wa @ h
    F = Wb @ act(z, kind)
    s = np.sqrt(rho**2 + (F * F).sum(0) / n)
    B = F / s
    y = h + c * a[:, None] * (B - h)
    yn = np.sqrt((y * y).sum(0))
    G = np.sqrt(n) * y / yn
    return G, (h, z, F, s, B, y, yn)


def block_bwd(gout, a, Wa, Wb, c, rho, kind, cache):
    """Returns (cotangent on h, gradient on a summed over columns)."""
    h, z, F, s, B, y, yn = cache
    n = h.shape[0]
    yh = y / yn
    gy = np.sqrt(n) / yn * (gout - yh * (yh * gout).sum(0))
    ga = c * (gy * (B - h)).sum(1)
    gB = c * a[:, None] * gy
    gh = gy - gB
    gF = gB / s - F * (F * gB).sum(0) / (n * s**3)
    gz = dact(z, kind) * (Wb.T @ gF)
    gh = gh + Wa.T @ gz
    return gh, ga


def block_probe(h, a, Wa, Wb, c, rho, kind, row):
    """Lower bounds at one executed stream h (vector) for the block whose W_a has exceptional row `row`.
    Returns z_row, xi_lb, M_lb, Z_lb (tangent operator norm of J_G restricted to a 2-D tangent subspace)."""
    n = h.shape[0]
    r = np.sqrt(n)
    q = h / r
    P = lambda v: v - q * (q @ v)
    z = Wa @ h
    dz = dact(z, kind)
    F = Wb @ act(z, kind)
    s = np.sqrt(rho**2 + F @ F / n)
    B = F / s
    JB = lambda v: (Wb @ (dz * (Wa @ v))) / s - F * (F @ (Wb @ (dz * (Wa @ v)))) / (n * s**3)
    w = Wa[row]
    e1 = P(w)
    e1 /= np.linalg.norm(e1)
    k = P(JB(e1))
    e2 = k - e1 * (e1 @ k)
    e2 /= np.linalg.norm(e2)
    J1, J2 = JB(e1), JB(e2)
    M2 = np.array([[e1 @ J1, e1 @ J2], [e2 @ J1, e2 @ J2]], dtype=float)
    xi = np.linalg.eigvalsh((M2 + M2.T) / 2)[-1] - q @ (B / r)
    M = np.linalg.norm(Wb @ (dz * (Wa @ e1))) / s  # lambda * ||W_b D W_a e1||
    y = h + c * a * (B - h)
    yn = np.linalg.norm(y)
    yh = y / yn
    JG = lambda v, Jv: r / yn * ((v - c * a * v + c * a * Jv) - yh * (yh @ (v - c * a * v + c * a * Jv)))
    Z = np.linalg.svd(np.stack([JG(e1, J1), JG(e2, J2)], 1), compute_uv=False)[0]
    return float(z[row]), float(xi), float(M), float(Z)
