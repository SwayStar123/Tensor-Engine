"""P100 referee: the linear lag/startup slope. Exact recursion (P100 (4), equal to P94's linear_exact.py up to the
lr unit 8), its tables, its constants (30), its first-order formula (21), its asymptotic claim (23), and beta = 0 (69).
Large N uses the time-invariant tail: once beta^(2t) < 1e-17 the moment map is constant, applied by repeated squaring."""
import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar


def vt(b, t):
    return (1 + b) ** 2 + b ** 4 * (1 - b ** (2 * t)) / (1 - b ** 2)


def moment_map(b, a):
    """(U, V, W, 1) -> next, P100 (4) with a_t = a (4x4, the constant column carries the noise)."""
    A, D, e = 1 - (1 + b) * a, -b * b * a, -(1 + b) * a
    return np.array([[A * A, 2 * A * D, D * D, e * e],
                     [A, A * b + D, D * b, e],
                     [1, 2 * b, b * b, 1],
                     [0, 0, 0, 1.0]])


def loss(c, b, h, x0, B, N):
    """E y_K^2 (sigma^2/h^2 units drop out of the argmin), K = N / B, eta_t = c B / sqrt(v_t)."""
    K = N // B
    s = np.array([(h * x0) ** 2 * B, 0, 0, 1.0])
    T = min(K, 2000)
    for t in range(T):
        s = moment_map(b, h * c * B / math.sqrt(vt(b, t))) @ s
    rest = K - T
    if rest:
        M = moment_map(b, h * c * B / math.sqrt(vt(b, 10 ** 6)))
        P = np.eye(4)
        while rest:
            if rest & 1:
                P = M @ P
            M, rest = M @ M, rest >> 1
        s = P @ s
    return s[0] if np.isfinite(s[0]) and s[0] > 0 else np.inf


def cstar(b, h, x0, B, N):
    grid = np.exp(np.linspace(math.log(1e-7), math.log(1.0), 241))
    vals = [math.log(loss(c, b, h, x0, B, N)) for c in grid]
    i = int(np.argmin(vals))
    assert 0 < i < len(grid) - 1
    r = minimize_scalar(lambda lc: math.log(loss(math.exp(lc), b, h, x0, B, N)),
                        bounds=(math.log(grid[i - 1]), math.log(grid[i + 1])), method="bounded",
                        options={"xatol": 1e-10})
    return math.exp(r.x)


def slope(b, h, x0, N, fit="ends"):
    cs = [cstar(b, h, x0, B, N) for B in (1, 2, 4)]
    if fit == "ends":
        return 0.5 + math.log(cs[2] / cs[0]) / math.log(4), cs
    return 0.5 + np.polyfit([0, 1, 2], np.log2(cs), 1)[0], cs


def constants(b):
    d = 1 - b
    V = math.sqrt((1 + b) ** 2 + b ** 4 / (1 - b * b))
    w = [V / math.sqrt(vt(b, t)) for t in range(4000)]
    H = sum(1 - w[t] * (1 - b ** (t + 2)) for t in range(4000))
    T = [d * ((1 + b) * w[j] + sum(b ** (k + 1) * w[j + k] for k in range(1, 3000 - j))) for j in range(1000)]
    Dl = sum(x - 1 for x in T)
    Q = sum((x - 1) ** 2 for x in T)
    L = b * b / d
    return dict(H=H, L=L, gamma=0.5 + L, Omega=2 * Dl + Q, S=Dl + Q, P=L + H + b * b * (2 * b + 1) / (1 + b),
                Delta_minus_L_plus_H=Dl - (L - H), V=V, w0=w[0])


def F(z, k):
    return (-k["gamma"] * z + k["P"] / (1 + math.exp(-2 * z)) - k["H"] / (2 * z) * math.tanh(z)
            + 2 * k["S"] * (z - 1) / (math.exp(2 * z) + 1))


def first_order(b, h, x0, N):
    k = constants(b)
    M = N * h * h * x0 * x0
    z0 = brentq(lambda z: math.exp(2 * z) + 2 * z - 1 - 4 * M, 1e-12, 50)
    return 0.5 + 3 * F(z0, k) / (N * math.log(4)), z0, k


if __name__ == "__main__":
    b = 0.95
    k = constants(b)
    print("constants (30) at 0.95:", {x: round(y, 10) for x, y in k.items()})
    print("table check (h, N, s_ends, s_ols, first-order (21), c*(1,2,4)):")
    for h in (0.1, 0.025):
        for N in (128, 512, 2048, 8192):
            s, cs = slope(b, h, 1.0, N)
            so, _ = slope(b, h, 1.0, N, "ols")
            fo, z0, _ = first_order(b, h, 1.0, N)
            print(f"  h={h} N={N:6d} s={s:.10f} ols={so:.10f} first-order={fo:.10f} z0={z0:.3f} c*={[f'{c:.11f}' for c in cs]}")
    print("asymptotics (23): N (s - 1/2) / log N vs the limit", -3 / (2 * math.log(4)) * (0.5 + b * b / (1 - b)))
    for b2 in (0.95, 0.5, 0.0):
        lim = -3 / (2 * math.log(4)) * (0.5 + b2 * b2 / (1 - b2))
        for N in (2 ** 12, 2 ** 14, 2 ** 16, 2 ** 18, 2 ** 20, 2 ** 22):
            s, _ = slope(b2, 0.1, 1.0, N)
            fo, z0, _ = first_order(b2, 0.1, 1.0, N)
            print(f"  beta={b2} N=2^{int(math.log2(N))}: s-1/2={s - 0.5:+.3e}  N(s-1/2)/logN={N * (s - 0.5) / math.log(N):+.3f}"
                  f"  first-order s-1/2={fo - 0.5:+.3e}  limit {lim:+.3f}  N(s-1/2)={N * (s - 0.5):+.2f}")
    print("beta = 0 Theorem 5 (69): s = 1/2 - 3 tau / (4 N log 4) + R, |R| <= 16(tau/2+tau^2/24)/(N^2 log 4)")
    for N in (64, 256, 1024, 4096):
        r = 0.01
        tau = brentq(lambda t: math.exp(t) + t - 1 - 4 * r * N, 1e-12, 60)
        s, _ = slope(0.0, 0.1, 1.0, N)
        pred = 0.5 - 3 * tau / (4 * N * math.log(4))
        bound = 16 * (tau / 2 + tau ** 2 / 24) / (N * N * math.log(4))
        print(f"  N={N}: exact s={s:.8f} pred={pred:.8f} |err|={abs(s - pred):.2e} bound={bound:.2e} ok={abs(s - pred) <= bound}")
    rb = (1 - b) / (256 * k["w0"])
    Cb = 2 ** 20 / rb ** 4
    print(f"Theorem 3's hypothesis (19) at 0.95: r_beta={rb:.3e}, C_beta={Cb:.3e}, K_min >= 512 C_beta (1+U)^6 >= {512 * Cb:.3e}")
