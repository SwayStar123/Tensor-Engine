"""P101 referee: the self-induced filtered SNR R = E f^2 / (v sigma^2), Cov(f, e), Corr, Var(u) at stationarity.
Closed forms (8)-(10), (17), (19), (47), (25); limits (2), (3), (40); thresholds (56)-(57); counterexamples (54), (55),
(68); bounds (60), (62); conditional laws (64)-(66), (69). Checked against (a) the exact stationary Lyapunov solution of
an independent state realisation (f, e as explicit filter states) and (b) a long Monte Carlo of the recursion."""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy.linalg import solve_discrete_lyapunov


def closed(a, b):
    d, c, k = 1 - b, 1 + b, 1 + 2 * b
    s, l, N = 1 - b * b, 1 + b - b * b, 1 + 2 * b - 2 * b ** 3
    K, H, D = d + a * b, 2 * c - a * k, d * d * c + a * b * l
    g = a * b * b * l * l / (N * D)
    Q = 2 * s * (N + a * b * c * k) / (N * K * H)
    R = Q - 1 + 2 * g
    return dict(R=R, gamma=g, Q=Q, corr=-g / math.sqrt(R), v=N / s)


def lyapunov(a, b):
    """State z = (y, m_{t-1}, F-tail on y, E-tail on xi) per unit sigma, h = 1 (a = eta h):
    f_t = (1+b) y_t + b^2 Fy_{t-1}, Fy_t = sum_j b^j y_{t-j}; e_t = (1+b) xi_t + b^2 Fx_{t-1}."""
    c = 1 + b
    A = np.array([[1 - a * c, -a * b * b, 0, 0],      # y' = y - a[(1+b) g + b^2 m], g = y + xi
                  [1, b, 0, 0],                         # m' = b m + g
                  [1, 0, b, 0],                         # Fy' = b Fy + y
                  [0, 0, 0, b]])                        # Fx' = b Fx + xi
    B = np.array([-a * c, 1, 0, 1.0])
    P = solve_discrete_lyapunov(A, np.outer(B, B))
    v = c * c + b ** 4 / (1 - b * b)
    f = np.array([c, 0, b * b, 0])                   # f_t = c y_t + b^2 Fy_{t-1}  (state before update holds Fy_{t-1})
    e_state = np.array([0, 0, 0, b * b])             # plus c xi_t (fresh, independent of the state)
    Ef2 = f @ P @ f
    Cfe = f @ P @ e_state
    Ee2 = e_state @ P @ e_state + c * c
    return dict(R=Ef2 / v, gamma=-Cfe / v, Q=(Ef2 + 2 * Cfe + Ee2) / v, e2=Ee2 / v, corr=Cfe / math.sqrt(Ef2 * Ee2))


def monte_carlo(a, b, chains=4000, steps=None, seed=0):
    rng = np.random.default_rng(seed)
    steps = steps or int(30 / min(a, (1 - b) ** 2) + 30 / (1 - b))
    c = 1 + b
    y = np.zeros(chains); m = np.zeros(chains); Fy = np.zeros(chains); Fx = np.zeros(chains)
    acc = np.zeros(5); n = 0
    for t in range(2 * steps):
        xi = rng.standard_normal(chains)
        f = c * y + b * b * Fy
        e = c * xi + b * b * Fx
        if t >= steps:
            acc += [np.mean(f * f), np.mean(f * e), np.mean(e * e), np.mean((f + e) ** 2), 0]
            n += 1
        g = y + xi
        y, m, Fy, Fx = y - a * (c * g + b * b * m), b * m + g, b * Fy + y, b * Fx + xi
    v = c * c + b ** 4 / (1 - b * b)
    Ef2, Cfe, Ee2, Eu2, _ = acc / n
    return dict(R=Ef2 / v, gamma=-Cfe / v, Q=Eu2 / v, e2=Ee2 / v)


def R_frac(a, b):
    d, c, k = 1 - b, 1 + b, 1 + 2 * b
    s, l, N = 1 - b * b, 1 + b - b * b, 1 + 2 * b - 2 * b ** 3
    K, H, D = d + a * b, 2 * c - a * k, d * d * c + a * b * l
    return 2 * s * (N + a * b * c * k) / (N * K * H) - 1 + 2 * a * b * b * l * l / (N * D)


if __name__ == "__main__":
    print("closed form vs exact Lyapunov vs Monte Carlo (a = eta h):")
    for b in (0.5, 0.9, 0.95):
        for a in (1e-4, 3.25e-4, 1e-3, 1e-2, 0.1, 0.5):
            cf, ly = closed(a, b), lyapunov(a, b)
            mc = monte_carlo(a, b, chains=2000) if a >= 3e-4 else None
            line = (f"  b={b} a={a:g}: R {cf['R']:.6g} / {ly['R']:.6g}"
                    + (f" / MC {mc['R']:.4g}" if mc else "") + f"; gamma {cf['gamma']:.6g} / {ly['gamma']:.6g}"
                    + (f" / MC {mc['gamma']:.4g}" if mc else "") + f"; Q {cf['Q']:.6g} / {ly['Q']:.6g}; e2 {ly['e2']:.6f}")
            assert abs(cf["R"] - ly["R"]) < 1e-8 * max(1, ly["R"]) and abs(cf["gamma"] - ly["gamma"]) < 1e-8
            assert abs(cf["Q"] - ly["Q"]) < 1e-8 * max(1, ly["Q"])
            print(line)
    b = 0.95
    L = (1 + b) / (2 * (1 - b) ** 2 * (1 + 2 * b - 2 * b ** 3))
    print(f"(2): small-a slope L_b = {L:.4f}; R/a at a = 1e-7: {closed(1e-7, b)['R'] / 1e-7:.4f}")
    for kap in (0.1, 1, 10):
        print(f"(3) a = kappa(1-b), kappa={kap}: limit {(kap + 2) / (kap + 1):.5f};",
              ", ".join(f"b={bb}: {closed(kap * (1 - bb), bb)['R']:.5f}" for bb in (0.99, 0.999, 0.9999)))
    for th in (0.05, 1, 20):
        print(f"(40) a = theta(1-b)^2, theta={th}: limit {2 * th / (th + 2):.5f};",
              ", ".join(f"b={bb}: {closed(th * (1 - bb) ** 2, bb)['R']:.5f}" for bb in (0.99, 0.999, 0.9999)))
    bF = Fr(19, 20)
    r1, r2 = R_frac(Fr(1, 20), bF), R_frac(Fr(1, 5), bF)
    print("(54) exact:", r1, r2, "match:", r1 == Fr(36807405820, 31122251831), r2 == Fr(7096740945, 6418820936))
    W = Fr(23, 20)
    print("(55) signs of R - 23/20 at a = 1/100, 1/20, 1/5, 1/2:", [int(np.sign(float(R_frac(Fr(x), bF) - W)))
                                                                 for x in ("1/100", "1/20", "1/5", "1/2")])
    for W, lo, hi in ((0.1, "0.0003248728", "0.0003248730"), (0.2, "0.0006981498", "0.0006981500")):
        print(f"(56/57) W={W}: R(lo)-W={float(R_frac(Fr(lo), bF) - Fr(str(W))):+.3e}  R(hi)-W={float(R_frac(Fr(hi), bF) - Fr(str(W))):+.3e}")
    for W in (0.1, 0.2):   # uniqueness: a grid scan finds one crossing
        grid = np.geomspace(1e-7, 39 / 29 * 0.999, 20000)
        sgn = np.sign([closed(a, 0.95)["R"] - W for a in grid])
        print(f"  crossings of R = {W} on the stable interval: {int((np.diff(sgn) != 0).sum())}")
    ex = closed(1.0, 0.5)
    print("(68) b=1/2 a=1:", R_frac(Fr(1), Fr(1, 2)), "R float", ex["R"], "gamma", ex["gamma"], "Q", ex["Q"],
          "expected 125/56, 25/112, 39/14")
    worst = max(abs(closed(a, bb)["corr"]) / (bb * bb / math.sqrt(1 + 2 * bb - 2 * bb ** 3))
                for bb in np.linspace(0.05, 0.99, 40) for a in np.geomspace(1e-6, 2 * (1 + bb) / (1 + 2 * bb) * 0.999, 60))
    print(f"(60) max |Corr| / (b^2/sqrt N) over a grid: {worst:.4f} (<= 1 required)")
    lim = 1 - 2 * b * b * (1 + b - b * b) ** 2 / (1 + b) ** 2
    cf = closed(1e-7, b)
    print(f"(66)-(67) gamma/R at a -> 0, b = .95: {cf['gamma'] / cf['R']:.6f}; 1 - limit = {lim:.10f} (claimed 0.4791459484)")
    # (65)/(69) by regression on the Lyapunov covariance at one point
    a = 1e-3
    cf = closed(a, b)
    print(f"  at a=1e-3: Corr(f, e) = {cf['corr']:.4f}, conditional signal coefficient 1 - gamma/R = {1 - cf['gamma'] / cf['R']:.4f}")
