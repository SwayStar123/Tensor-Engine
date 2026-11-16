"""P99's first-order exponent correction (its (29)) evaluated at the harness's operating point, against the measured
Delta_NL. Inputs: j, S of the 8x8 quintic under unit isotropic noise (p116_checks.out), alpha/beta of the cubic
(p102_cubic.out), the harness offset direction e, rho^2 and the Hermite multipliers A_q of the Nesterov filter, and the
exact linear surrogate's own contraction z at its optimum (the lag-free SDE's z0 should match it).
Two readings of R = 4 j^2 A K / S: P99's literal marginal S, and the long-run (Green-Kubo) S_LR of P116 (40)-(41),
bracketed between A_1 tr C_1 + (S - tr C_1) and A_1 tr C_1 + A_3 (S - tr C_1)."""
import math

import numpy as np
import torch
from scipy.optimize import brentq

from p100_lag import cstar, vt

J, S = 0.268313, 6.7130             # 8x8, unit isotropic noise: p102_hermite.out (j), p116_checks.out (S)
ALPHA, BETA3 = 0.0044807, -0.0468076   # p102_cubic.out
D, R0 = 64, 0.1


def kappa_e():
    off = torch.randn((8, 8), generator=torch.Generator().manual_seed(0), dtype=torch.float64).numpy()
    s = np.linalg.svd(off / np.linalg.norm(off), compute_uv=False)
    return -(ALPHA + BETA3 * (s ** 4).sum())


def filter_consts(beta):
    w = np.r_[1 + beta, beta ** np.arange(2, 4000)]
    v = (w ** 2).sum()
    r1 = ((1 + beta) * beta ** 2 + beta ** 5 / (1 - beta ** 2)) / v
    return w.sum() ** 2 / v, 1 + 2 * r1 ** 3 / (1 - beta ** 3)


def delta1(A, R, kap, nu, d=D):
    z = brentq(lambda z: math.exp(z) + z - 1 - R, 1e-12, 80)
    E = math.exp(-z)
    H = -2 * z * z + 8 * z - 2 + E * (2 * z * z - 12 * z + 4) - 2 * (z - 1) ** 2 * E * E
    mean = A * kap * R * E * (1 - 2 * E) / (z * (1 + E)) - A * H / (2 * d * R * z * (1 + E))
    noise = A * nu / R * (4 - z) * math.tanh(z / 2)
    return z, mean, noise


def fitted(A1, R, kap, nu):
    """OLS slope over log2 B in {0,1,2} of log2 z*(A_B), z*(A) = z0 (1 + Delta1(A)) to first order (Delta1 is linear
    in A at fixed R): the first-order prediction of the harness's fitted Delta."""
    z, m, n = delta1(A1, R, kap, nu)
    pts = [math.log2(1 + (m + n) * b) for b in (1, 2, 4)]
    return np.polyfit([0, 1, 2], pts, 1)[0], z, m, n


def surrogate_z(beta, k0, h=0.1):
    """-2 log(E x_K / x_0) of the exact linear surrogate at its optimum lr (B = 1): its realised contraction."""
    c = cstar(beta, h, 1.0, 1, k0)
    y, p = 1.0, 0.0
    for t in range(k0):
        a = h * c / math.sqrt(vt(beta, t))
        y, p = y - a * ((1 + beta) * y + beta * beta * p), beta * p + y
    return -2 * math.log(abs(y))



def closed_form_check():
    """(29) against (27) with F1 from the integral (23) by quadrature and its z-derivative by central differences;
    (31)'s bound; (40) against bivariate-normal quadrature."""
    from scipy.integrate import quad as integrate
    from scipy.stats import multivariate_normal, norm
    for kap, d, nu, R in ((0.0082, 64, 0.013, 30.0), (0.04, 8, 0.1, 500.0), (-0.01, 16, 0.05, 5.0)):
        def F1(z):
            def integrand(t):
                u, v = math.exp(-z * t), z / R * (1 - math.exp(-z * t))
                return math.exp(-z * (1 - t)) * (z * (kap * u * u + u * v / d + v * v / (2 * d)) - nu * z * z / R * (u + v))
            return integrate(integrand, 0, 1, epsabs=1e-14, epsrel=1e-13)[0]
        z0 = brentq(lambda z: math.exp(z) + z - 1 - R, 1e-12, 80)
        h = 1e-4
        d1 = -1 * R / (z0 * (1 + math.exp(-z0))) * (F1(z0 + h) - F1(z0 - h)) / (2 * h)   # (27) per unit A
        _, m, n = delta1(1.0, R, kap, nu, d)
        bound = z0 / R * (14 * abs(kap) + 16 / d + 5 * abs(nu))
        print(f"  (27) by quadrature {d1:+.8f}  vs (29) {m + n:+.8f}; |(29) - kappa/z0| = {abs(m + n - kap / z0):.4f} "
              f"<= (31) {bound:.4f} (z0 = {z0:.3f} >= 1)")
    for r in (0.2, 0.5, 0.9):
        def C(a):
            p = multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([a, a])     # P(Z < a, W < a)
            same = 2 * p + 1 - 2 * norm.cdf(a)          # P(both < a) + P(both > a) for Z+?: signs of a+Z = sign(Z > -a)
            e = 2 * norm.cdf(a) - 1
            return (2 * same - 1) - e * e
        h = 0.02
        num = (C(h) - 2 * C(0) + C(-h)) / (2 * h * h)
        print(f"  (40) r={r}: C''(0)/2 numerically {num:+.5f} vs {-2 / math.pi * (1 - math.sqrt((1 - r) / (1 + r))):+.5f}")


if __name__ == "__main__":
    kap = kappa_e()
    nu = J * J / S
    print(f"kappa(e) = {kap:.5f} (harness offset), j = {J}, S = {S}, d nu = {D * nu:.4f}")
    for beta in (0.95, 0.5):
        rho2, A3 = filter_consts(beta)
        A1 = rho2 * D * R0 ** 2
        trC1 = D * J * J
        for k0 in (512, 2048, 8192):
            lit = fitted(A1, 4 * J * J * A1 * k0 / S, kap, nu)
            lo = fitted(A1, 4 * J * J * A1 * k0 / (rho2 * trC1 + A3 * (S - trC1)), kap, nu)
            hi = fitted(A1, 4 * J * J * A1 * k0 / (rho2 * trC1 + (S - trC1)), kap, nu)
            print(f"beta={beta} K0={k0}: A_1={A1:.2f}; surrogate z at optimum {surrogate_z(beta, k0):.2f}")
            for name, (fit, z, m, n) in (("literal (marginal S)", lit), ("long-run S_LR, A_3 bound", lo),
                                         ("long-run S_LR, A_1 bound", hi)):
                print(f"    {name:26s}: z0={z:.2f}  Delta1(A_1) mean {m:+.4f} noise {n:+.4f}  fitted over B=1,2,4: "
                      f"{fit:+.4f} (mean only {np.polyfit([0, 1, 2], [math.log2(1 + m * b) for b in (1, 2, 4)], 1)[0]:+.4f})")
    closed_form_check()


def path_predictions():
    """Long-run reading (A_3 bound) along fixed_tokens (A_B = A_1 B, R fixed) and fixed_batch under the harness's
    force scaling (H ~ D^-1/2: A = A_1 / f, K = K0 f, R fixed): the sqrt(B/D) G(B/D) structure predicts opposite shifts."""
    kap, nu = kappa_e(), J * J / S
    for beta, k0s in ((0.95, (512, 2048, 8192, 32768)), (0.5, (2048,))):
        rho2, A3 = filter_consts(beta)
        A1, trC1 = rho2 * D * R0 ** 2, D * J * J
        for k0 in k0s:
            R = 4 * J * J * A1 * k0 / (rho2 * trC1 + A3 * (S - trC1))
            z, m, n = delta1(A1, R, kap, nu)
            tok = np.polyfit([0, 1, 2], [math.log2(1 + (m + n) * f) for f in (1, 2, 4)], 1)[0]
            bat = np.polyfit([0, 1, 2], [math.log2(1 + (m + n) / f) for f in (1, 2, 4)], 1)[0]
            print(f"beta={beta} K0={k0}: z0={z:.2f}; predicted Delta fixed_tokens {tok:+.4f}, fixed_batch {bat:+.4f}")
