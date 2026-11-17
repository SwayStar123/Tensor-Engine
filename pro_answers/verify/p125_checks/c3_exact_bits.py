"""Exact / small pieces: Prop 1 constants, (10.2) / (10.4) lag sums, (16.1) J_h, Prop 12 (flat strong mean, MC),
(11.1) rank-one strong correction (MC), Prop 23's closed form, (15.6) and the identity (15.4) by finite differences,
Prop 21's sign counterexample."""
import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from common import polar, report

fails = 0
mu = 0.95
J = 4000
h = np.array([1 + mu] + [mu ** (j + 1) for j in range(1, J)])
H, V = h.sum(), (h * h).sum()
fails += report("Prop 1 H, V", abs(H - 20) < 1e-9 and abs(V - ((1 + mu) ** 2 + mu ** 4 / (1 - mu * mu))) < 1e-9,
                f"H {H:.10f} V {V:.12f} H/sqrtV {H / math.sqrt(V):.12f} H^2/V {H * H / V:.12f}")
Ck = np.array([h[:-k] @ h[k:] for k in range(1, 40)])
pred = np.array([mu ** (k + 1) * (1 + mu - mu * mu) / (1 - mu * mu) for k in range(1, 40)])
fails += report("Prop 1 C_k", np.abs(Ck - pred).max() < 1e-9)
r = np.concatenate([[1.0], Ck / V])
rk = np.array([h[:-k] @ h[k:] / V for k in range(1, 3000)])
fails += report("1 + 2 sum r_k = H^2/V", abs(1 + 2 * rk.sum() - H * H / V) < 1e-8, f"r1 {rk[0]:.10f}")
for t in (0, 1, 5):
    ht = h[:t + 1]
    fails += report(f"startup H_t, V_t at t={t}", abs(ht.sum() - H * (1 - mu ** (t + 2))) < 1e-12
                    and abs((ht * ht).sum() - (V - mu ** (2 * t + 4) / (1 - mu * mu))) < 1e-12)
for ell, val in ((1, 32.90445054), (2, 14.04992262), (3, 8.11554506)):
    tau = 1 + 2 * np.sum(rk ** ell)
    form = 1 + 2 * rk[0] ** ell / (1 - mu ** ell)
    fails += report(f"(10.2) tau_{ell}", abs(tau - form) < 1e-8 and abs(form - val) < 1e-7, f"{tau:.8f}")
for ell in (1, 3):
    for T in (5, 64):
        direct = 1 + 2 / T * sum((T - k) * rk[k - 1] ** ell for k in range(1, T))
        r1 = rk[0]
        form = 1 + 2 * r1 ** ell / T * ((T - 1) - T * mu ** ell + mu ** (ell * T)) / (1 - mu ** ell) ** 2
        fails += report(f"(10.4) tau_(ell={ell},T={T})", abs(direct - form) < 1e-10, f"{direct:.8f} vs {form:.8f}")
Jh = (np.arange(J) * h).sum()
fails += report("(16.1) J_h = mu^2/(1-mu)^2", abs(Jh - mu * mu / (1 - mu) ** 2) < 1e-8, f"{Jh:.6f}")
gamma1 = (8 / (3 * math.pi)) ** 2
fails += report("gamma_1 -> 64/(9 pi^2)", abs(gamma1 - 0.720506) < 1e-6, f"{gamma1:.6f}")

# Prop 12: flat strong mean, phi in [1 - 2 s^2 M / theta^2, 1]
rng = np.random.default_rng(12)
for n, m in ((32, 32), (32, 96)):
    P0 = np.linalg.qr(rng.standard_normal((m, n)))[0].T       # P0 P0^T = I_n
    for d in (1.0, 2.0, 6.5):
        theta = d * math.sqrt(m)
        vals = [np.sum(P0 * polar(theta * P0 + rng.standard_normal((n, m)))) / n for _ in range(400)]
        phi = float(np.mean(vals))
        lo = 1 - 2 * m / theta ** 2
        fails += report(f"Prop 12 {n}x{m} d={d}", lo - 0.005 <= phi <= 1, f"phi {phi:.5f} lower {lo:.5f}")

# (11.1) rank-one strong correction at fixed N (32x32): phi = 1 - (N - 1) s^2 / theta^2 + o(theta^-2)
n = 32
print("  (11.1) rank one 32x32: theta, 1 - phi (MC), (N-1)/theta^2, ratio")
ratios = []
for theta in (40.0, 80.0, 160.0):
    vals = np.array([polar((lambda x: (x.__setitem__((0, 0), x[0, 0] + theta), x)[1])(rng.standard_normal((n, n))))[0, 0]
                     for _ in range(3000)])
    gap, se = 1 - vals.mean(), vals.std(ddof=1) / math.sqrt(len(vals))
    ratios.append(gap / ((n - 1) / theta ** 2))
    print(f"    {theta:6.0f} {gap:.6f} +- {se:.6f} {(n - 1) / theta ** 2:.6f} {ratios[-1]:.4f}")
fails += report("(11.1) leading coefficient", abs(ratios[-1] - 1) < 0.05, f"ratios {np.round(ratios, 4)}")


# Prop 23: E Y(1)^2 closed form, its optimum (15.5), exponent (15.6), and (15.4) as an identity
def loss(lam, x, a, q, y0):
    return y0 ** 2 * math.exp(-2 * a * lam) + x * lam * q / (2 * a) * (1 - math.exp(-2 * a * lam))


def eta_star(x, a_f, q_f, y0):
    a, q = a_f(x), q_f(x)
    C = 4 * a * a * y0 * y0 / (x * q)
    z = brentq(lambda z: math.exp(z) + z - 1 - C, 1e-12, 200)
    return x * z / (2 * a), z, C


def eta_numeric(x, a_f, q_f, y0):
    a, q = a_f(x), q_f(x)
    res = minimize_scalar(lambda ll: loss(math.exp(ll), x, a, q, y0), bounds=(-20, 20), method="bounded",
                          options={"xatol": 1e-12})
    return x * math.exp(res.x)


cases = {"a~sqrt x, q const": (lambda x: 3 * math.sqrt(x), lambda x: 1.0, 0.5, 0.0),
         "a const, q~1/x": (lambda x: 2.0, lambda x: 0.3 / x, 0.0, -1.0),
         "a const, q const": (lambda x: 2.0, lambda x: 1.0, 0.0, 0.0),
         "a~x^0.3, q~x^0.2": (lambda x: 2 * x ** 0.3, lambda x: x ** 0.2, 0.3, 0.2)}
for name, (a_f, q_f, Aexp, Qexp) in cases.items():
    for x in (1e-1, 1e-3):
        e, z, C = eta_star(x, a_f, q_f, 1.0)
        en = eta_numeric(x, a_f, q_f, 1.0)
        dl = 1e-4
        slope = (math.log(eta_star(x * math.exp(dl), a_f, q_f, 1.0)[0]) - math.log(eta_star(x * math.exp(-dl), a_f, q_f, 1.0)[0])) / (2 * dl)
        form = 1 - Aexp + C / (z * (math.exp(z) + 1)) * (2 * Aexp - 1 - Qexp)
        # (15.4) by finite differences of J(lambda, x) at lambda* = eta*/x
        lam = e / x
        Jf = lambda l, xx: loss(l, xx, a_f(xx), q_f(xx), 1.0)
        hl, hx = 1e-4 * lam, 1e-4 * x
        Jll = (Jf(lam + hl, x) - 2 * Jf(lam, x) + Jf(lam - hl, x)) / hl ** 2
        Jlx = (Jf(lam + hl, x + hx) - Jf(lam + hl, x - hx) - Jf(lam - hl, x + hx) + Jf(lam - hl, x - hx)) / (4 * hl * hx)
        form154 = 1 - x * Jlx / (lam * Jll)
        fails += report(f"Prop 23 [{name}] x={x:g}", abs(e / en - 1) < 1e-6 and abs(slope - form) < 1e-5
                        and abs(form154 - slope) < 1e-3,
                        f"eta* {e:.6g} (num {en:.6g}); exponent FD {slope:.5f} (15.6) {form:.5f} (15.4) {form154:.5f}")
x_small = [1e-2, 1e-4, 1e-8]
ratio = [eta_star(x, lambda x: 2.0, lambda x: 1.0, 1.0)[0] / (x / 4 * math.log(1 / x)) for x in x_small]
fails += report("Prop 23: a, q const => eta* ~ x log(1/x) / (2a)", ratio[0] > ratio[1] > ratio[2] > 1 and ratio[-1] < 1.2,
                f"ratios {np.round(ratio, 3)} (log-slow convergence, z = log C - log log C + ...)")

# Prop 21: sign step A_x(w) = erf(C sqrt(x) w): ratio of fields at x1, x2 not constant in w
from scipy.special import erf
w = np.array([1e-4, 0.1, 1.0, 10.0])
rat = erf(2 * math.sqrt(0.1) * w) / erf(2 * math.sqrt(0.025) * w)
fails += report("Prop 21 sign counterexample", abs(rat[0] - 2) < 1e-4 and abs(rat[-1] - 1) < 1e-4, f"{np.round(rat, 4)}")
print(f"\nFAILS {fails}")
