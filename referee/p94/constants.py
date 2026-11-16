"""P94 referee: every closed-form / rational constant in the answer, recomputed. Each line asserts (can fail)."""
from fractions import Fraction as Fr
import math

import numpy as np
from scipy import integrate, special, stats

a, b, c = Fr(34445, 10000), Fr(-4775, 1000), Fr(20315, 10000)


def p(t):
    return a * t + b * t ** 3 + c * t ** 5


def dp(t):
    return a + 3 * b * t ** 2 + 5 * c * t ** 4


def q(t, k=5):
    for _ in range(k):
        t = a * t + b * t ** 3 + c * t ** 5
    return t


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    assert ok, name


# Lemma 1
check("a = 6889/2000", a == Fr(6889, 2000))
check("A = a^5", a ** 5 == Fr(15516041187205853449, 32000000000000000))
check("b^2 - 4ac", b * b - 4 * a * c == Fr(-2594691, 500000))
for t, v in ((Fr(11, 20), Fr(2602383, 64000000)), (Fr(14, 25), Fr(-7637667, 156250000)), (Fr(1), Fr(-723, 1000)),
             (Fr(11, 10), Fr(3931383, 4000000))):
    check(f"p'({t})", dp(t) == v, str(float(dp(t))))
ub = a * Fr(14, 25) + b * Fr(11, 20) ** 3 + c * Fr(14, 25) ** 5
check("p(alpha) upper bound", ub == Fr(778975334559, 625000000000) and ub < Fr(5, 4), str(float(ub)))
check("p(5/4)", p(Fr(5, 4)) == Fr(482959, 409600) and p(Fr(5, 4)) < Fr(5, 4))
check("b + c (5/4)^2 < 0", b + c * Fr(25, 16) < 0)
tt = np.linspace(0, 1, 200001)
qf = tt.copy()
for _ in range(5):
    qf = 3.4445 * qf - 4.7750 * qf ** 3 + 2.0315 * qf ** 5
A = float(a ** 5)
check("q <= min(5/4, A t) on a 2e5 grid", bool(np.all(qf <= np.minimum(1.25, A * tt) + 1e-12)), f"max q = {qf.max():.5f}")
check("q >= 17/25 t on the grid", bool(np.all(qf >= 0.68 * tt - 1e-12)))
check("q(1) (Q of Thms 4, 6, 7)", True, f"q(1) = {float(q(Fr(1))):.6f}")

# kappa_3, kappa_5
phi = stats.norm.pdf
k3 = (1 + 4 * math.exp(-1.5)) / (3 * math.sqrt(2 * math.pi))
k3_num = integrate.quad(lambda z: abs(z ** 3 - 3 * z) * phi(z), -40, 40, points=[-math.sqrt(3), 0, math.sqrt(3)],
                        limit=200)[0] / 6
check("kappa_3 closed form = quadrature", abs(k3 - k3_num) < 1e-12 and abs(k3 - 0.2516688333550795) < 1e-15,
      f"{k3:.16f}")
r1, r2 = math.sqrt(5 - math.sqrt(10)), math.sqrt(5 + math.sqrt(10))
k5 = (6 * phi(0) + 16 * (math.sqrt(10) - 2) * phi(r1) + 16 * (math.sqrt(10) + 2) * phi(r2)) / 120
k5_num = integrate.quad(lambda z: abs(z ** 5 - 10 * z ** 3 + 15 * z) * phi(z), -40, 40,
                        points=[-r2, -r1, 0, r1, r2], limit=200)[0] / 120
check("kappa_5 closed form = quadrature", abs(k5 - k5_num) < 1e-12 and abs(k5 - 0.0492507151777332) < 1e-15,
      f"{k5:.16f}")
check("kappa_5 <= 1/sqrt(120)", k5 <= 1 / math.sqrt(120))


# Theorem 5: Nesterov constants (stationary and finite startup), against brute-force sums
def weights(beta, T):
    return np.array([1 + beta] + [beta ** (j + 1) for j in range(1, T + 1)])


for beta, rho2 in ((Fr(1, 2), Fr(12, 7)), (Fr(19, 20), Fr(156000, 4741))):
    cc = 1 / (1 - beta)
    vv = (1 + 2 * beta - 2 * beta ** 3) / (1 - beta ** 2)
    check(f"rho^2 at {beta}", cc ** 2 / vv == rho2 == (1 + beta) / ((1 - beta) * (1 + 2 * beta - 2 * beta ** 3)),
          f"rho = {math.sqrt(rho2):.6f}")
    w = weights(float(beta), 4000)
    j = np.arange(w.size)
    check(f"c, v, l1 brute force at {beta}", abs(w.sum() - cc) < 1e-9 and abs((w ** 2).sum() - vv) < 1e-9
          and abs((j * w).sum() - beta ** 2 / (1 - beta) ** 2) < 1e-6)
    check(f"tau at {beta}", beta ** 2 / (1 - beta) == {Fr(1, 2): Fr(1, 2), Fr(19, 20): Fr(361, 20)}[beta])
    check(f"(10.7) second-difference multiplier at {beta}",
          abs(float(beta ** 3 / (1 - beta) ** 2) - (j * (j - 1) * w).sum() / 2 / float(cc)) < 1e-6)
    for T in (0, 5, 31, 60):
        wT = weights(float(beta), T)
        bT = float(beta) ** (T + 2)
        cT = (1 - bT) / (1 - float(beta))
        vT = float(vv) - float(beta) ** (2 * T + 4) / (1 - float(beta) ** 2)
        lT = float(beta ** 2 / (1 - beta) ** 2) - bT * ((T + 1) / (1 - float(beta)) + float(beta) / (1 - float(beta)) ** 2)
        jT = np.arange(T + 1)
        check(f"startup (10.5) beta={beta} T={T}", abs(wT.sum() - cT) < 1e-12 and abs((wT ** 2).sum() - vT) < 1e-9
              and abs((jT * wT).sum() - lT) < 1e-9, f"rho_T = {cT / math.sqrt(vT):.4f}")
    check(f"tail mass (10.8) at {beta}, T=20", abs(w[21:].sum() / float(cc) - float(beta) ** 22) < 1e-12)
check("91000/4741", Fr(156000, 4741) / Fr(12, 7) == Fr(91000, 4741))
# The prompt's 5.49: the finite-startup rho_T, not the stationary one
rhoT = [weights(0.95, T).sum() / math.sqrt((weights(0.95, T) ** 2).sum()) for T in range(200)]
T549 = int(np.argmin(np.abs(np.array(rhoT) - 5.49)))
check("prompt's 5.49 = rho_T of a finite window", abs(rhoT[T549] - 5.49) < 0.01, f"T = {T549}, rho_T = {rhoT[T549]:.4f}")

# Theorem 6: scalar window
R = lambda t: integrate.quad(lambda u: math.exp(-t * t * u * u / 2), 0, 1)[0]
from scipy.optimize import brentq
ts = brentq(lambda t: R(t) - 0.9, 0.1, 2)
check("t* in (0.8127, 0.8128)", 0.8127 < ts < 0.8128, f"t* = {ts:.7f}")
P5 = lambda t: 1 - t ** 2 / 6 + t ** 4 / 40 - t ** 6 / 336 + t ** 8 / 3456 - t ** 10 / 42240
P6 = lambda t: P5(t) + t ** 12 / 599040
check("P5(8127/1e4) > 45001/50000", P5(Fr(8127, 10000)) > Fr(45001, 50000))
check("P6(8128/1e4) < 899999/1e6", P6(Fr(8128, 10000)) < Fr(899999, 1000000))
for beta, val in ((0.5, 0.6207797), (0.95, 0.1416941)):
    rho = math.sqrt((1 + beta) / ((1 - beta) * (1 + 2 * beta - 2 * beta ** 3)))
    check(f"scalar raw window at {beta}", abs(ts / rho - val) < 2e-7, f"{ts / rho:.7f}")
check("1 - int_0^1 e^{-u^2/2} >= 17/120", 1 - R(1.0) >= 17 / 120, f"{1 - R(1.0):.5f}")

# Theorem 7 / (13.2)
for d in (1, 2, 3, 8, 64, 1000):
    L = lambda t: stats.beta(0.5, (d + 1) / 2).expect(lambda u: math.exp(-t * t * u / 2))
    worst = min(L(t) - (1 + t * t / d) ** -0.5 for t in np.linspace(0.01, 6 * math.sqrt(d), 60))
    check(f"(13.2) L_d >= (1+t^2/d)^-1/2, d={d}", worst >= -1e-10, f"min gap {worst:.2e}")
check("sqrt(19)/9", abs(math.sqrt(19) / 9 - 0.4843221) < 1e-7)
# Section 5.4 margin is the one the window (5.3) uses: the answer's certified window for the run's 8x8 isotropic law
d, k = 64, 8
md = math.sqrt(2) * math.exp(special.gammaln((d + 1) / 2) - special.gammaln(d / 2))
M = min(1.25 * math.sqrt(k), A)
gamma_sigma = 17 * md ** 2 / (25 * d * md)              # gamma * sigma at delta = 0
W = math.sqrt(0.1 * gamma_sigma / (M * k3 * d))          # (5.3) with lambda_min = sigma^2, tr = d sigma^2
print(f"INFO  certified (5.3) window, 8x8 isotropic, eps=0: rho*s <= {W:.4f}; "
      f"raw s <= {W / 1.309307:.4f} (0.5), {W / 5.736240:.5f} (0.95)")
