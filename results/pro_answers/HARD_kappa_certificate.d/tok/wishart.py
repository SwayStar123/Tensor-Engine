"""Closed forms behind tok.md sections 1 and 2 (exact rationals / mpmath; one small Monte Carlo check of the inverse
Wishart mean). Nothing here is fitted. Usage: python wishart.py"""
from fractions import Fraction as Fr
import math
import numpy as np

K, P, V = 50304, 32, 64
RULE = (Fr(1, 3), Fr(-2), Fr(8, 3))          # weights on w = V/2, V, 2V

# --- 1. coincidence probability at B = 1 -------------------------------------------------------------------------
# d = distinct ids among P uniform draws over K: P(d) by the occupancy recursion; P(no shared id) = E[(1 - d/K)^P].
dist = {0: Fr(1)}
for _ in range(P):
    new = {}
    for d, p in dist.items():
        new[d] = new.get(d, 0) + p * Fr(d, K)
        new[d + 1] = new.get(d + 1, 0) + p * Fr(K - d, K)
    dist = new
none = sum(p * Fr(K - d, K) ** P for d, p in dist.items())
Pc = 1 - none
print(f"P_c = P(step row and held-out row share an id) = {float(Pc):.6f}  (first order P^2/K = {P * P / K:.6f})")
print(f"E[distinct step ids] = {float(sum(d * p for d, p in dist.items())):.4f}; "
      f"P(step row has a repeated id) = {float(1 - dist[P]):.5f}")
# exactly one coincident (held position, step position) pair, given the event (first order): pairs ~ Poisson(P^2/K)
lam = P * P / K
print(f"P(two or more coincident pairs | event) ~ {1 - lam * math.exp(-lam) / (1 - math.exp(-lam)):.4f}")
for R in (12, 55, 132, 284):
    print(f"R = {R:4d}: P(no replica on the event) = {float(none) ** R:.4f}, expected on-event replicas {R * float(Pc):.2f}")
for miss in (0.05, 0.0054):
    print(f"smallest R with P(no event) < {miss}: {math.ceil(math.log(miss) / math.log(float(none)))}")
p = float(Pc)
print(f"kurtosis of the event indicator: {(1 - 6 * p * (1 - p)) / (p * (1 - p)) + 3:.2f}; a replica law "
      f"(1 - P_c) delta_0 + P_c L has kurtosis >= (1 - P_c)/P_c - 2 = ... about 1/P_c = {1 / p:.1f} for a tight L")
for cv in (0.02, 0.05):
    print(f"relative se {cv:g} on a mean: plain R >= (1 - P_c + cv_e^2) / (P_c cv^2) = {(1 - p) / (p * cv * cv):.3g} "
          f"+ {1 / (p * cv * cv):.3g} cv_e^2; stratified R_e >= cv_e^2 / cv^2 = {1 / (cv * cv):.3g} cv_e^2")

# --- 2. conditioning dimensions and the toy Wishart corrections ----------------------------------------------------
def rule_error(a: Fr, f=lambda x: 1 / (1 - x)) -> float:
    """Exact (1/3, -2, 8/3) combination of F(w) = f(a / w) at w = V/2, V, 2V, minus F(inf) = f(0)."""
    return float(sum(c * f(a / Fr(w)) for c, w in zip(RULE, (V // 2, V, 2 * V))) - f(Fr(0)))

def m_lower(a: Fr, v: int = V) -> float:
    """sup over w >= v/2 of w^3 |F(w) - 1 - a/w - a^2/w^2| for F = 1/(1 - a/w): a^3 / (1 - 2a/v)."""
    return float(a ** 3 / (1 - 2 * a / v)) if 2 * a < v else math.inf

rows = [
    # (label, particles per unit w (m), columns p)
    ("gate / q-head side 4w: Z-dot regression basis of W^T (64 forward leaves)", 4, 64),
    ("gate / q-head side 4w: transposed conditioning basis (32 live seeds)", 4, 32),
    ("KDA gate side 4w (b_proj, blocks 1-2): 3 series orders x 64 forward leaves", 4, 192),
    ("attention kv inner 64w (wk, wv out): 64 forward leaves", 64, 64),
    ("stream / q inner 256w: forward basis at init (64)", 256, 64),
    ("stream 256w: tangent (JVP) Z-dot regression, 64 controls + 32 transposed leaves", 256, 96),
    ("stream 256w: forward basis, JVP design (64 + 64 tangent columns)", 256, 128),
    ("stream 256w: forward basis, stencil design, non-pilot (64 + 4 x 64)", 256, 320),
    ("stream 256w: forward basis, stencil design, pilot replica (64 + 6 x 64)", 256, 448),
    ("MLP hidden 704w (w2 in; w1, w3 out): 64 + 4 x 64", 704, 320),
    ("KDA series orders: stream 256w, 3 x 64 at init + 4 x 3 x 64", 256, 960),
]
print("\nside | p | p/n at w = 32, 64, 128 | E-inverse factor n/(n-p-1) at the rungs | rule error on it | "
      "min M (w^-3 units, centre 1) | 5 M / V^3")
for label, m, pcols in rows:
    a = Fr(pcols + 1, m)
    fill = [pcols / (m * w) for w in (32, 64, 128)]
    inv = [m * w / (m * w - pcols - 1) for w in (32, 64, 128)]
    M = m_lower(a)
    print(f"{label}\n    p = {pcols}: p/n = {fill[0]:.4f}, {fill[1]:.4f}, {fill[2]:.4f}; n/(n-p-1) = {inv[0]:.5f}, {inv[1]:.5f}, "
          f"{inv[2]:.5f}; rule error {rule_error(a):+.3e}; pole at w = {float(a):.3f}; M >= {M:.4g}; "
          f"5M/V^3 = {5 * M / V ** 3:.3e}")
# the chi^-1 square-root factor (Stiefel-type c_n) and (n/(n-p-1))^2 for a product of two such factors (b-like)
a = Fr(65, 4)
print(f"\ngate side, squared factor (n/(n-p-1))^2 (a second moment of a regression coefficient): rule error "
      f"{rule_error(a, lambda x: 1 / (1 - x) ** 2):+.4f}")
print(f"gate side, exact E tr-inverse second-order factor n^2/((n-p)(n-p-3)) (variance of an inverse-Wishart entry scale): "
      f"{float(sum(c * Fr(4 * w) ** 2 / ((4 * w - 64) * (4 * w - 67)) for c, w in zip(RULE, (32, 64, 128))) - 1):+.4f}")
# which V the toy needs: residual <= 4.33% (exact rule) and M <= 0.0433 V^3 / 5 (the M-route)
budget = 0.0433
for label, m, pcols in rows[:3]:
    a = Fr(pcols + 1, m)
    v_exact = next(v for v in range(2 * math.ceil(2 * a), 4096, 2) if abs(float(
        sum(c / (1 - a / Fr(w)) for c, w in zip(RULE, (Fr(v, 2), Fr(v), Fr(2 * v)))) - 1)) <= budget)
    v_m = next(v for v in range(2 * math.ceil(2 * a) + 2, 4096, 2) if m_lower(a, v) <= budget * v ** 3 / 5)
    print(f"{label}: smallest even V with exact rule error <= 4.33%: {v_exact}; with a^3/(1-2a/V) <= 0.0433 V^3/5: {v_m}")
# P411-sol's toy (q = 96, n = 4w) reproduced
print(f"P411-sol toy q = 96, n = 4w: rule error {rule_error(Fr(97, 4)):+.5f} (sol: 0.44618)")

# --- Monte Carlo check of E[(G^T G / n)^-1] = n/(n-p-1) I at the gate dimensions (a check, not a constant) -------------
rng = np.random.default_rng(0)
for n, pcols in ((128, 64), (256, 64), (128, 32)):
    acc, reps = 0.0, 4000
    for _ in range(reps):
        g = rng.standard_normal((n, pcols))
        acc += np.trace(np.linalg.inv(g.T @ g / n)) / pcols
    print(f"MC n = {n}, p = {pcols}: mean diag of inverse Gram {acc / reps:.4f} vs n/(n-p-1) = {n / (n - pcols - 1):.4f}")

# --- 3. psi's kink against a nondegenerate Gaussian: integer powers; against a particle average: half-integer ------
# H(m) = E[d sign(g + m z)], (d, g, z) centred unit Gaussians with correlations r_dg, r_dz, r_gz:
#      = sqrt(2/pi) (r_dg + m r_dz) / sqrt(1 + 2 m r_gz + m^2), analytic for |m| < 1. With m = tau xi / sqrt(n):
x, wts = np.polynomial.hermite_e.hermegauss(80)
wts = wts / wts.sum()
r_dg, r_dz, r_gz, tau = 0.4, 0.3, 0.5, 1.0
def mean_h(n):
    m = tau * x / math.sqrt(n)
    return float((wts * math.sqrt(2 / math.pi) * (r_dg + m * r_dz) / np.sqrt(1 + 2 * m * r_gz + m * m)).sum())
h_inf = math.sqrt(2 / math.pi) * r_dg
vals = {n: mean_h(n) - h_inf for n in (64, 128, 256, 512, 1024)}
print("\nsingle-particle kink, population average m ~ N(0, 1/n) inside psi's argument: n (E H - H_inf):",
      ", ".join(f"{n}: {n * v:+.5f}" for n, v in vals.items()), "(constant: a 1/n series)")
# P411's case: psi_eps(Z / sqrt(w)) squared, eps fixed: E = 1/(eps^2 w) - 2 E|Z|^3 / (eps^3 w^1.5) + ...
eps = 1.0
def kink(w):
    z = x / math.sqrt(w)
    return float((wts * (z / (np.abs(z) + eps)) ** 2).sum())
xs = (2 ** 14, 2 ** 16, 2 ** 18)
x2, w2 = np.polynomial.hermite_e.hermegauss(200)
w2 = w2 / w2.sum()
def kink(w):
    z = x2 / math.sqrt(w)
    return float((w2 * (z / (np.abs(z) + eps)) ** 2).sum())
print("psi of a particle average (P411): w^1.5 (1/(eps^2 w) - E psi^2):",
      ", ".join(f"{w}: {w ** 1.5 * (1 / (eps * eps * w) - kink(w)):.4f}" for w in xs),
      f"(limit 2 E|Z|^3 = {2 * 2 * math.sqrt(2 / math.pi):.4f})")

# --- 4. the delta mixers' output RMSNorm at position 0 (tok.md section 4): chi_eps(x) = x / sqrt(x^2 + eps) -----------
# closed forms: int chi' = 2, int chi'^2 = (3 pi / 8) eps^-1/2, int chi'^4 = (63 pi / 256) eps^-3/2 (checked by quadrature)
from scipy import integrate
eps = 1e-6
for k, closed in ((1, 2.0), (2, 3 * math.pi / 8 * eps ** -0.5), (4, 63 * math.pi / 256 * eps ** -1.5)):
    val = 2 * integrate.quad(lambda y: (1 / (y * y + 1) ** 1.5) ** k, 0, math.inf)[0] * eps ** ((1 - k) / 2)
    print(f"int (chi_eps')^{k} dx = {val:.6g} (closed form {closed:.6g})")
sd = 1e-3 / 0.052                       # forward_hybrid R7: sqrt(eps) / sd(x) = 0.052 (numerical there)
p0 = 1 / (math.sqrt(2 * math.pi) * sd)  # Gaussian model of x's density at 0
m1, m2, m4 = 2 * p0, 3 * math.pi / 8 * eps ** -0.5 * p0, 63 * math.pi / 256 * eps ** -1.5 * p0
print(f"Gaussian model of x (sd {sd:.4f}): E chi' = {m1:.1f}, E chi'^2 = {m2:.3g}, E chi'^4 = {m4:.3g}; "
      f"per-head CV^2 of chi' = {m2 / m1 ** 2 - 1:.1f}, of chi'^2 = {m4 / m2 ** 2 - 1:.1f}; "
      f"relative sd of the 4w-head mean of chi'^2 at w = 32, 64, 128: "
      + ", ".join(f"{math.sqrt((m4 / m2 ** 2 - 1) / (4 * w)):.2f}" for w in (32, 64, 128)))
