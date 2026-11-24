"""Referee1 C5: exact-rational / high-precision checks of abstract.md A5/A6, B2 and the crossover statement."""
from fractions import Fraction as Fr
import mpmath as mp
mp.mp.dps = 40
V = 64
h = Fr(1, V)
tau = [2 * h, h, h / 2]                       # widths V/2, V, 2V
a = [Fr(1, 3), Fr(-2), Fr(8, 3)]
assert sum(a) == 1 and sum(x * t for x, t in zip(a, tau)) == 0 and sum(x * t * t for x, t in zip(a, tau)) == 0
# A5: F = C/(1 - t/R): T - F(0) vs C prod tau/(R - tau)
def T(F):
    return sum(x * F(t) for x, t in zip(a, tau))
for wpole in (Fr(97, 4), Fr(16), Fr(40), Fr(100)):         # pole at width w: R = 1/w
    R = 1 / wpole
    F = lambda t: 1 / (1 - t / R)
    exact = T(F) - 1
    x = h / R
    formula = x ** 3 / ((1 - 2 * x) * (1 - x) * (1 - x / 2))
    prod = 1
    for t in tau:
        prod *= t / (R - t)
    print(f"A5 pole w={float(wpole)}: x={float(x):.6f} exact T-F(0)={float(exact):.10f} formula={float(formula):.10f} "
          f"prod={float(prod):.10f} equal={exact == formula == prod}")
# A5 as an upper bound over the class |c_m| <= C R^-m (m >= 3): random sign/magnitude series, high precision
import random
random.seed(1)
R = mp.mpf(1) / mp.mpf('24.25')
bound = mp.mpf(1) * mp.fprod([mp.mpf(t.numerator) / t.denominator / (R - mp.mpf(t.numerator) / t.denominator) for t in tau])
worst = 0
for trial in range(2000):
    c = [mp.mpf(random.uniform(-1, 1)) * R ** -m for m in range(3, 400)]
    val = sum(mp.mpf(float(x)) * sum(cm * (mp.mpf(t.numerator) / t.denominator) ** (m + 3) for m, cm in enumerate(c))
              for x, t in zip(a, tau))
    worst = max(worst, abs(val) / bound)
print(f"A5 random class members (|c_m| <= R^-m, m>=3, 2000 draws): max |T - F(0)| / bound = {float(worst):.6f} (must be <= 1)")
# A6 disc: Blaschke K*B with zeros at tau: |F(0)| = K prod tau/R; check B real-rational at 0 equals prod
Rd = Fr(1, 20)
B0 = 1
for t in tau:
    B0 *= (0 - t / Rd)                         # phi(t) = t/R on the disc; B(0) = prod(-phi(tau_i))
print(f"A6 disc R=1/20: |B(0)| = {float(abs(B0)):.10f}, prod tau/R = {float((tau[0]*tau[1]*tau[2])/Rd**3):.10f}")
# B2: multiplier (2 L/(9V))/(1 - 7L/(6V)) |D0|; equality for cubics with F''' opposite to F''(0)
def D0(F):
    xm1, x0, x1 = (F(t) for t in tau)
    return (xm1 - x0) - 2 * (x0 - x1)
for L in (Fr(1), Fr(10), Fr(40), Fr(54)):
    c2, c3 = Fr(1), -L * 2 / 6                 # F'' (0) = 2, F''' = 6 c3 = -2 L: Lambda_0 = L
    F = lambda t: 5 + 3 * t + c2 * t * t + c3 * t ** 3
    lhs = abs(T(F) - 5) / abs(D0(F))
    mult = (2 * L / (9 * V)) / (1 - 7 * L / (6 * V))
    print(f"B2 cubic Lambda0={float(L)}: |T-L|/|D0| = {float(lhs):.12f} multiplier = {float(mult):.12f} equal={lhs == mult}")
# B2 near-extremal non-polynomial: F'' = 2 - 2 L s + eps sin -> stays below; and a random admissible F'' check
mp.mp.dps = 30
import math
def check(Fpp_fun, L):
    # F(t) = int_0^t (t - s) F''(s) ds (F(0) = F'(0) = 0)
    F = lambda t: mp.quad(lambda s: (t - s) * Fpp_fun(s), [0, t])
    ts = [mp.mpf(t.numerator) / t.denominator for t in tau]
    vals = [F(t) for t in ts]
    Tv = sum(mp.mpf(float(x)) * v for x, v in zip(a, vals))
    d0 = (vals[0] - vals[1]) - 2 * (vals[1] - vals[2])
    mult = (2 * L / (9 * V)) / (1 - 7 * L / (6 * V))
    return float(abs(Tv) / abs(d0)), float(mult)
for L in (10, 40):
    # F''' = -2 L (1 - 0.01 cos(...)) <= 2 L in modulus: just inside the class
    fpp = lambda s, L=L: 2 - 2 * L * (s - mp.mpf('0.01') * mp.sin(s * V) / V)
    r, m = check(fpp, L)
    print(f"B2 near-extremal (F''' = -2L(1 - 0.01 cos(V s))), Lambda0 <= {L*1.01}: ratio {r:.8f} vs multiplier at Lambda0={L*1.01}: "
          f"{(2*L*1.01/(9*V))/(1-7*L*1.01/(6*V)):.8f} (<=: {r <= (2*L*1.01/(9*V))/(1-7*L*1.01/(6*V))})")
    fpp2 = lambda s, L=L: 2 + 2 * L * s          # same-sign: far from extremal
    r2, _ = check(fpp2, L)
    print(f"B2 same-sign cubic Lambda0={L}: ratio {r2:.8f} (bound {m:.8f})")
# Crossover: Q1 bound M2/(4V^2) vs T bound M3/(6V^3)
for M2, M3 in ((1, 95), (1, 96), (1, 97)):
    q1, t3 = Fr(M2, 4 * V * V), Fr(M3, 6 * V ** 3)
    print(f"crossover M3/M2={M3}: Q1 bound {float(q1):.3e} T bound {float(t3):.3e} -> Q1 better: {q1 < t3}, tie: {q1 == t3}")
