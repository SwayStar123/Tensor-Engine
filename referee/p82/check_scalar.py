"""P82 scalar claims: Lemma 1 (q >= c0 t), Lemma 4 (|q'| <= (43/10)^5, p maps [0,M] into itself), the q'(1) < 0
iterates and p' roots (sec 3.3), (9.3) |q' - a^5| <= D0 t^2, and the exact-integer inequalities of Theorems 7 and 12."""
from fractions import Fraction as F
import numpy as np
from ns import A, B, C, C0, Q0, T0, p, q, dq

t = np.linspace(0, 1, 2_000_001)
qt = q(t)
lem1 = (qt - C0 * t).min()
print(f"Lemma 1: min_[0,1] q(t) - c0 t = {lem1:.4g} at t = {t[(qt - C0 * t).argmin()]:.4g}")
assert lem1 >= 0
band = qt[t >= T0]
print(f"band on [1/500,1]: [{band.min():.4f}, {band.max():.4f}] vs [0.68, 1.21]")
assert band.min() >= C0 and band.max() <= Q0
dqt = dq(t)
print(f"max |q'| on [0,1] = {abs(dqt).max():.2f} vs L_q = {4.3 ** 5:.2f}; q'(0) = {dqt[0]:.2f}, q'(1) = {dqt[-1]:.3f}")
assert abs(dqt).max() <= 4.3 ** 5 and dqt[-1] < 0
M = 1.21
x = np.linspace(0, M, 1_000_001)
print(f"p([0,M]) = [{p(x).min():.4f}, {p(x).max():.4f}], max|p'| = {abs(A + 3 * B * x**2 + 5 * C * x**4).max():.4f}")
assert p(x).min() >= 0 and p(x).max() <= M and abs(A + 3 * B * x**2 + 5 * C * x**4).max() < 4.3
it = [1.0]
for _ in range(4):
    it.append(p(it[-1]))
print("iterates of 1:", [round(v, 4) for v in it])
lo = [1, 0.701, 1.11, 0.71, 1.06]
hi = [1, 0.701, 1.12, 0.74, 1.11]
assert all(l - 1e-9 <= v <= h + 1e-9 for v, l, h in zip(it, lo, hi))
roots = np.sort(np.sqrt(np.roots([5 * C, 3 * B, A]).real))
print("positive roots of p':", roots)
assert 0.554 < roots[0] < 0.555 and 1.050 < roots[1] < 1.051
# (9.3)
a5 = A ** 5
D0 = 3 * abs(B) * sum(5 ** (4 - j) * A ** (3 * j) for j in range(5))
tt = t[1:]
ratio = (abs(dq(tt) - a5) / tt ** 2).max()
print(f"A = a^5 = {a5:.3f} (>484), D0 = {D0:.4g} (<4.61e7); max |q'-A|/t^2 = {ratio:.4g} (tightness {ratio / D0:.2e})")
assert a5 > 484 and D0 < 46_100_000 and ratio <= D0
# Theorem 12 integer step and Theorem 7 integer step
assert 484 * 310 ** 4 - 46_100_000 * 311 ** 2 == 11_003_540_000
assert 3375 * 2017397 ** 2 - 4096 * 1830125 ** 2 == 16912578680375
assert F(306, 3025) ** 2 * 10 == F(187272, 1830125)
print(f"Thm 7 margin: 187272/1830125 = {187272 / 1830125:.5f} vs (16/15)^1.5-1 = {(16 / 15) ** 1.5 - 1:.5f}")
# Lemma 4 rational pieces
assert F(6889, 2000) - 9 * F(-191, 40) ** 2 / (20 * F(4063, 2000)) == F(-6525559, 4063000)
pM = F(6889, 2000) * F(121, 100) + F(-191, 40) * F(121, 100) ** 3 + F(4063, 2000) * F(121, 100) ** 5
assert pM == F(19556580653863, 20000000000000) and pM < 1
print("scalar checks: all passed")
