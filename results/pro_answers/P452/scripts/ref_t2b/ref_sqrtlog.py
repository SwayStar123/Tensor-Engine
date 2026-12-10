"""Against T2b Prop 4.7(c)'s 'Only sublinear self-terms do this': a system with exponents in {0, 1} whose unit-Euler
(and ODE) onset sits strictly inside the window [n^s, n^s log n], s = sigma* = 1:
x1 += n^-2, x2 += x1 x2, x(0) = (1/n, 1/n), eps0 = 1/2. Prediction T ~ n sqrt(2 ln n). Also the pair LP value."""
import math
from fractions import Fraction as F

# pair LP by hand: rows (A-I)delta + e >= sigma: row1 forcing: -d1 + 2; row2 x1x2: d1; delta <= d = (1,1)
print("sigma* = max_{d1<=1} min(2 - d1, d1) =", max(min(2 - F(k, 100), F(k, 100)) for k in range(101)))
for n in [10**3, 10**4, 10**5, 10**6]:
    x1, x2, k = 1.0 / n, 1.0 / n, 0
    while max(x1, x2) < .5:
        x1, x2 = x1 + n**-2.0, x2 * (1 + x1)
        k += 1
    print(f"n={n}: T_E={k}, T_E/(n sqrt(2 ln n))={k / (n * math.sqrt(2 * math.log(n))):.4f}, "
          f"T_E/n={k / n:.3f}, T_E/(n ln n)={k / (n * math.log(n)):.4f}")
