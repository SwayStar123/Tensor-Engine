"""Item 4 remark: x' = sqrt(x) (ODE: T -> 2 sqrt(eps0)) vs unit Euler x_{k+1} = x_k + sqrt(x_k): T = log2 ln n + O(1).
x_0 = n^-2, eps0 = 1/2.  Uses mpmath so that x_0 = 10^-400 is representable."""
import mpmath as mp

mp.mp.dps = 30
for L in [10, 100, 1000, 10 ** 4, 10 ** 6]:  # n = 10^L
    x, k = mp.mpf(10) ** (-2 * L), 0
    while x < 0.5:
        x += mp.sqrt(x)
        k += 1
    lnn = L * mp.log(10)
    print(f"n=1e{L}: Euler T={k}  T - log2(ln n)={float(k - mp.log(lnn, 2)):.3f}   ODE T={float(2 * (mp.sqrt(0.5) - mp.mpf(10) ** (-L))):.6f}")

# Interior of the window without sublinear terms: x1 += n^-2, x2 += x1 x2, x(0) = (1/n, 1/n), sigma* = 1.
# ODE exactly: x2 = n^-1 exp(t/n + t^2/(2n^2)), T = n(sqrt(1 + 2 ln(eps0 n)) - 1).
import math
for L in [3, 4, 5, 6]:
    n = 10 ** L
    x1, x2, k = 1 / n, 1 / n, 0
    while max(x1, x2) < 0.5:
        x1, x2 = x1 + n ** -2, x2 + x1 * x2
        k += 1
    TO = n * (math.sqrt(1 + 2 * math.log(0.5 * n)) - 1)
    print(f"n=1e{L}: Euler T={k}  ODE T={TO:.1f}  T_E/T_ODE={k / TO:.4f}  T_E/(n ln n)={k / (n * math.log(n)):.4f}")
