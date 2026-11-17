"""P122 §8: the n^-1/2 sign-descent counterexample (8.1)/(8.2), when it applies (an atom of the limiting pair
correlation at |rho| = 1) and when it does not (a bounded density of rho near 1 gives 1/n), and (8.5)."""
import math
import numpy as np
from scipy import integrate
from common import check, summary

rng = np.random.default_rng(81)
for n in (1, 4, 16, 100, 10_000):
    N = 20_000_000
    X, Y = rng.standard_normal((2, N))
    s = np.sign(X + Y / math.sqrt(n)) * np.sign(X - Y / math.sqrt(n))
    exact = 1 - 4 / math.pi * math.atan(n ** -0.5)
    zz = (s.mean() - exact) / (s.std() / math.sqrt(N))
    rem = exact - (1 - 4 / (math.pi * math.sqrt(n)))
    check(f"(8.1) n = {n}: E sign(X + Y/sqrt n) sign(X - Y/sqrt n) = 1 - (4/pi) atan(n^-1/2); (8.2) |rho_n| <= 4/(3 pi n^3/2)",
          abs(zz) < 4 and abs(rem) <= 4 / (3 * math.pi * n ** 1.5), f"MC {s.mean():.5f} vs {exact:.5f} (z {zz:.1f}); "
          f"sqrt(n)(1 - E) = {math.sqrt(n) * (1 - exact):.4f} -> 4/pi = {4 / math.pi:.4f}; rho_n {rem:.2e}")
# the same perturbation (Sigma_n = Sigma + (1/n)[[1,-1],[-1,1]]) averaged over a limiting rho with bounded density
# on [0.3, 1): E sign sign = (2/pi) arcsin(rho_n), rho_n = (rho - 1/n)/(1 + 1/n). Atom at rho = 1: n^-1/2; density: 1/n.
def pair(rho, n):
    return 2 / math.pi * np.arcsin((rho - 1 / n) / (1 + 1 / n))


out = []
for n in (1e2, 1e3, 1e4, 1e5, 1e6):
    dens = integrate.quad(lambda r: pair(r, n) - pair(r, np.inf), 0.3, 1, limit=400, points=[1 - 10 / n])[0] / 0.7
    atom = pair(1.0, n) - 1
    out.append((n, n * dens, math.sqrt(n) * atom))
print("   n, n x (density-averaged change), sqrt(n) x (atom change): " +
      "; ".join(f"{n:.0e}: {a:+.4f}, {b:+.4f}" for n, a, b in out))
check("refinement: with a bounded density of the limiting correlation near 1 the change is O(1/n) (n x change converges)",
      abs(out[-1][1] - out[-2][1]) < 0.02 * abs(out[-1][1]) and abs(out[-1][1]) < 10, f"{out[-2][1]:.4f} -> {out[-1][1]:.4f}")
check("control: an atom at rho = 1 gives the n^-1/2 term (sqrt(n) x change -> -4/pi)", abs(out[-1][2] + 4 / math.pi) < 1e-2,
      f"{out[-1][2]:.4f}")
# (8.5): distributional psi_e''' paired with a Gaussian: E psi'''(g) = -int psi phi'''
for e in (0.1, 1.0):
    phi = lambda g: math.exp(-g * g / 2) / math.sqrt(2 * math.pi)
    phi3 = lambda g: -(g ** 3 - 3 * g) * phi(g)
    lhs = -integrate.quad(lambda g: g / (abs(g) + e) * phi3(g), -40, 40, points=[0], limit=400)[0]
    smooth = 2 * integrate.quad(lambda g: 6 * e / (e + g) ** 4 * phi(g), 0, 40, limit=400)[0]
    rhs = smooth - 4 / e ** 2 * phi(0)
    check(f"(8.5) e = {e}: psi_e''' = 6e/(e+|g|)^4 - (4/e^2) delta(g) as a distribution (Gaussian test)", abs(lhs - rhs) < 1e-7 * max(1, abs(lhs)),
          f"{lhs:.8f} vs {rhs:.8f}; without the delta {smooth:.4f}")
summary()
