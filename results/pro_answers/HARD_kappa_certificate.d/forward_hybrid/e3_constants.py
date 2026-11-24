"""E3: closed-form / high-precision constants quoted in the report: derivative sups of SiLU, sigmoid and the uncapped
bounded_decay on the real line (dense grid, refined), the decay cap's kink and its Gaussian mass, the eps-zone moments
of chi_eps(x) = x / sqrt(x^2 + eps), and the score-route constants j! sqrt(g_j)."""
import math
import warnings
import numpy as np
import sympy as sp
from scipy import stats

warnings.simplefilter("ignore")     # exp overflow far in the tails: those grid points are nan, skipped
x = sp.symbols("x", real=True)
sig = 1 / (1 + sp.exp(-x))
for name, f in (("silu", x * sig), ("sigmoid", sig), ("bounded_decay", sp.exp(-5 * sig)),
                ("bounded_decay(x-4)", sp.exp(-5 * sig.subs(x, x - 4)))):
    grid = np.linspace(-30, 30, 600001)
    sups = []
    for j in range(1, 13):
        f = sp.diff(f, x)
        sups.append(float(np.nanmax(np.abs(sp.lambdify(x, f, "numpy")(grid)))))
    print(f"sup |{name}^(j)|, j = 1..12: " + " ".join(f"{s:.4g}" for s in sups))
kink = math.log(-math.log1p(-2.0 ** -24) / 5 / (1 + math.log1p(-2.0 ** -24) / 5))
print(f"decay cap kink at logit {kink:.4f}; with bias -4 and a unit-variance logit: mass {stats.norm.sf(-kink - 4):.3e}"
      f" (log10 {stats.norm.logsf(-kink - 4) / math.log(10):.2f})")
a0 = math.exp(-5 / (1 + math.exp(4)))
print(f"alpha0 = exp(-5 sigmoid(-4)) = {a0:.6f}; 1/(1-alpha0^2) = {1/(1-a0*a0):.3f}")
# chi_eps^{(j)}(x) = eps^(-j/2) h_j(x / sqrt(eps)), h(y) = y / sqrt(1 + y^2): int |h^{(j)}| dy and sup |h^{(j)}|
y = sp.symbols("y", real=True)
h = y / sp.sqrt(1 + y * y)
grid = np.linspace(-200, 200, 4000001)
for j in range(1, 7):
    h = sp.diff(h, y)
    vals = np.abs(sp.lambdify(y, h, "numpy")(grid))
    print(f"h^({j}): sup {vals.max():.4g}  L1 {np.trapezoid(vals, grid):.4g}")
# score route: g_j = [u^j] prod_i (1 - u a_i^2)^(-R/2); for a rank-2 direction H = e_s e_t^T + e_t e_s^T at Sigma = I
# the whitened A has eigenvalues +-1: prod = (1 - u)^(-R)
R = 258 * 64
for j in (1, 2, 3, 4, 6):
    gj = math.comb(R + j - 1, j)
    print(f"score route, R = {R}: j = {j}: j! sqrt(g_j) = {math.factorial(j) * math.sqrt(gj):.4g}")
