"""Gate factor E[s(Zs)s(Zt)] (var c, corr rho): Mehler series vs independent 2-D quadrature; KDA decay constant."""
import math, json, sys
import numpy as np
from scipy import integrate, special
sys.path.insert(0, ".")
import hybrid_ld as H
sig = lambda x: special.expit(x)
for v in ("gdn", "kda"):
    for i, blk in enumerate(H.law(v)["blocks"][:3]):
        c = blk["g_proj"]
        coef, tot = H.mehler(lambda x: sig(math.sqrt(c) * x))
        even = coef[2::2].max()
        def direct(rho):
            # E over (X, Y) = (X, rho X + sqrt(1-rho^2) W): nested Gauss-Hermite with 400 nodes each
            x, w = np.polynomial.hermite_e.hermegauss(150); w = w / math.sqrt(2 * math.pi)
            X, Wn = np.meshgrid(x, x, indexing="ij")
            Y = rho * X + math.sqrt(max(1 - rho * rho, 0)) * Wn
            return float((w[:, None] * w[None] * sig(math.sqrt(c) * X) * sig(math.sqrt(c) * Y)).sum())
        errs = [abs(np.polyval(coef[::-1], r) - direct(r)) for r in (-0.9, -0.3, 0.0, 0.2, 0.6, 0.95, 1.0)]
        print(f"{v} block {i}: c_g={c:.4f} b0^2={coef[0]:.15f} max even b_k^2 (k>=2)={even:.1e} tail={tot-coef.sum():.1e} "
              f"max|series-2D quad| over rho={max(errs):.1e}; E gate={integrate.quad(lambda z: sig(math.sqrt(c)*z)*math.exp(-z*z/2)/math.sqrt(2*math.pi), -40, 40)[0]:.15f}")
print("KDA decay exp(-5 sigmoid(-4)) =", math.exp(-5 * sig(-4.0)))
