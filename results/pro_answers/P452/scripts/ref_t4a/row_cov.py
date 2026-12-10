"""Referee: theory covariances of IF(f1) with row statistics mean(v tanh h1), mean(v^2), mean(h1^2) for T4a §6's model,
by quadrature (reuses if_quad.py's grids). mean(h1^2) = |W x1|^2/n has IF (e1^2 - 1) + (x1^2 - 1)."""
import numpy as np
from if_quad import rows, Psi, F, J, TH0, ETA, e1, e2, v, wt

XPART = {0.5: 0.1116, 0.0: 0.1082}  # Cov(IF, x1^2) from if_quad.out (x-part of IF incl. k1)
for eps in [0.5, 0.0]:
    f1, Jv = F(TH0, eps), J(eps)
    h1, h2, rho = rows(e1, e2, v, TH0)
    A = v * np.tanh(h1 - ETA * Psi(rho, eps)) - f1 + Jv[3] * v * np.tanh(h1) + Jv[4] * v * np.tanh(h2)
    c1 = wt @ (A * v * np.tanh(h1))
    c2 = wt @ (A * (v ** 2 - 1))
    c3 = wt @ (A * (e1 ** 2 - 1)) + XPART[eps]
    print(f"eps={eps}: Cov(IF, v tanh h1)={c1:+.4f}  Cov(IF, v^2)={c2:+.4f}  Cov(IF, h1^2-stat)={c3:+.4f}")
