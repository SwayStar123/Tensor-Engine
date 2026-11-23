"""Q_eff = P^J V_eff is not a theorem: all targets equal, S = I, Lambda = I gives Q_eff -> P V / c. MC check of the full law too."""
import math
import numpy as np
from t2_mc import terms, mc, C
rng = np.random.default_rng(3)
V, P = 64, 48
S = np.eye(P); lam = np.ones(V)
E = np.full((V, P), 1/V); E[0, :] -= 1.0
Ta, Tb, Tc, Td = terms(S, lam, E, None, 400000, rng)
Pj, Ve, Qe = C*Ta/Tb, C*Ta/Tc, C*Ta/Td
print(f"same target everywhere: P^J {Pj:.2f} V_eff {Ve:.2f} Q_eff {Qe:.0f}; P^J V_eff {Pj*Ve:.0f}; P V / c {P*V/C:.0f}")
for m, n in ((64, 64), (256, 256)):
    got, se = mc(S, lam, E, None, m, n, 200, rng)
    law = m*n*Ta + m*n*(n-1)*Tb + m*(m-1)*n*Tc + m*(m-1)*n*(n-1)*Td
    prod = m*n*Ta*(1 + C*(n-1)/Pj + C*(m-1)/Ve + C*(m-1)*(n-1)/(Pj*Ve))
    print(f"m=n={m}: MC {got/(m*n*Ta):.3f} ± {se/(m*n*Ta):.3f} | 4-term law {law/(m*n*Ta):.3f} | with Q = P^J V_eff {prod/(m*n*Ta):.3f}")
