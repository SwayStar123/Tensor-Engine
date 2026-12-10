"""Referee: Ex 3.4. T_n = P_n sign(a + theta_n), a = leaky(z) (slope 1/2 on z<0), theta_n = P_n v.
Prediction: sqrt(n) T_n => G + 2 phi(0)(zeta + zeta^+), G, zeta iid N(0,1). Compare mean, var, third cumulant."""
import numpy as np
from scipy import stats
rng = np.random.default_rng(31337)
p0 = stats.norm.pdf(0)
G, Z = rng.standard_normal(4_000_000), rng.standard_normal(4_000_000)
L = G + 2 * p0 * (Z + np.maximum(Z, 0))
print(f"limit law: mean {L.mean():.4f} var {L.var():.4f} k3 {stats.kstat(L, 3):.4f}")
for n, reps in [(2000, 20000), (20000, 4000)]:
    out = np.empty(reps)
    for r in range(reps):
        z, v = rng.standard_normal(n), rng.standard_normal(n)
        a = np.where(z > 0, z, z / 2)
        out[r] = np.sqrt(n) * np.mean(np.sign(a + v.mean()))
    print(f"n={n}: mean {out.mean():.4f} (se {out.std()/np.sqrt(reps):.4f}) var {out.var():.4f} k3 {stats.kstat(out, 3):.4f}")
