"""Engine `polar_susceptibility` vs the answer's mu_1(c) = 2F1(-1/2, 1/2; 2; c) (chi_P = mu_1 / (s sqrt M)), and vs
Monte Carlo E||G||_* / (N M); NS5 `susceptibility` vs Monte Carlo of chi_Q (Prop 3)."""
import math

import numpy as np

from common import engine, mu1, ns5, report

om, Orth = engine()
QUINTIC = next(o for o in Orth if o is not Orth.EXACT_POLAR)
rng = np.random.default_rng(6)
fails = 0
for n, m in ((32, 32), (32, 96), (64, 640), (256, 256)):
    c = n / m
    chi = om.polar_susceptibility(n, m, 1.0)
    form = mu1(c) / math.sqrt(m)
    mc = np.mean([np.linalg.svd(rng.standard_normal((n, m)), compute_uv=False).sum() for _ in range(400)]) / (n * m)
    fails += report(f"chi_P {n}x{m}: engine == mu1(c)/sqrt(M)", abs(chi / form - 1) < 1e-12,
                    f"engine {chi:.8f} formula {form:.8f} MC {mc:.6f}")
    if n <= 64:
        spec = om.Spectrum(np.zeros(n), n, m, 1.0)
        chiq = om.susceptibility(spec, QUINTIC)
        vals = []
        for _ in range(1500):
            z = rng.standard_normal((n, m))
            vals.append(np.sum(ns5(z) * z) / (n * m))
        vals = np.array(vals)
        z = (vals.mean() - chiq) / (vals.std(ddof=1) / math.sqrt(len(vals)))
        print(f"  chi_Q {n}x{m}: engine {chiq:.6f} MC {vals.mean():.6f} +- {vals.std(ddof=1) / math.sqrt(len(vals)):.6f}"
              f" (z {z:+.1f}; engine's O(1/N) equivalent, not exact)")
print(f"\nFAILS {fails}")
