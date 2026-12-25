"""F200-S24 repro 3: P_eff <= uses per step T is not a property of the sign law. The engine's own exact Gaussian law
(`effective_positions.gaussian`) exceeds T where the cotangents cancel the inputs' shared direction (inputs positively
correlated across uses, e.g. a shared mean; cotangents summing to zero across them, e.g. behind a batch statistic)."""
import math

import numpy as np

from tensor_engine.effective_positions import from_kernels, gaussian

T, rho = 2, 0.99
gram = np.array([[1.0, rho], [rho, 1.0]])               # two uses, inputs correlated 0.99
gamma = np.array([[1.0, -1.0], [-1.0, 1.0]])            # cotangents d_1 = -d_2
p = gaussian(gram, gamma)
print(f"gaussian: P_eff = {p.value:.4g} at T = {T} uses; bounded={p.bounded}; expected tr S / lambda_min = "
      f"{2 / (1 - rho):.4g}")
print(f"meeting fan-in pi P_eff / 2 - 1 = {math.pi * p.value / 2 - 1:.4g}; the hard-count crossover's 'upper bound' "
      f"at P_eff = T: {math.pi * T / 2 - 1:.4g}")
k = from_kernels(gram, np.array([[1.0], [-1.0]]))
print(f"from_kernels: P_eff = {k.value:.4g}, certified={k.certified}")
