"""Q3 formulas: relu arc-cosine kernel (unit variances) and the centred trivariate orthant probability."""
import numpy as np
from scipy import stats, integrate
for r in (-0.7, 0.2, 0.9):
    f = lambda z: (lambda y: np.maximum(z, 0) * integrate.quad(lambda w: max(r * z + np.sqrt(1 - r * r) * w, 0)
                   * stats.norm.pdf(w), -10, 10, points=[-r * z / np.sqrt(1 - r * r)])[0])(None) * stats.norm.pdf(z)
    num = integrate.quad(f, 0, 10)[0]
    form = (np.sqrt(1 - r * r) + (np.pi - np.arccos(r)) * r) / (2 * np.pi)
    print(f'rho={r}: E[relu X relu Y] quad={num:.8f} formula={form:.8f}')
C = np.array([[1, .3, -.5], [.3, 1, .4], [-.5, .4, 1]])
p = stats.multivariate_normal(np.zeros(3), C).cdf(np.zeros(3))      # P(all < 0) = P(all > 0)
form = 1 / 8 + (np.arcsin(.3) + np.arcsin(-.5) + np.arcsin(.4)) / (4 * np.pi)
print(f'orthant 3D: scipy={p:.6f} formula={form:.6f}')
