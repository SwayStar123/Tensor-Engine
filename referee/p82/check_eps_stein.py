"""Cross-check of check_eps_scan.py's damped negativity with the Stein (score) estimator, independent of the pathwise
one: Sigma_delta at kappa = 25 and 1000, eps0 = 0.5 (eps = eps0 sqrt(tr Sigma)); j_+ = <H0, J H0>."""
import numpy as np
from ns import stein_j

rng = np.random.default_rng(13)
s2 = np.sqrt(2)
Bm = np.stack([h.ravel() for h in (np.eye(2) / s2, np.diag([1, -1]) / s2, np.array([[0, 1], [1, 0]]) / s2,
                                   np.array([[0, 1], [-1, 0]]) / s2)])
for kappa in (25, 1000):
    d = 1 / kappa
    Sh = Bm.T * np.array([np.sqrt(d), 1, 1, np.sqrt(d)])
    S = np.trace(Sh @ Sh.T)
    J, se = stein_j(Sh, (2, 2), 4_000_000, eps=0.5 * np.sqrt(S), rng=rng)
    jp = Bm[0] @ J @ Bm[0] * np.sqrt(S)
    sej = np.sqrt(Bm[0] ** 2 @ se ** 2 @ Bm[0] ** 2) * np.sqrt(S)
    print(f"kappa={kappa}, eps0=0.5: Stein j_+*rms = {jp:+.3f} (+- ~{sej:.3f}); least eig {np.linalg.eigvalsh(J)[0] * np.sqrt(S):+.3f}")
