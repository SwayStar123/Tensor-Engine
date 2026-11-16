"""Sign of j_+ on the Theorem 9 family Sigma_delta over (delta, eps0), eps = eps0 sqrt(tr Sigma): is positivity
monotone in the damping, and how small a condition number 1/delta goes negative at some eps0? Pathwise estimator."""
import numpy as np
from ns import phi

rng = np.random.default_rng(7)
s2 = np.sqrt(2)
Hs = [np.eye(2) / s2, np.diag([1, -1]) / s2, np.array([[0, 1], [1, 0]]) / s2, np.array([[0, 1], [-1, 0]]) / s2]
Bm = np.stack([h.ravel() for h in Hs])
N = 200_000
for delta in (1e-3, 1e-2, 3e-2, 1 / 25, 1 / 20, 1e-1, 3e-1):
    Sh = Bm.T * np.array([np.sqrt(delta), 1, 1, np.sqrt(delta)])
    S = np.trace(Sh @ Sh.T)
    g = (rng.standard_normal((N, 4)) @ Sh.T).reshape(N, 2, 2)
    hh = 1e-6 * np.linalg.norm(g, axis=(1, 2))[:, None, None]
    out = []
    for eps0 in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5):
        e = eps0 * np.sqrt(S)
        fd = ((phi(g + hh * Hs[0], e) - phi(g - hh * Hs[0], e)) * Hs[0]).sum((1, 2)) / (2 * hh[:, 0, 0]) * np.sqrt(S)
        out.append(f"{eps0}:{fd.mean():+.3f}({fd.std() / np.sqrt(N):.3f})")
    print(f"kappa={1 / delta:g}: " + " ".join(out), flush=True)
