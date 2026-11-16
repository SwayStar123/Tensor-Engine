"""A separable (two-sided Kronecker) counterexample at a size the engine meets. P91's family (12) with kappa = 0.0376
(arms of total variance 1, bulk of total 1/kappa ~ 26.6), whose d -> infinity limit j_inf = E[X Psi(X)]/kappa is -0.15
(the most negative over kappa >= 0.01). j_00 by pathwise Monte Carlo of the executed map at finite d.
Since Phi is bi-orthogonally equivariant, this is also Sigma = A (x) C with diagonal A, C: condition numbers
kappa*d (rows) and kappa*d (columns)."""
import sys
import numpy as np
from ns import phi
from check_p91 import corner_fd

kap = 0.0376
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 912)
for d in map(int, sys.argv[1].split(",")):
    N = int(sys.argv[2])
    a = np.r_[kap, np.full(d, 1 / d)]
    c = np.r_[1.0, np.full(d, 1 / (kap * d))]
    sd = np.sqrt(np.outer(a, c))
    vals = []
    for _ in range(N // 4):
        vals.extend(corner_fd(rng.standard_normal((4, d + 1, d + 1)) * sd))
    v = np.array(vals)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    print(f"separable d={d} ({d+1}x{d+1}), kappa={kap}: j_00 = {m:+.4f} +- {se:.4f} (N={len(v)}); "
          f"sqrt(S) j_00 = {m * np.sqrt(kap + 2 + 1 / kap):+.3f}; row/col condition number {a.max()/a.min():.3g}", flush=True)
