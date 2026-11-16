"""The known 2x2 counterexample Sigma_delta = (1/2) vec(I) vec(I)^T + delta I: pathwise J along the four directions
(finite differences of the shipped map with common noise), in rms units, at kappa = (1 + delta) / delta."""
import math
import numpy as np
from p102_cubic import phi

rng = np.random.default_rng(0)
dirs = {"I/sqrt2": np.eye(2) / math.sqrt(2), "diag(1,-1)": np.diag([1., -1]) / math.sqrt(2),
        "offsym": np.array([[0, 1], [1, 0.]]) / math.sqrt(2), "antisym": np.array([[0, 1], [-1, 0.]]) / math.sqrt(2)}
for kappa in (100, 1000, 10000):
    d = 1 / (kappa - 1)
    vI = np.eye(2).reshape(-1)
    cov = 0.5 * np.outer(vI, vI) + d * np.eye(4)
    g = (rng.standard_normal((2_000_000, 4)) @ np.linalg.cholesky(cov).T).reshape(-1, 2, 2)
    r = np.linalg.norm(g, axis=(1, 2))
    out = []
    for k, v in dirs.items():
        h = 1e-6 * r[:, None, None]
        x = ((phi(g + h * v) - phi(g - h * v)) * v).sum((1, 2)) / (2e-6 * r)
        rms = math.sqrt(np.trace(cov))
        out.append(f"{k} {x.mean() * rms:+.4f}+-{x.std() / math.sqrt(len(x)) * rms:.4f}")
    print("kappa", kappa, "; ".join(out), flush=True)
