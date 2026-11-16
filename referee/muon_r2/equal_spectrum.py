"""P116's equal-spectrum claim, corrected: the prompt's Sigma_delta = (1/2) vec(I) vec(I)^T + delta I is positive
(bad2x2.py); the refereed counterexample's dominant plane is the traceless symmetric matrices (P82 referee). Pair:
bad = traceless-symmetric plane, good = row-one plane span{E11, E12} (P116 3.5's positive family), both
(1/2)(a a^T + b b^T) + delta I, spectrum {1/2+delta, 1/2+delta, delta, delta}. Least eigenvalue of sym J (Stein) in rms
units, 4 replicates."""
import math
import numpy as np
from p116_checks import stein_J

rng = np.random.default_rng(4)
planes = {"traceless symmetric (bad)": (np.diag([1., -1]), np.array([[0, 1], [1, 0.]])),
          "row one (good)": (np.array([[1, 0], [0, 0.]]) * math.sqrt(2), np.array([[0, 1], [0, 0.]]) * math.sqrt(2))}
for kappa in (1000,):
    delta = 0.5 / (kappa - 1)
    for name, (a, b) in planes.items():
        a, b = a.reshape(-1) / math.sqrt(2), b.reshape(-1) / math.sqrt(2)
        cov = 0.5 * (np.outer(a, a) + np.outer(b, b)) + delta * np.eye(4)
        ev = np.array([np.linalg.eigvalsh(stein_J(cov, (2, 2), 2_000_000, rng)) for _ in range(4)]) * math.sqrt(np.trace(cov))
        print(f"kappa={kappa} {name}: cov eigenvalues {np.round(np.linalg.eigvalsh(cov), 6)}; sym J*rms eigenvalues "
              f"{np.round(ev.mean(0), 3)} +- {np.round(ev.std(0, ddof=1) / 2, 3)}", flush=True)
