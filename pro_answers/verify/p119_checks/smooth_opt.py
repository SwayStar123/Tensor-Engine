"""P119 (6.2): adversarial Nelder-Mead search for sup ||R^-1/2 D^j R[H..] R^-1/2||_F / (2 j!/c0^j ||H||_F^j) over C, eps
and diagonal H (diagonal directions stress the normaliser terms). Prints j, T, sup found (bound holds iff <= 1)."""
import math
import numpy as np
import torch
from scipy.optimize import minimize

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(5)


def Rmap(C, eps):
    d = torch.sqrt(torch.diagonal(C) + eps)
    return C / d[:, None] / d[None, :]


def dR(C, H, eps, j):
    g = lambda t: Rmap(C + t * H, eps)
    for _ in range(j):
        g = (lambda gg: (lambda t: torch.func.jvp(gg, (t,), (torch.ones(()),))[1]))(g)
    return g(torch.zeros(())).numpy()


def whit(S, X):
    w, V = np.linalg.eigh(S)
    Si = V @ np.diag(w ** -0.5) @ V.T
    return np.linalg.norm(Si @ X @ Si)


for j in (1, 2, 3):
    for T in (2, 3, 5):
        def neg(p):
            Lm = np.zeros((T, T))
            Lm[np.tril_indices(T)] = p[:T * (T + 1) // 2]
            C = Lm @ Lm.T + 1e-6 * np.eye(T)
            eps = math.exp(min(max(p[-1 - T], -30), 5))
            H = np.diag(p[-T:])
            c0 = np.linalg.eigvalsh(C).min()
            if c0 <= 1e-8:
                return 0
            R = Rmap(torch.tensor(C), eps).numpy()
            return -whit(R, dR(torch.tensor(C), torch.tensor(H), eps, j)) / (2 * math.factorial(j) / c0 ** j
                                                                             * np.linalg.norm(H) ** j)
        best = 0
        for _ in range(6):
            p0 = np.concatenate([rng.standard_normal(T * (T + 1) // 2), [rng.uniform(-6, 0)], rng.standard_normal(T)])
            res = minimize(neg, p0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-10})
            best = max(best, -res.fun)
        print(j, T, best, flush=True)
