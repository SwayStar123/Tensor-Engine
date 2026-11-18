import numpy as np
NC, K = 32, 5
ang = np.exp(2j * np.pi * np.arange(NC) / NC)


def taylor_fn(T, mask):
    def taylor(X):
        rg = np.where(mask, X, -np.inf).max(-1) - np.where(mask, X, np.inf).min(-1)
        rad = 1.0 / np.maximum(rg, 1e-2)
        th = rad[..., None] * ang
        m4 = mask[None, :, :, None]
        Z = np.where(m4, th[:, :, None, :] * X[..., None], 0)
        Z = Z - np.where(m4, Z.real, -np.inf).max(2, keepdims=True)
        P = np.where(m4, np.exp(Z), 0)
        P = P / P.sum(2, keepdims=True)
        return np.array([((P * ang ** (-k)).mean(-1) / rad[..., None] ** k).real for k in range(K + 1)])
    return taylor
