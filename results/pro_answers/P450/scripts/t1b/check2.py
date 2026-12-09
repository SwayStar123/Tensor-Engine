# Prop 1.4(c) finite-width check: T_n against its limit law F(zeta), zeta ~ N(0, C) independent.
import numpy as np
from scipy import stats
rng = np.random.default_rng(1)
rho = 0.9
C = np.array([[1, rho], [rho, 1.]])
L = np.linalg.cholesky(C)
Z = rng.multivariate_normal([0, 0], C, 200000)
F = -np.sqrt(2/np.pi) * (Z @ C)[:, 0] / np.sqrt(np.einsum('ij,jk,ik->i', Z, C, Z))
edge = np.sqrt(2/np.pi)
for n in [1000, 4000, 16000]:
    T, P = [], []
    for _ in range(1500):
        X = rng.standard_normal((n, 2)) @ L.T
        R = rng.standard_normal(n)
        z = X.T @ R / np.sqrt(n)
        T.append(-np.sign(X @ z) @ X[:, 0] / n)
        P.append(-np.sqrt(2/np.pi) * (C @ z)[0] / np.sqrt(z @ C @ z))
    T, P = np.array(T), np.array(P)
    print(n, "KS(T_n, F(zeta)) p=%.3f  mean|T-F(z_n)|=%.4f  mean(T-F(z_n))=%.1e  frac |T|>edge %.3f" %
          (stats.ks_2samp(T, F).pvalue, np.abs(T - P).mean(), (T - P).mean(), (np.abs(T) > edge).mean()))
print("frac of limit law within 0.01 of the edge:", (np.abs(F) > edge - 0.01).mean())
