import numpy as np
rng = np.random.default_rng(2)
P = 2
kap_ref = rng.standard_normal((400000, P))
def Phi(B):
    a = kap_ref @ B.T                      # rows a = B kappa
    h = np.sqrt(2/np.pi) * a / np.linalg.norm(a, axis=1, keepdims=True)   # E_x[sign(<a,x>) x], Gamma = I
    return -(h.T @ kap_ref) / len(kap_ref)   # [t, s'] = -E[h_t kappa_s']
for n in [500, 1000, 2000, 4000]:
    errs = []
    for _ in range(20):
        X = rng.standard_normal((n, P)); K = rng.standard_normal((n, P))
        # data-dependent CLT-scale matrix, rows summing to zero like a softmax score gradient
        M = (K.T @ K - n*np.eye(P))/np.sqrt(n) + (X.T @ X - n*np.eye(P))/np.sqrt(n) + np.outer(X[:, 0], K[:, 1]).sum()/np.sqrt(n)*np.ones((P,P))
        xi = M - M.mean(axis=1, keepdims=True)
        A = K @ xi.T                       # a_i = xi kappa_i
        S = np.sign(A @ X.T)               # sign(<a_i, x_j>)
        H = S @ X / n                      # H_n(a_i) [i, t]
        dS = -(H.T @ K) / n                # [t, s']
        errs.append(np.abs(dS - Phi(xi)).max())
    print(n, "max |dS - Phi(xi_n)| over 20 reps: %.4f  mean %.4f" % (max(errs), np.mean(errs)))
