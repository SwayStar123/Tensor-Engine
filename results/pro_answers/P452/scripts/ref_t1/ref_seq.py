"""Referee check of Thm 1.1(a) in the regime sqrt(n) t_n = c: sqrt(n) S_1 => N(-c D, sigma^2 (V-1)/V).
Model: B*T = 1, h = U xi (U n x d iid N(0,1), sign-trained, lr t), x = tanh(h), y = RMSNorm(x),
z = R y / n, R (V x n) iid N(0,1), sign-trained, lr t. D_n = finite-n first-order pairing (per seed).
Independent implementation (not the author's model.py). Seeds 0..N-1."""
import numpy as np

V, lab, d = 5, 0, 3
xi = np.array([0.6, -0.48, 0.64])
xi /= np.linalg.norm(xi)
chir = np.full(V, 1 / V)
chir[lab] -= 1


def fwd(U, R):
    h = U @ xi
    x = np.tanh(h)
    r = np.sqrt((x ** 2).mean())
    y = x / r
    z = R @ y / U.shape[0]
    p = np.exp(z - z.max())
    p /= p.sum()
    chi = p - np.eye(V)[lab]
    return h, x, r, y, z, chi


def grads(U, R):
    n = U.shape[0]
    h, x, r, y, z, chi = fwd(U, R)
    gR = np.outer(chi, y) / n
    dy = R.T @ chi / n
    dx = (dy - y * (y @ dy) / n) / r
    dh = dx * (1 - np.tanh(h) ** 2)
    gU = np.outer(dh, xi)
    return gU, gR, chi @ z


def one(n, c, seed):
    rg = np.random.default_rng(seed)
    U = rg.standard_normal((n, d))
    R = rg.standard_normal((V, n))
    gU, gR, S0 = grads(U, R)
    Dn = np.abs(gU).sum() + np.abs(gR).sum()  # lr_U = lr_R = t (mu-P sign: entries move O(t))
    t = c / np.sqrt(n)
    U1, R1 = U - t * np.sign(gU), R - t * np.sign(gR)
    _, _, S1 = grads(U1, R1)
    return np.sqrt(n) * S1, Dn, np.sqrt(n) * S0


for n, N in [(4000, 600), (16000, 300)]:
    for c in (0.0, 1.0, 3.0):
        res = np.array([one(n, c, s) for s in range(N)])
        D = res[:, 1].mean()
        print(f"n={n:6d} c={c:.1f}: mean sqrt(n)S_1 = {res[:,0].mean(): .4f} (pred -cD = {-c*D: .4f}, se {res[:,0].std()/np.sqrt(N):.3f}),"
              f" std = {res[:,0].std():.4f} (pred {np.sqrt((V-1)/V):.4f}), mean D_n = {D:.4f}")
