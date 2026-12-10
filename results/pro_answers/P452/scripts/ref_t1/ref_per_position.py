"""Referee check of Prop 2.2 (V=2, positions u,u',u'' labels (1,2,2), K_uu'=K_uu''=1/2, K_u'u''=1/4, readout-only).
Independent of the author's code: (1) Gaussian identity E[Y_w sign(a.Y)] by Monte Carlo vs closed form;
(2) limit recursion, second-order coefficient of S_u at theta_2 by Richardson in t (sign: -1/pi, SGD: -3/16);
(3) one-hot realisation (contexts A,A,B), zero-init readout, embedding + tanh hidden layer (odd, bias-free):
S_u(theta_1) -> 0 and rho -> 0. Seeds fixed."""
import numpy as np

rng = np.random.default_rng(1)
K = np.array([[1, .5, .5], [.5, 1, .25], [.5, .25, 1]])
lab = np.array([0, 1, 1])
L = np.linalg.cholesky(K)
Y = rng.standard_normal((4_000_000, 3)) @ L.T
a = np.array([-.5, .5, .5])
mc = (Y * np.sign(Y @ a)[:, None]).mean(0)
cf = np.sqrt(2 / np.pi) * K @ a / np.sqrt(a @ K @ a)
print("E[Y_w sign(aY)] MC", np.round(mc, 4), " closed form", np.round(cf, 4), " (K a) =", K @ a, " aKa =", a @ K @ a)


def chi_of(z):
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p[np.arange(3), lab] -= 1
    return p


def S_limit(t, steps, opt):
    z = np.zeros((3, 2))
    for _ in range(steps):
        ch = chi_of(z)
        dz = np.zeros_like(z)
        for v in range(2):
            col = ch[:, v]
            if opt == "sign":
                dz[:, v] = -t * np.sqrt(2 / np.pi) * K @ col / np.sqrt(col @ K @ col)
            else:
                dz[:, v] = -t * K @ col
        z = z + dz
    return (chi_of(z) * z).sum(1), z


for opt, target in [("sign", -1 / np.pi), ("sgd", -3 / 16)]:
    S1, z1 = S_limit(0.3, 1, opt)
    r = {t: S_limit(t, 2, opt)[0][0] / t ** 2 for t in (0.02, 0.01, 0.005)}
    rich = 2 * r[0.005] - r[0.01]
    print(f"{opt}: S(theta_1) at t=0.3 = {np.round(S1, 6)}, z_u,1 = {np.round(z1[0], 12)};"
          f" S_u(theta_2)/t^2: {[round(x, 6) for x in r.values()]}, Richardson {rich:.6f}, target {target:.6f}")
    # first-order coefficients c_w = d/dt S_w(theta_1) at 0
    h = 1e-5
    print("   c_w (numerical d/dt S_w at theta_1):", np.round(S_limit(h, 1, opt)[0] / h, 5))
print("   predicted c (sign): 0, -0.5*sqrt(3/pi) = %.5f; (sgd): 0, -0.375" % (-0.5 * np.sqrt(3 / np.pi)))


def onehot_run(n, t, seed, opt="sign"):
    """contexts (A, A, B), labels (1, 2, 2); y = RMSNorm(tanh(W e)), e = embedding row (iid N(0,1)), W frozen."""
    r = np.random.default_rng(seed)
    E = r.standard_normal((2, n))
    W = r.standard_normal((n, n)) / np.sqrt(n)
    x = np.tanh(E @ W.T)
    y_ctx = x / np.sqrt((x ** 2).mean(1, keepdims=True))
    y = y_ctx[[0, 0, 1]]
    R = np.zeros((2, n))
    z = y @ R.T / n
    ch = chi_of(z)
    G = ch.T @ y
    R = R - t * (np.sign(G) if opt == "sign" else G)
    z = y @ R.T / n
    ch = chi_of(z)
    S = (ch * z).sum(1)
    dyrms = np.sqrt(((ch @ R) ** 2).mean(1))
    return S, S / dyrms, np.abs(G[:, :]).max(axis=1)


for n in (1000, 4000, 16000):
    out = [onehot_run(n, 0.5, s) for s in range(3)]
    print(f"one-hot n={n}: sqrt(n) S_u(th1) {[round(np.sqrt(n) * o[0][0], 3) for o in out]},"
          f" rho_u {[round(o[1][0], 4) for o in out]}, rho_u'' {[round(o[1][2], 4) for o in out]},"
          f" max|G row from A-context| check (rows of G are chi_u''*y_B): {[np.round(o[2], 3) for o in out][0]}")
