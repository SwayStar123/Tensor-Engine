"""P77b §2 (the old §8.1) checks. The transfer bounds (18)-(21) and the contractions (22)-(23) are inequalities and
identities valid for every joint law of (init, data), so they are tested exactly on finite laws (full enumeration over
seeds, held example and a B = 2 batch), then attacked by optimisation over the law. (26)-(29) are tested on a real
two-layer tanh network by Monte Carlo over the init."""
import itertools

import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(1)


def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def hess(p):
    return np.diag(p) - np.outer(p, p)


class FiniteLaw:
    """S equally likely seeds, N inputs with weights w and class laws pi; per seed a Jacobian J[s, x] (K x P) and
    logits F[s, x]; a deterministic kernel k (N x N). Batch B = 2, held example independent."""

    def __init__(self, z, S, N, K, P):
        sizes = [S * N * K * P, S * N * K, N * N, N, N * K]
        parts = np.split(z, np.cumsum(sizes)[:-1])
        self.J = parts[0].reshape(S, N, K, P)
        self.F = parts[1].reshape(S, N, K)
        k = parts[2].reshape(N, N)
        self.k = (k + k.T) / 2
        self.w = softmax(parts[3])
        self.pi = softmax(parts[4].reshape(N, K))
        self.S, self.N, self.K = S, N, K

    def quantities(self):
        S, N, K = self.S, self.N, self.K
        u = np.ones(K) / K
        cK = 1 - 1 / K
        examples = [(x, y, self.w[x] * self.pi[x, y]) for x in range(N) for y in range(K)]
        A_n = GN = A0 = B0 = eK2 = ef2 = ef4 = Mk4 = 0.0
        sup_v_err = 0.0
        L2_dV = L2_V0 = L4_V0 = 0.0
        for s in range(S):
            Kn = np.einsum("xkp,zlp->xzkl", self.J[s], self.J[s])
            for x in range(N):
                for z in range(N):
                    pr = self.w[x] * self.w[z] / S
                    eK2 += pr * np.linalg.norm(Kn[x, z] - self.k[x, z] * np.eye(K), 2) ** 2
                    Mk4 += pr * self.k[x, z] ** 4
                ef2 += self.w[x] / S * np.sum(self.F[s, x] ** 2)
                ef4 += self.w[x] / S * np.sum(self.F[s, x] ** 2) ** 2
            for batch in itertools.product(examples, repeat=2):
                pb = batch[0][2] * batch[1][2] / S
                for (x, y, ph) in examples:
                    pr = pb * ph
                    Vn = sum(Kn[x, xb] @ (softmax(self.F[s, xb]) - np.eye(K)[yb]) for xb, yb, _ in batch) / 2
                    V0 = sum(self.k[x, xb] * (u - np.eye(K)[yb]) for xb, yb, _ in batch) / 2
                    p = softmax(self.F[s, x])
                    rn, r0 = p - np.eye(K)[y], u - np.eye(K)[y]
                    A_n += pr * rn @ Vn
                    GN += pr * Vn @ hess(p) @ Vn
                    A0 += pr * r0 @ V0
                    B0 += pr * V0 @ V0 / K
                    L2_dV += pr * np.sum((Vn - V0) ** 2)
                    L2_V0 += pr * np.sum(V0 ** 2)
                    L4_V0 += pr * np.sum(V0 ** 2) ** 2
        eK, ef2, ef4, Mk = np.sqrt(eK2), np.sqrt(ef2), ef4 ** 0.25, Mk4 ** 0.25
        d = np.sqrt(2) * eK + 0.5 * Mk * ef4
        # (22)-(23) closed forms
        e = u[None, :] - self.pi
        t = (self.k * self.w[None, :]) @ e
        A22 = sum(self.w[x] * self.w[z] * self.k[x, z] * e[x] @ e[z] for x in range(N) for z in range(N))
        Ek2 = sum(self.w[x] * self.w[z] * self.k[x, z] ** 2 for x in range(N) for z in range(N))
        B23 = (cK / 2 * Ek2 + 0.5 * sum(self.w[x] * t[x] @ t[x] for x in range(N))) / K
        return dict(
            r18=np.sqrt(L2_dV) / d,
            r19a=np.sqrt(L2_V0) / (np.sqrt(cK) * Mk), r19b=np.sqrt(L4_V0) / (cK * Mk ** 2),
            r20=abs(A_n - A0) / (np.sqrt(2) * d + 0.5 * np.sqrt(cK) * Mk * ef2),
            r21=abs(GN - B0) / (np.sqrt(cK) * Mk * d + 0.5 * d ** 2 + 1.5 * cK * Mk ** 2 * ef2),
            e22=abs(A22 - A0), e23=abs(B23 - B0))


def attack(key, S=2, N=2, K=2, P=2, starts=6):
    size = S * N * K * P + S * N * K + N * N + N + N * K
    best = 0.0
    for _ in range(starts):
        z0 = rng.normal(size=size)
        res = minimize(lambda z: -FiniteLaw(z, S, N, K, P).quantities()[key], z0, method="Nelder-Mead",
                       options={"maxiter": 1500})
        best = max(best, -res.fun)
    return best


def check_finite_laws():
    worst = {}
    for _ in range(40):
        S, N, K, P = 3, 3, rng.integers(2, 4), 3
        size = S * N * K * P + S * N * K + N * N + N + N * K
        z = rng.normal(size=size) * rng.uniform(0.2, 2)
        q = FiniteLaw(z, S, N, K, P).quantities()
        for key, val in q.items():
            worst[key] = max(worst.get(key, 0), val)
    print("finite laws, 40 random (S = N = 3, B = 2, exact enumeration). Ratios LHS/RHS (<= 1) and identity errors:")
    print("  " + ", ".join(f"{k} {v:.3g}" for k, v in worst.items()))
    print("  adversarial (Nelder-Mead over the law, S = N = K = 2): " + ", ".join(
        f"{k} {attack(k):.3f}" for k in ("r18", "r20", "r21")))


def net(R, W, x):
    pre = W @ x
    return R @ np.tanh(pre), pre


def check_parity(K=3, m=6, d=3, N=4, B=2, n_init=6000, eta_scale=1.0, mean_shift=0.0):
    """f = R tanh(W x); hidden group W (SGD, lr eta = eta_scale * m in muP), R_ki ~ N(0, 1/m^2), row 0 shifted by mean_shift/m.
    Returns |N_n|, D_K M_T e_f2, the r0 surrogate (27) with its se, e_f2^2 vs (28)."""
    xs = rng.normal(size=(N, d))
    labels = rng.integers(0, K, size=N)
    eta = eta_scale * m
    cK = 1 - 1 / K
    u = np.ones(K) / K
    Nn, Ns, T2a, T2b, F2, Q1 = [], [], [], [], [], []
    for _ in range(n_init):
        W = rng.normal(size=(m, d))
        R = rng.normal(size=(K, m)) / m
        R[0] += mean_shift / m             # class-dependent mean: breaks R -> -R (a class-uniform one is invisible to sum-zero r0)
        H = np.tanh(xs @ W.T + 0.7)      # N x m; a fixed bias breaks the W -> -W parity (tanh odd)
        D1 = 1 - H ** 2                  # tanh'
        D2 = -2 * H * D1                 # tanh''
        F = H @ R.T                      # N x K
        F2.append(np.mean(np.sum(F ** 2, 1)))
        Q1.append(np.mean(np.sum(H ** 2, 1) / m))

        def T(x, xb, xc, a, b):      # eta^2 D^2 f(x)[J(xb)^T a, J(xc)^T b]
            dW_b = np.outer((R.T @ a) * D1[xb], xs[xb])
            dW_c = np.outer((R.T @ b) * D1[xc], xs[xc])
            return eta ** 2 * R @ (D2[x] * (dW_b @ xs[x]) * (dW_c @ xs[x]))

        def bil_norm(x, xb, xc):      # sup over unit a, b: tensor is linear in a and b, K small
            Tt = np.array([[T(x, xb, xc, np.eye(K)[i], np.eye(K)[j]) for j in range(K)] for i in range(K)])
            best = 0.0
            for _ in range(20):
                a = rng.normal(size=K)
                for _ in range(30):     # alternating power iteration on the bilinear map
                    a /= np.linalg.norm(a)
                    Mb = np.einsum("i,ijk->jk", a, Tt)   # b -> output
                    _, sv, vt = np.linalg.svd(Mb.T)
                    b = vt[0]
                    Ma = np.einsum("j,ijk->ik", b, Tt)
                    _, sv, vt = np.linalg.svd(Ma.T)
                    a = vt[0]
                best = max(best, sv[0])
            return best
        n_val = s_val = 0.0
        for xb in itertools.product(range(N), repeat=B):
            dirn = sum(np.outer((R.T @ (softmax(F[i]) - np.eye(K)[labels[i]])) * D1[i], xs[i]) for i in xb) / B
            for x in range(N):
                Wn = R @ (D2[x] * (dirn @ xs[x]) ** 2) * eta ** 2
                n_val += (softmax(F[x]) - np.eye(K)[labels[x]]) @ Wn
                r0 = [u - np.eye(K)[labels[i]] for i in xb]
                s_val += (u - np.eye(K)[labels[x]]) @ sum(
                    T(x, i, j, r0[a], r0[b]) for a, i in enumerate(xb) for b, j in enumerate(xb)) / B ** 2
        Nn.append(n_val / N ** (B + 1))
        Ns.append(s_val / N ** (B + 1))
        if len(T2a) < 300:
            x, xb, xc = rng.integers(0, N, 3)
            T2a.append(bil_norm(x, xb, xc) ** 2)        # (X; X', X'') pattern (independent draws, may coincide)
            T2b.append(bil_norm(x, xb, xb) ** 2)        # (X; X', X') pattern
    Nn, Ns = np.array(Nn), np.array(Ns)
    MT = np.sqrt(max(np.mean(T2a), np.mean(T2b)))
    ef2 = np.sqrt(np.mean(F2))
    DK = 1 + np.sqrt(cK / 2) + cK / 2
    return dict(N=Nn.mean(), N_se=Nn.std() / np.sqrt(n_init), bound=DK * MT * ef2, surrogate=Ns.mean(),
                surrogate_se=Ns.std() / np.sqrt(n_init), ef2_sq=ef2 ** 2, ef2_pred=K / m * np.mean(Q1))


if __name__ == "__main__":
    check_finite_laws()
    for shift, scale in ((0.0, 1.0), (0.0, 3.0), (3.0, 1.0)):
        q = check_parity(mean_shift=shift, eta_scale=scale)
        print(f"(26) tanh net K=3 m=6, R mean {shift}/m, eta {scale}m: |N_n| {abs(q['N']):.3g} +- {q['N_se']:.2g} vs "
              f"bound D_K M_T e_f2 {q['bound']:.3g}; (27) surrogate {q['surrogate']:+.3g} +- {q['surrogate_se']:.2g}; "
              f"(28) e_f2^2 {q['ef2_sq']:.4f} vs K E Q / m {q['ef2_pred']:.4f}")
