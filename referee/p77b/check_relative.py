"""P77b §3 (the old §9) checks on the matched-W_o model h = x + alpha W_o y, f = R h, SGD on W_o, deterministic x and
target: Gram moments (37)-(42), the exact 1 + K/m (40), the weighted logit moment (43), the perturbation constants
(44)-(45), the relative bounds (48)-(53), the delta energy law (56)-(60) and the composed bounds (61)-(64)."""
import numpy as np
from scipy import integrate, stats

rng = np.random.default_rng(2)


def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def ys_attention(n, m, s):
    return rng.normal(size=(n, m)) * s


def ys_delta(n, m, s, beta, eps):
    q = rng.normal(size=(n, m))
    k = rng.normal(size=(n, m))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    z = beta * rng.normal(size=(n, m)) * s * np.sum(q * k, 1, keepdims=True)
    return z / np.sqrt(np.mean(z ** 2, 1, keepdims=True) + eps)


def simulate(K, m, Cx, alpha, so, ys, n=2_000_000, chunk=50_000):
    """Per-sample a / eta, b / eta^2 (eta = 1), Q, and the Gram contractions at r0."""
    x = np.ones(m) * np.sqrt(Cx)
    j = 0
    u = np.ones(K) / K
    r0 = u - np.eye(K)[j]
    H0 = np.eye(K) / K - np.ones((K, K)) / K ** 2
    out = {k: [] for k in ("a", "b", "Q", "g1", "g2", "G2", "G4", "trG2", "Qf2", "Q2f2")}
    for _ in range(n // chunk):
        y = ys(chunk)
        Q = np.mean(y ** 2, 1)
        h = x + alpha * so * np.sqrt(Q)[:, None] * rng.normal(size=(chunk, m))   # W_o y | y ~ N(0, so^2 Q I)
        X = rng.normal(size=(chunk, K, m))
        G = X @ X.transpose(0, 2, 1) / m
        f = np.einsum("nkm,nm->nk", X, h) / m
        p = softmax(f)
        r = p - np.eye(K)[j]
        Hf = np.einsum("nk,kl->nkl", p, np.eye(K)) - p[:, :, None] * p[:, None, :]
        Gr = np.einsum("nkl,nl->nk", G, r)
        out["a"].append(alpha ** 2 * Q * np.einsum("nk,nk->n", r, Gr))
        out["b"].append(alpha ** 4 * Q ** 2 * np.einsum("nk,nkl,nl->n", Gr, Hf, Gr))
        out["Q"].append(Q)
        Gr0 = G @ r0
        out["g1"].append(Gr0 @ r0)
        out["g2"].append(np.einsum("nk,kl,nl->n", Gr0, H0, Gr0))
        ev = np.linalg.eigvalsh(G)[:, -1]
        out["G2"].append(ev ** 2)
        out["G4"].append(ev ** 4)
        out["trG2"].append(np.einsum("nkl,nlk->n", G, G))
        f2 = np.sum(f ** 2, 1)
        out["Qf2"].append(Q * f2)
        out["Q2f2"].append(Q ** 2 * f2)
    return {k: np.concatenate(v) for k, v in out.items()}


def mean_se(v):
    return v.mean(), v.std() / np.sqrt(len(v))


def report(name, K, m, Cx, alpha, so, ys, q):
    """q: exact (q1, q2, q3) of Q. Returns kappa / reference, the bound (50) and the moments."""
    d = simulate(K, m, Cx, alpha, so, ys)
    vK, wK = (K - 1) / K, (K - 1) / K ** 2
    M2 = K * (1 + (K + 1) / m)
    M4 = K * (K + 2 / m) * (K + 4 / m) * (K + 6 / m)
    q1, q2, q3 = q
    print(f"--- {name}: K={K} m={m} C_x={Cx} alpha={alpha} sigma_o={so}")
    g1, g1s = mean_se(d["g1"])
    g2, g2s = mean_se(d["g2"])
    print(f"  (39) E r0'Gr0 {g1:.4f}+-{g1s:.4f} vs v_K {vK:.4f};  (40) E r0'GH0Gr0 {g2:.5f}+-{g2s:.5f} vs "
          f"w_K(1+K/m) {wK * (1 + K / m):.5f}  [control w_K(1+1/m) {wK * (1 + 1 / m):.5f}, w_K {wK:.5f}]")
    t2, _ = mean_se(d["trG2"])
    print(f"  (41) E tr G^2 {t2:.4f} = M2 {M2:.4f}; E||G||^2 {d['G2'].mean():.4f} <= M2;  (42) E||G||^4 "
          f"{d['G4'].mean():.3f} <= M4 {M4:.3f}")
    for p_, key, qq, qn in ((1, "Qf2", q1, q2), (2, "Q2f2", q2, q3)):
        v, s = mean_se(d[key])
        print(f"  (43) p={p_}: E Q^p||f||^2 {v:.5f}+-{s:.5f} vs {(K / m) * (Cx * qq + alpha ** 2 * so ** 2 * qn):.5f}")
    A, As = mean_se(d["a"])
    B, Bs = mean_se(d["b"])
    ea = np.sqrt(2 * M2 * K / m * (Cx + alpha ** 2 * so ** 2 * q2 / q1))
    eb = 3 * np.sqrt(M4 * K / m * (Cx + alpha ** 2 * so ** 2 * q3 / q2))
    la = abs(A / (alpha ** 2 * q1) - vK)
    lb = abs(B / (alpha ** 4 * q2) - wK * (1 + K / m))
    print(f"  (48) |A/(a^2 q1) - v_K| {la:.4g} (se {As / (alpha ** 2 * q1):.2g}) <= e_a {ea:.4g}  [ratio {la / ea:.3f}]")
    print(f"  (49) |B/(a^4 q2) - w_K(1+K/m)| {lb:.4g} (se {Bs / (alpha ** 4 * q2):.2g}) <= e_b {eb:.4g}  "
          f"[ratio {lb / eb:.3f}]")
    kap = (B / A) / ((alpha ** 2 / K) * q2 / q1)
    ae, be = ea / vK, K / m + eb / wK
    bound50 = (ae + be) / (1 - ae) if ae < 1 else np.inf
    kap51 = kap / (1 + K / m)
    bound51 = (ae + eb / (wK * (1 + K / m))) / (1 - ae) if ae < 1 else np.inf
    print(f"  (50) |kappa/ref - 1| {abs(kap - 1):.4f} <= {bound50:.4g};  (51) |kappa/(ref(1+K/m)) - 1| "
          f"{abs(kap51 - 1):.4f} <= {bound51:.4g}")
    return kap, bound50, A, B


def delta_moments(tau):
    f = lambda p: integrate.quad(lambda z: (tau * z * z / (1 + tau * z * z)) ** p * stats.norm.pdf(z), -np.inf,
                                 np.inf, epsabs=1e-14, epsrel=1e-12)[0]
    return f(1), f(2), f(3)


def check_delta_law(m=16, s=1.0, beta=0.5, eps=0.05, n=400_000):
    y = ys_delta(n, m, s, beta, eps)
    Q = np.mean(y ** 2, 1)
    tau = beta ** 2 * s ** 2 / (eps * m)
    z = rng.normal(size=n)
    ks = stats.ks_2samp(Q, tau * z ** 2 / (1 + tau * z ** 2))
    wrong = stats.ks_2samp(Q, tau * z ** 2 / (1 + tau * z ** 2) * 1.05)
    print(f"(56) Q_D law, m={m} tau={tau:.3g}: KS p-value {ks.pvalue:.3f}  [control with 5% scale error: "
          f"p {wrong.pvalue:.2g}]")


def check_delta_moments():
    worst = [0, 0, 0]
    for tau in np.geomspace(1e-4, 1 / 6, 60):
        q1, q2, _ = delta_moments(tau)
        worst[0] = max(worst[0], (tau - q1) / (3 * tau ** 2))
        worst[1] = max(worst[1], (3 * tau ** 2 - q2) / (30 * tau ** 3))
        worst[2] = max(worst[2], abs(q2 / (3 * tau * q1) - 1) / (10 * tau))
        assert tau - q1 >= 0 and 3 * tau ** 2 - q2 >= 0
    print(f"(57) sup (tau-q1)/(3tau^2) {worst[0]:.4f}; (58) sup (3tau^2-q2)/(30tau^3) {worst[1]:.4f}; "
          f"(60) sup |q2/(3 tau q1)-1|/(10 tau) {worst[2]:.4f}   (all <= 1; tau in [1e-4, 1/6])")


def check_perturbation(n=200_000):
    worst44 = worst45 = 0.0
    for K in (2, 3, 6):
        u = np.ones(K) / K
        H0 = np.eye(K) / K - np.ones((K, K)) / K ** 2
        for _ in range(n // 3):
            A = rng.normal(size=(K, K)) * rng.uniform(0.1, 3)
            G = A @ A.T
            f = rng.normal(size=K) * rng.uniform(0.01, 8)
            j = 0
            p = softmax(f)
            r, r0 = p - np.eye(K)[j], u - np.eye(K)[j]
            nG, nf = np.linalg.norm(G, 2), np.linalg.norm(f)
            worst44 = max(worst44, abs(r @ G @ r - r0 @ G @ r0) / (nG * nf))
            Hf = np.diag(p) - np.outer(p, p)
            worst45 = max(worst45, abs(r @ G @ Hf @ G @ r - r0 @ G @ H0 @ G @ r0) / (nG ** 2 * nf))
    print(f"(44) sup |.|/(||G|| ||f||) {worst44:.4f} <= sqrt2 = 1.4142;  (45) sup |.|/(||G||^2 ||f||) {worst45:.4f} <= 3")


if __name__ == "__main__":
    check_perturbation()
    check_delta_moments()
    check_delta_law()
    s, beta, eps = 1.0, 0.5, 1.0
    for K, m, Cx in ((2, 4, 2.0), (5, 8, 1.0), (2, 64, 0.05)):
        qa = (s ** 2, s ** 4 * (1 + 2 / m), s ** 6 * (1 + 2 / m) * (1 + 4 / m))
        report("attention", K, m, Cx, 1.0, 1.0, lambda n: ys_attention(n, m, s), qa)
    results = {}
    for name in ("attention", "delta"):
        K, m, Cx, al = 2, 128, 1e-4, 0.01
        if name == "attention":
            q = (s ** 2, s ** 4 * (1 + 2 / m), s ** 6 * (1 + 2 / m) * (1 + 4 / m))
            ys = lambda n: ys_attention(n, m, s)
        else:
            q = delta_moments(beta ** 2 * s ** 2 / (eps * m))
            ys = lambda n: ys_delta(n, m, s, beta, eps)
        results[name] = report(name, K, m, Cx, al, 1.0, ys, q) + (q,)
    tau = beta ** 2 * s ** 2 / (eps * m)
    kA, dA, AA, BA, _ = results["attention"]
    kD, dD, AD, BD, qD = results["delta"]
    K, vK, wK = 2, 0.5, 0.25
    t0 = beta ** 2 * s ** 2 / eps
    M2 = K * (1 + (K + 1) / m)
    M4 = K * (K + 2 / m) * (K + 4 / m) * (K + 6 / m)
    ea = np.sqrt(2 * M2 * K / m * (Cx + al ** 2 * qD[1] / qD[0]))
    eb = 3 * np.sqrt(M4 * K / m * (Cx + al ** 2 * qD[2] / qD[1]))
    print(f"(61) |m A_D/(t0 v_K) - 1| {abs(m * AD / (al ** 2 * t0 * vK) - 1):.4f} <= {3 * tau + ea / vK:.4f};  (62) "
          f"|m^2 B_D/(3 t0^2 w_K) - 1| {abs(m ** 2 * BD / (3 * al ** 4 * t0 ** 2 * wK) - 1):.4f} <= "
          f"{10 * tau + K / m + eb / wK:.4f}")
    ratio = ((BA / AA) / (BD / AD)) / (eps * m / (3 * beta ** 2))
    num = 2 / m + (1 + 2 / m) * dA + 10 * tau + dD + 10 * tau * dD
    print(f"(64) |(kA/kD)/(eps m/(3 beta^2)) - 1| {abs(ratio - 1):.4f} <= {num / ((1 - 10 * tau) * (1 - dD)):.4f} "
          f"(Delta_A {dA:.3f}, Delta_D {dD:.3f}, tau {tau:.4f})")
