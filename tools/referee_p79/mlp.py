"""P79 targets (i) and (iii): a mu-P one-hidden-layer network x -> tanh(W x) -> RMSNorm_eps -> R, group W, at width n = V.

At width n the network IS the particle program of virtual width V = n: particle i is (w_i, rho_i = n R_i), i.i.d.
Readout R_ki = rho_ki / n, rho ~ N(0, I_K) (variance 1/n^2). SGD lr eta * n (mu-P input layer), sign lr eta.
a = -r(f_H).f', b_GN = f'.H(f_H).f', b_NC = r(f_H).f'' along theta0 - c eta u.

Run: python -m tools.referee_p79.mlp [i|iii|all]. Every check prints PASS/FAIL against a stated prediction.
"""
import math
import sys

import numpy as np

K, D0, ETA, EPS = 3, 3, 1.0, 1e-2
X_T = np.array([1.0, 0.5, -0.8])
X_H = np.array([0.7, 1.0, -0.2])
Y_T = Y_H = 0
FAILS = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


R0_T = np.full(K, 1 / K)
R0_T[Y_T] -= 1
R0_H = np.full(K, 1 / K)
R0_H[Y_H] -= 1
H0 = np.eye(K) / K - 1 / K ** 2


def limits():
    """A_inf, B_inf by 2-D Gauss-Hermite: f'_lim = -kappa_s r0_T (SGD), -kappa_g r0_T/|r0_T| (sign)."""
    g, w = np.polynomial.hermite_e.hermegauss(120)
    w = w / w.sum()
    cov = np.array([[X_T @ X_T, X_T @ X_H], [X_T @ X_H, X_H @ X_H]]) / D0
    L = np.linalg.cholesky(cov)
    Z1, Z2 = np.meshgrid(g, g, indexing="ij")
    W2 = np.outer(w, w)
    aT = L[0, 0] * Z1
    aH = L[1, 0] * Z1 + L[1, 1] * Z2
    E = lambda x: float(np.sum(W2 * x))
    dp = lambda a: 1 - np.tanh(a) ** 2
    qT, qH = E(np.tanh(aT) ** 2) + EPS, E(np.tanh(aH) ** 2) + EPS
    k_sgd = ETA * (X_T @ X_H) * E(dp(aT) * dp(aH)) / math.sqrt(qT * qH)
    k_sign = ETA * (np.sign(X_T) @ X_H) * E(dp(aH)) / math.sqrt(qH) * math.sqrt(2 / math.pi)
    out = {}
    for name, fdot in (("sgd", -k_sgd * R0_T), ("sign", -k_sign * R0_T / np.linalg.norm(R0_T))):
        out[name] = (-R0_H @ fdot, fdot @ H0 @ fdot)
    return out


def draw(rng, reps, n):
    return rng.standard_normal((reps, n, D0)) / math.sqrt(D0), rng.standard_normal((reps, n, K))


def forward(w, x):
    a = w @ x
    h = np.tanh(a)
    q = np.mean(h * h, -1, keepdims=True) + EPS
    return a, h, q


def jets(w, rho, opt, real_train, real_held, idx=None):
    """Per replica: f_H, f', f'' of the held row; the step from the train row (realised or frozen residual).
    idx: optional particle subset (boolean mask over n) on which the WHOLE program (norm statistics included) runs."""
    if idx is not None:
        w, rho = w[:, idx], rho[:, idx]
    n = w.shape[1]
    aT, hT, qT = forward(w, X_T)
    fT = np.einsum("rik,ri->rk", rho, hT / np.sqrt(qT)) / n
    rT = softmax(fT) - np.eye(K)[Y_T] if real_train else np.broadcast_to(R0_T, fT.shape)
    v = np.einsum("rik,rk->ri", rho, rT) / n                         # dL/dz
    dh = v / np.sqrt(qT) - hT * np.sum(hT * v, -1, keepdims=True) / (n * qT ** 1.5)
    da = (1 - hT ** 2) * dh                                          # dL/da_T
    if opt == "sgd":
        delta = -ETA * n * da * (X_T @ X_H)
    else:
        delta = -ETA * np.sign(da) * (np.sign(X_T) @ X_H)
    aH, hH, qH = forward(w, X_H)
    t = hH
    t1 = (1 - t ** 2) * delta
    t2 = -2 * t * (1 - t ** 2) * delta ** 2
    m1 = 2 * np.sum(t * t1, -1, keepdims=True) / n
    m2 = 2 * np.sum(t1 * t1 + t * t2, -1, keepdims=True) / n
    z1 = t1 / np.sqrt(qH) - t * m1 / (2 * qH ** 1.5)
    z2 = t2 / np.sqrt(qH) - t1 * m1 / qH ** 1.5 - t * m2 / (2 * qH ** 1.5) + 0.75 * t * m1 ** 2 / qH ** 2.5
    fH = np.einsum("rik,ri->rk", rho, hH / np.sqrt(qH)) / n
    f1 = np.einsum("rik,ri->rk", rho, z1) / n
    f2 = np.einsum("rik,ri->rk", rho, z2) / n
    rH = softmax(fH) - np.eye(K)[Y_H] if real_held else np.broadcast_to(R0_H, fH.shape)
    return fH, f1, f2, rH


def quad_terms(fH, f1, f2, rH, frozen_h):
    p = softmax(fH)
    H = np.broadcast_to(H0, (len(fH), K, K)) if frozen_h else p[:, :, None] * np.eye(K) - p[:, :, None] * p[:, None, :]
    return -np.sum(rH * f1, -1), np.einsum("rk,rkl,rl->r", f1, H, f1), np.sum(rH * f2, -1)


def mc(fn, n, total, seed, chunk_elems=4_000_000):
    """Means and standard errors of fn's per-replica columns over `total` replicas at width n."""
    rng = np.random.default_rng(seed)
    reps = max(1, chunk_elems // (n * K))
    acc = []
    done = 0
    while done < total:
        r = min(reps, total - done)
        acc.append(np.stack(fn(*draw(rng, r, n)), -1))
        done += r
    x = np.concatenate(acc)
    return x.mean(0), x.std(0, ddof=1) / math.sqrt(len(x)), x


def target_i():
    lim = limits()
    print(f"limits: {lim}")
    for opt in ("sgd", "sign"):
        A, B = lim[opt]
        rows = []
        for n in (16, 64, 256, 1024):
            total = 400_000 if n <= 64 else 100_000 if n <= 256 else 40_000
            m, se, _ = mc(lambda w, rho: quad_terms(*jets(w, rho, opt, True, True), False), n, total, 7 + n)
            rows.append((n, m, se))
            print(f"  {opt} n={n}: E a {m[0]:.5f}+-{se[0]:.5f} (A {A:.5f}), E b_GN {m[1]:.5f}+-{se[1]:.5f} (B {B:.5f}), "
                  f"E b_NC {m[2]:.6f}+-{se[2]:.6f}", flush=True)
        n, m, se = rows[-1]
        check(f"(1.8) {opt}: E b_NC -> 0 (realised residuals, width {n})", abs(m[2]) < 4 * se[2] + 2 / n,
              f"{m[2]:.2e} +- {se[2]:.1e}")
        check(f"(1.8) {opt}: E b -> B_inf = E f'.H0.f' (width {n})", abs(m[1] + m[2] - B) < 4 * math.hypot(se[1], se[2]) + 10 * abs(B) / n,
              f"{m[1] + m[2]:.5f} vs {B:.5f}")
        # rate: n * |E b_n - B| bounded (O(1/n)) vs sqrt(n) * |.| (the answer's n^-1/2 bound): report both
        dev = [(n, abs(m[1] + m[2] - B), math.hypot(se[1], se[2])) for n, m, se in rows]
        print(f"  {opt} rate: n|E b - B| = {[f'{n * d:.3f}+-{n * s:.3f}' for n, d, s in dev]}")
        check(f"{opt}: E b_n - B_inf is O(1/n) (sharper than (1.13)'s n^-1/2)",
              dev[-1][0] * dev[-1][1] < 3 * dev[1][0] * dev[1][1] + 4 * dev[-1][0] * dev[-1][2],
              f"n|dev| at 64: {dev[1][0] * dev[1][1]:.3f}, at 1024: {dev[-1][0] * dev[-1][1]:.3f}")
    # G2 at finite n: frozen train and held residuals, E[r0 . f''] = 0 exactly
    for opt in ("sgd", "sign"):
        m, se, _ = mc(lambda w, rho: quad_terms(*jets(w, rho, opt, False, False), True), 16, 400_000, 99)
        check(f"G2 frozen residuals, {opt}, n=16: E r0.f'' = 0", abs(m[2]) < 4 * se[2], f"{m[2]:.2e} +- {se[2]:.1e}")


def target_iii():
    lim = limits()
    A, B = lim["sgd"]
    kap = B / A
    Vs = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)

    def est(w, rho, eps_on=True):
        fH, f1, f2, rH = jets(w, rho, "sgd", False, False)
        a, gn, nc = quad_terms(fH, f1, f2, rH, True)
        n = w.shape[1]
        half = np.zeros(n, bool)
        half[: n // 2] = True
        _, g1, _, _ = jets(w, rho, "sgd", False, False, half)
        _, g2, _, _ = jets(w, rho, "sgd", False, False, ~half)
        cross = np.einsum("rk,kl,rl->r", g1, H0, g2)
        # within-program U-statistic analogue: plain f' minus the diagonal of its particle sum is not available
        # once the norm couples particles, so the honest cross-fit runs the whole program on each half.
        return a, gn + nc, cross
    print("target (iii): frozen-residual particle program (the engine's r^0 logits), SGD, RMSNorm on")
    res = {}
    for V in Vs:
        total = 4_000_000 if V <= 8 else 2_000_000 if V <= 24 else 1_000_000
        m, se, x = mc(est, V, total, 1000 + V)
        res[V] = (m, se, x)
        print(f"  V={V}: E a {m[0]:.6f}+-{se[0]:.6f}  E b {m[1]:.6f}+-{se[1]:.6f}  cross-fit {m[2]:.6f}+-{se[2]:.6f}"
              f"  (A {A:.6f}, B {B:.6f})", flush=True)
    # fit kappa_V = E b / E a (delta-method SE) to k + c1/V and k + c1/V + c2/V^2 on V >= 4
    ks, kse = [], []
    for V in Vs:
        m, se, x = res[V]
        k = m[1] / m[0]
        g = np.array([-m[1] / m[0] ** 2, 1 / m[0]])
        c = np.cov(x[:, :2].T) / len(x)
        ks.append(k)
        kse.append(math.sqrt(g @ c @ g))
    ks, kse = np.array(ks), np.array(kse)
    for lo in (8, 2):
        sel = np.array(Vs) >= lo
        Vv = np.array(Vs, float)[sel]
        for deg in (1, 2, 3):
            if sel.sum() - deg - 1 < 1:
                continue
            X = np.stack([Vv ** -j for j in range(deg + 1)], 1) / kse[sel, None]
            coef, *_ = np.linalg.lstsq(X, ks[sel] / kse[sel], rcond=None)
            chi2 = float(np.sum((X @ coef - ks[sel] / kse[sel]) ** 2))
            cov = np.linalg.inv(X.T @ X)
            print(f"  V>={lo} kappa_V fit degree {deg}: kappa_inf {coef[0]:.5f} +- {math.sqrt(cov[0, 0]):.5f} "
                  f"(true {kap:.5f}), coef {np.round(coef[1:], 4)}, chi2 {chi2:.1f} on {sel.sum() - deg - 1} dof")
    sel = np.array(Vs) >= 2
    Vv = np.array(Vs, float)[sel]
    for deg in (1, 2, 3):
        X = np.stack([Vv ** -j for j in range(deg + 1)], 1) / kse[sel, None]
        coef, *_ = np.linalg.lstsq(X, ks[sel] / kse[sel], rcond=None)
        chi2 = float(np.sum((X @ coef - ks[sel] / kse[sel]) ** 2))
        cov = np.linalg.inv(X.T @ X)
        print(f"  kappa_V fit degree {deg}: coef {np.round(coef, 5)} +- {np.round(np.sqrt(np.diag(cov)), 5)}, "
              f"chi2 {chi2:.1f} on {sel.sum() - deg - 1} dof (kappa_inf {kap:.5f})")
        if deg == 1:
            chi1 = chi2
            dof1 = sel.sum() - 2
        if deg == 2:
            c2, c2se = coef[2], math.sqrt(cov[2, 2])
    check("(iii) the RMS-normalised particle program has a 1/V^2 term in kappa_V (V = 2..64)",
          abs(c2) > 4 * c2se and chi1 > dof1 + 4 * math.sqrt(2 * dof1), f"c2 {c2:.4f} +- {c2se:.4f}, affine chi2 {chi1:.1f} / {dof1}")
    m64 = res[64][0]
    biasV = [(V, (res[V][0][2] - B) * V, res[V][1][2] * V) for V in Vs if V >= 4]
    print(f"  cross-fit V*(E - B): {[f'{V}:{b:.4f}+-{s:.4f}' for V, b, s in biasV]}")
    check("(iii) cross-fitting the whole RMS-normalised program is NOT unbiased (bias ~ 1/V)",
          all(abs(b) > 4 * s for _, b, s in biasV), "every V >= 4 rejects zero bias at 4 sd")
    iid_control()


def iid_control():
    """Population normaliser (no particle coupling): T_i = -eta (x_T.x_H) phi'_H phi'_T rho_i (rho_i.r0) / sqrt(q_H q_T) are
    i.i.d., so (3.1) E b = B + tr(H0 Sigma)/V and (3.5)-(3.6) the U-statistic / split estimators are unbiased."""
    rng = np.random.default_rng(2024)
    g, w = np.polynomial.hermite_e.hermegauss(120)
    _, _, qT = forward(rng.standard_normal((1, 400_000, D0)) / math.sqrt(D0), X_T)
    _, _, qH = forward(rng.standard_normal((1, 400_000, D0)) / math.sqrt(D0), X_H)
    A, B = limits()["sgd"]

    def particles(reps, V):
        wv, rho = draw(rng, reps, V)
        c = -ETA * (X_T @ X_H) * (1 - np.tanh(wv @ X_H) ** 2) * (1 - np.tanh(wv @ X_T) ** 2) / math.sqrt(qT.item() * qH.item())
        return (c * (rho @ R0_T))[..., None] * rho
    big = particles(1, 4_000_000)[0]
    d = float(np.trace(H0 @ np.cov(big.T)))
    for V in (2, 4, 8):
        T = particles(1_000_000, V)
        m = T.mean(1)
        plain = np.einsum("rk,kl,rl->r", m, H0, m)
        u = (np.einsum("rik,kl,rjl->r", T, H0, T) - np.einsum("rik,kl,ril->r", T, H0, T)) / (V * (V - 1))
        split = np.einsum("rk,kl,rl->r", T[:, : V // 2].mean(1), H0, T[:, V // 2:].mean(1))
        zp = (plain.mean() - B - d / V) / (plain.std() / 1000)
        zu = (u.mean() - B) / (u.std() / 1000)
        zs = (split.mean() - B) / (split.std() / 1000)
        check(f"(3.1)/(3.5)/(3.6) i.i.d. particles V={V}: plain = B + d/V, U-stat and split unbiased",
              max(abs(zp), abs(zu), abs(zs)) < 4, f"z plain {zp:.2f}, U {zu:.2f}, split {zs:.2f} (d/V = {d / V:.4f}, B {B:.4f})")


def target_iii_nc():
    """Realised held residual (finite network): does E b_NC,V cancel the GN self-term d/V at O(1/V)? Measure both."""
    lim = limits()
    A, B = lim["sgd"]
    print("realised-residual NC vs GN self-term (SGD, frozen train residual so the step is the frozen one):")
    out = []
    for V in (16, 64, 256):
        total = 1_000_000 if V <= 64 else 200_000
        m, se, _ = mc(lambda w, rho: quad_terms(*jets(w, rho, "sgd", False, True), False), V, total, 31 + V)
        mf, sef, _ = mc(lambda w, rho: quad_terms(*jets(w, rho, "sgd", False, False), True), V, total, 31 + V)
        out.append((V, V * (m[1] - B), V * m[2], V * se[2], V * (mf[1] - B)))
        print(f"  V={V}: V(E GN - B) {V * (m[1] - B):.4f}, V E NC {V * m[2]:.4f} +- {V * se[2]:.4f}, frozen-H V(E GN - B) {V * (mf[1] - B):.4f}")
    V, gn, nc, ncse, _ = out[-1]
    check("(3.22)-(3.24) no automatic cancellation: V E b_NC != -V(E b_GN - B)", abs(gn + nc) > 4 * ncse + 0.05 * abs(gn),
          f"V={V}: GN self {gn:.4f}, NC {nc:.4f}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("i", "all"):
        target_i()
    if what == "iid":
        iid_control()
    if what in ("iii", "all"):
        target_iii()
        target_iii_nc()
    print(f"\n{len(FAILS)} FAIL: {FAILS}")
