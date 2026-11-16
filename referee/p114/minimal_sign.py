"""P114 §9: general-K realised-residual sign expansion of the minimal model h = x + alpha W_o y, f = R h (no final
norm), sign step on W_o with multiplier eta/m. Executed Monte Carlo over (W_o, R) at increasing m with the zero-logit
quantities as control variates (their means are (9.7), itself checked directly). Predictions:
  m (A_m/A_inf - 1) -> C0 (K-2) / (2K(K-1)),   m (B_m/B_inf - 1) -> pi/2 (K-1) - 1 + C0 (K-3)/(K(K-1)),
and A_m = lambda/sqrt(pi) exactly at K = 2."""
import sys
import numpy as np

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
NFAIL = 0
GAM = np.sqrt(2 / np.pi)


def check(name, ok, detail=""):
    global NFAIL
    NFAIL += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def draws(K, m, N, Cx=1.0, v=1.0, chunk=None):
    """Per-draw (A, B, A0, B0); lambda = 1. x_i = sqrt(Cx), (alpha W_o y)_i ~ N(0, v)."""
    chunk = chunk or max(1, int(2e7 // (K * m)))
    out = []
    r0 = np.full(K, 1 / K)
    r0[0] -= 1
    H0 = np.eye(K) / K - 1 / K ** 2
    for s in range(0, N, chunk):
        S = min(chunk, N - s)
        h = np.sqrt(Cx) + np.sqrt(v) * rng.standard_normal((S, m))
        Z = rng.standard_normal((S, K, m))
        f = np.einsum("skm,sm->sk", Z, h) / m
        p = np.exp(f - f.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        r = p.copy()
        r[:, 0] -= 1
        proj = np.einsum("skm,sk->sm", Z, r)
        proj0 = np.einsum("skm,k->sm", Z, r0)
        T = -np.einsum("skm,sm->sk", Z, np.sign(proj)) / m
        T0 = -np.einsum("skm,sm->sk", Z, np.sign(proj0)) / m
        A = np.abs(proj).mean(1)
        A0 = np.abs(proj0).mean(1)
        H = np.einsum("sk,kl->skl", p, np.eye(K)) - np.einsum("sk,sl->skl", p, p)
        B = np.einsum("sk,skl,sl->s", T, H, T)
        B0 = np.einsum("sk,kl,sl->s", T0, H0, T0)
        out.append(np.stack([A, B, A0, B0], 1))
    return np.concatenate(out)


def zero_logit(K, m):
    rho = np.sqrt((K - 1) / K)
    return GAM * rho, ((K - 1) / m + GAM ** 2 * (1 - 1 / m)) / K


# (9.7) zero-logit formulas, direct
if __name__ == "__main__":
    for K, m in ((3, 8), (5, 16)):
        d = draws(K, m, 400_000)
        A0, B0 = zero_logit(K, m)
        za = (d[:, 2].mean() - A0) / (d[:, 2].std() / np.sqrt(len(d)))
        zb = (d[:, 3].mean() - B0) / (d[:, 3].std() / np.sqrt(len(d)))
        check(f"(9.7) zero-logit A0, B0, K={K}, m={m}", abs(za) < 4 and abs(zb) < 4, f"z {za:.2f} {zb:.2f}")

    # (9.8) K = 2 exact gain at every width (no control variate)
    for m in (2, 8):
        d = draws(2, m, 2_000_000)
        z = (d[:, 0].mean() - 1 / np.sqrt(np.pi)) / (d[:, 0].std() / np.sqrt(len(d)))
        check(f"(9.8) K=2 A_m = lambda/sqrt(pi), m={m}", abs(z) < 4, f"z {z:.2f}")

    C0 = 2.0
    MS = (8, 16, 32, 64)
    for K in (3, 5, 8):
        rho = np.sqrt((K - 1) / K)
        Ainf, Binf = GAM * rho, GAM ** 2 / K
        pa = C0 * (K - 2) / (2 * K * (K - 1))
        pb = np.pi / 2 * (K - 1) - 1 + C0 * (K - 3) / (K * (K - 1))
        rows = []
        for m in MS:
            N = int(3e5 * m / 8) if K < 8 else int(1.5e5 * m / 8)
            d = draws(K, m, N)
            A0m, B0m = zero_logit(K, m)
            ya = d[:, 0] - d[:, 2] + A0m                               # control-variated
            yb = d[:, 1] - d[:, 3] + B0m
            ca, sa = m * (ya.mean() / Ainf - 1), m * ya.std() / np.sqrt(N) / Ainf
            cb, sb = m * (yb.mean() / Binf - 1), m * yb.std() / np.sqrt(N) / Binf
            rows.append((m, ca, sa, cb, sb))
            print(f"   K={K} m={m:3d} N={N}: m(A/Ainf-1) = {ca:.4f} ± {sa:.4f} (pred {pa:.4f});  "
                  f"m(B/Binf-1) = {cb:.4f} ± {sb:.4f} (pred {pb:.4f})", flush=True)
        R = np.array(rows)
        for col, se, pred, tag in ((1, 2, pa, "A"), (3, 4, pb, "B")):
            X = np.stack([np.ones(len(MS)), 1 / R[:, 0]], 1)
            w = 1 / R[:, se] ** 2
            cov = np.linalg.inv(X.T @ (X * w[:, None]))
            beta = cov @ X.T @ (w * R[:, col])
            chi2 = (w * (R[:, col] - X @ beta) ** 2).sum()
            z = (beta[0] - pred) / np.sqrt(cov[0, 0])
            check(f"(9.{1 if tag == 'A' else 2}) K={K}: 1/m coefficient of {tag} (fit c + d/m)", abs(z) < 3.5,
                  f"c = {beta[0]:.4f} ± {np.sqrt(cov[0, 0]):.4f} vs {pred:.4f} (z {z:.2f}), d = {beta[1]:.3f}, "
                  f"chi2 {chi2:.1f}/{len(MS) - 2}")
            if tag == "A" and K >= 5:
                z0 = beta[0] / np.sqrt(cov[0, 0])
                check(f"control K={K}: a zero A-coefficient is rejected", abs(z0) > 3.5, f"z {z0:.1f}")
            if tag == "B":
                zz = (beta[0] - (np.pi / 2 * (K - 1) - 1)) / np.sqrt(cov[0, 0])
                print(f"   info: B coefficient minus its zero-logit part = {beta[0] - (np.pi / 2 * (K - 1) - 1):.4f} "
                      f"(pred {C0 * (K - 3) / (K * (K - 1)):.4f}; z vs zero-logit-only {zz:.2f})")
    print(f"minimal_sign.py: {NFAIL} FAIL")
