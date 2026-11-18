"""P129 sec 8.2: density-ratio theorem, value / derivative bounds, intermediate formula, controls."""
import math
import numpy as np
from common import check, summary

rng = np.random.default_rng(1)
N = 1_000_000


def rand_E(n, r, rng, kind="rand"):
    G = rng.standard_normal((n, n)); G = G + G.T
    w, Q = np.linalg.eigh(G)
    w = w / np.abs(w).max() * r
    if kind == "neg":
        w = -np.abs(w)
    return (Q * w) @ Q.T


def sqrtm(A):
    w, Q = np.linalg.eigh(A)
    return (Q * np.sqrt(w)) @ Q.T


def sm(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def make_h(kind, n, rng):
    if kind == "poly4":
        W = rng.standard_normal((n, n)); W = W + W.T
        v = rng.standard_normal(n)
        return lambda z: ((z @ W * z).sum(-1) ** 2) / n + (z @ v) ** 3 * 0.1 + (z @ v) ** 4 * 0.1
    if kind == "M(z1^2-1)":
        return lambda z: 7.0 * (z[..., 0] ** 2 - 1)
    if kind == "softmaxR":
        Rm = rng.standard_normal((n, n)); Rm = Rm @ Rm.T / n
        return lambda z: np.einsum("...i,ij,...j->...", sm(2 * z), Rm, sm(2 * z))
    if kind == "softmax_p0p1":
        return lambda z: sm(3 * z)[..., 0] * sm(3 * z)[..., min(1, n - 1)]


def gh_expect_grid(n, A, h, nq=40):
    """E_{N(0,A)} of arrays via Gauss-Hermite tensor grid (n<=2)."""
    x, w = np.polynomial.hermite_e.hermegauss(nq)
    w = w / w.sum()
    if n == 1:
        Z = x[:, None]; W = w
    else:
        Z = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
        W = (w[:, None] * w[None, :]).reshape(-1)
    return Z @ sqrtm(A).T, W


def stats_exact(n, A, h):
    """exact-quadrature delta(A)-delta(I), gradient matrix G at A, E_I h, E_I h^2 (n<=2)."""
    ZA, W = gh_expect_grid(n, A, h)
    ZI, _ = gh_expect_grid(n, np.eye(n), h)
    dA = (W * h(ZA)).sum(); dI = (W * h(ZI)).sum()
    Ai = np.linalg.inv(A)
    hv = h(ZA)
    S = np.einsum("k,ki,kj->ij", W * hv, ZA @ Ai, ZA @ Ai) - Ai * (W * hv).sum()
    G = 0.5 * S
    return dA - dI, G, dI, (W * h(ZI) ** 2).sum(), (W * (h(ZI) - dI) ** 2).sum()


def stats_mc(n, A, h, N, rng):
    S = np.zeros((n, n)); sd = 0.0; sdd = 0.0; sh = 0.0; sh2 = 0.0; shA = 0.0
    sA = sqrtm(A); Ai = np.linalg.inv(A)
    done = 0; vals = []
    while done < N:
        B = min(200000, N - done)
        z = rng.standard_normal((B, n))
        zA = z @ sA.T
        hI, hA = h(z), h(zA)
        d = hA - hI
        sd += d.sum(); sdd += (d * d).sum(); sh += hI.sum(); sh2 += (hI * hI).sum()
        u = zA @ Ai
        S += 0.5 * (np.einsum("k,ki,kj->ij", hA, u, u) - Ai * hA.sum())
        done += B
    return sd / N, math.sqrt(max(sdd / N - (sd / N) ** 2, 0) / N), S / N, sh / N, sh2 / N


print("=== (a) E_I L_A^2 = det(A(2I-A))^-1/2 = det(I-E^2)^-1/2 ===")
for n in (2, 5, 10):
    for r in (0.2, 0.4):
        E = rand_E(n, r, rng); A = np.eye(n) + E
        z = rng.standard_normal((N, n))
        Ai = np.linalg.inv(A)
        logL = -0.5 * np.linalg.slogdet(A)[1] - 0.5 * np.einsum("ki,ij,kj->k", z, Ai - np.eye(n), z)
        L2 = np.exp(2 * logL)
        ex1 = np.linalg.det(A @ (2 * np.eye(n) - A)) ** -0.5
        ex2 = np.linalg.det(np.eye(n) - E @ E) ** -0.5
        se = L2.std() / math.sqrt(N)
        check(f"E L^2 n={n} r={r}", abs(L2.mean() - ex1) < 4 * se and abs(ex1 - ex2) < 1e-10,
              f"MC {L2.mean():.5f} +- {se:.1e}, det(A(2-A))^-1/2 {ex1:.5f}, det(I-E^2)^-1/2 {ex2:.5f}")

print("\n=== (b) intermediate formula E_I (DL_A[H])^2 and brace bound ===")
worst_brace = 0.0
for n in (2, 4, 8):
    for r in (0.2, 0.5):
        E = rand_E(n, r, rng); A = np.eye(n) + E; rho = np.linalg.norm(E)
        H = rng.standard_normal((n, n)); H = H + H.T; H /= np.linalg.norm(H)
        Ai = np.linalg.inv(A)
        # E_I L^4 is infinite for r >= 1/3 (heavy tail): sample the tilted measure L^2 p_I = N(0,B) instead
        B = A @ np.linalg.inv(2 * np.eye(n) - A)
        z = rng.standard_normal((N, n)) @ sqrtm(B).T
        u = z @ Ai @ H @ Ai
        DL = 0.5 * ((u * z).sum(1) - np.trace(Ai @ H))
        c0 = np.linalg.det(A @ (2 * np.eye(n) - A)) ** -0.5
        mc = c0 * (DL ** 2).mean(); se = c0 * (DL ** 2).std() / math.sqrt(N)
        B = A @ np.linalg.inv(2 * np.eye(n) - A); Bh = sqrtm(B)
        M1 = Bh @ Ai @ H @ Ai @ Bh
        braces = 0.5 * np.trace(M1 @ M1) + 0.25 * np.trace(H @ E @ np.linalg.inv(A @ (2 * np.eye(n) - A))) ** 2
        form = np.linalg.det(A @ (2 * np.eye(n) - A)) ** -0.5 * braces
        rop = np.abs(np.linalg.eigvalsh(E)).max()
        bb = (2 + rho ** 2) / (4 * (1 - rop ** 2) ** 2)
        worst_brace = max(worst_brace, braces / bb)
        check(f"E(DL)^2 formula n={n} r={r}", abs(mc - form) < 4 * se, f"MC {mc:.5f}+-{se:.1e}, formula {form:.5f}; braces/bound {braces / bb:.3f}")
check("braces <= (2+rho^2)/(4(1-r^2)^2)", worst_brace <= 1, f"max ratio {worst_brace:.3f}")

print("\n=== (c) value and derivative bounds (bound/actual) ===")
viol = 0
rows = []
for n in (2, 3, 5, 8, 10):
    for kind in ("poly4", "M(z1^2-1)", "softmaxR", "softmax_p0p1"):
        for r in (0.1, 0.4, 0.7) if n > 2 else (0.1, 0.4, 0.7):
            E = rand_E(n, r, rng); A = np.eye(n) + E; rho = np.linalg.norm(E)
            rop = np.abs(np.linalg.eigvalsh(E)).max()
            h = make_h(kind, n, rng)
            if n <= 2:
                dv, G, m1, m2, var = stats_exact(n, A, h); sev = 0.0
            else:
                dv, sev, G, m1, m2 = stats_mc(n, A, h, N, rng)
                var = m2 - m1 ** 2
            if n <= 2 and False:
                pass
            for lab, eta in (("sqrtVar", math.sqrt(var)), ("sqrtE h2", math.sqrt(m2))):
                bv = eta * math.sqrt(np.linalg.det(np.eye(n) - E @ E) ** -0.5 - 1)
                bv_relax = eta * math.sqrt(math.exp(rho ** 2 / (2 * (1 - rop ** 2))) - 1)
                bd = eta * math.exp(rho ** 2 / (4 * (1 - rop ** 2))) * math.sqrt(2 + rho ** 2) / (2 * (1 - rop ** 2))
                gn = np.linalg.norm(G)
                ok = abs(dv) <= bv + 4 * sev and bv <= bv_relax + 1e-12 and gn <= bd * 1.0 + 4 * (abs(gn) * 0 + 0)
                # derivative MC norm has positive noise bias; for n>2 allow 5% slack only if bound is not violated materially
                if not ok:
                    viol += 1
                if lab == "sqrtVar":
                    rows.append((n, kind, r, abs(dv), bv, bv / max(abs(dv), 1e-300), gn, bd, bd / max(gn, 1e-300)))
                print(f"  n={n:2d} {kind:13s} r={r} eta={lab:8s}: |dd| {abs(dv):.3e} (se {sev:.1e}) <= {bv:.3e} (x{bv / max(abs(dv), 1e-300):.1f}); "
                      f"relaxed {bv_relax:.3e}; ||Dd|| {gn:.3e} <= {bd:.3e} (x{bd / max(gn, 1e-300):.1f}) {'OK' if ok else 'VIOLATION'}")
check("value and derivative bounds hold in all cases (both eta definitions)", viol == 0, f"{viol} violations")
rt = np.array([x[5] for x in rows]); rd = np.array([x[8] for x in rows])
print(f"  value bound/actual: median {np.median(rt):.1f}, min {rt.min():.2f}; derivative bound/actual: median {np.median(rd):.1f}, min {rd.min():.2f}")

print("\n=== (d) tightness: h = M(z1^2-1) at small r; worst-case h = DL_A[H] (exact) ===")
for r in (1e-3, 0.1):
    n = 2
    E = np.diag([r, 0.0]); A = np.eye(n) + E
    h = make_h("M(z1^2-1)", n, rng)
    dv, G, m1, m2, var = stats_exact(n, A, h)
    eta = math.sqrt(m2)
    bd = eta * math.exp(np.linalg.norm(E) ** 2 / (4 * (1 - r * r))) * math.sqrt(2 + np.linalg.norm(E) ** 2) / (2 * (1 - r * r))
    print(f"  r={r}: ||Dd|| {np.linalg.norm(G):.5f}, bound {bd:.5f}, M=7 (limit: ratio 1 at r->0), value {abs(dv):.3e} <= {eta * math.sqrt(np.linalg.det(np.eye(n) - E @ E) ** -0.5 - 1):.3e}")
# exact worst case: h = DL_A[H] -> ||Dd|| = sqrt(E_I DL^2)*... ratio to bound with and without (1-r^2)
print("  worst-case h (= DL_A[H]): derivative = E DL^2, eta = sqrt(E DL^2): ratio Dd/eta = sqrt(E_I DL^2)")
fire_wo = 0
for n in (2, 6, 10):
    for r in (0.5, 0.9, 0.97):
        E = np.diag([-r] + [0.0] * (n - 1)); A = np.eye(n) + E; rho = r
        H = np.zeros((n, n)); H[0, 0] = 1.0
        Ai = np.linalg.inv(A); B = A @ np.linalg.inv(2 * np.eye(n) - A); Bh = sqrtm(B)
        M1 = Bh @ Ai @ H @ Ai @ Bh
        braces = 0.5 * np.trace(M1 @ M1) + 0.25 * np.trace(H @ E @ np.linalg.inv(A @ (2 * np.eye(n) - A))) ** 2
        EDL2 = np.linalg.det(A @ (2 * np.eye(n) - A)) ** -0.5 * braces
        actual = math.sqrt(EDL2)       # Dd / eta for the extremal h
        full = math.exp(rho ** 2 / (4 * (1 - r * r))) * math.sqrt(2 + rho ** 2) / (2 * (1 - r * r))
        wo = math.exp(rho ** 2 / 4) * math.sqrt(2 + rho ** 2) / 2
        fire_wo += actual > wo
        print(f"  n={n} r={r}: extremal Dd/eta {actual:.4f}; paper coefficient {full:.4f} (valid {actual <= full}); control exp(rho^2/4) w/o (1-r^2): {wo:.4f} {'VIOLATED' if actual > wo else 'ok'}")
check("control: dropping (1-r^2) from the derivative coefficient is violated by the extremal h", fire_wo > 0, f"{fire_wo} violations")
# drop the -1 inside the sqrt
E = rand_E(5, 0.05, rng); rho = np.linalg.norm(E)
print(f"  control drop -1: factor sqrt(det^-1/2) = {math.sqrt(np.linalg.det(np.eye(5) - E @ E) ** -0.5):.4f} vs sqrt(det^-1/2 - 1) = {math.sqrt(np.linalg.det(np.eye(5) - E @ E) ** -0.5 - 1):.4f} (rho {rho:.3f}): without -1 the bound does not vanish as rho->0 (valid but loose by 1/{math.sqrt(np.linalg.det(np.eye(5) - E @ E) ** -0.5 - 1):.3f})")

print("\n=== (e) non-whitened radius control (ill-conditioned Sigma0) ===")
Sig0 = np.diag([1.0, 1e-4]); Sig = np.diag([1.0, 2e-4]); Eabs = Sig - Sig0
# h in original coordinates y: h = y2^2/1e-4 - 1 (mean 0 under Sigma0, eta = sqrt(2)); delta(Sig) = 1
eta = math.sqrt(2); dtrue = 2e-4 / 1e-4 - 1
rabs = np.linalg.norm(Eabs)
b_abs = eta * math.sqrt(np.linalg.det(np.eye(2) - Eabs @ Eabs) ** -0.5 - 1)
Ew = np.linalg.inv(sqrtm(Sig0)) @ Eabs @ np.linalg.inv(sqrtm(Sig0))
b_rel = eta * math.sqrt(np.linalg.det(np.eye(2) - Ew @ Ew) ** -0.5 - 1) if np.abs(np.linalg.eigvalsh(Ew)).max() < 1 else float("nan")
print(f"  absolute ||E||_F = {rabs:.1e}: absolute-radius bound {b_abs:.2e}; true shift {dtrue:.2f}; relative radius = {np.linalg.norm(Ew):.2f} (>=1: theorem not applicable, bound vacuous)")
check("control: absolute radius in place of relative fails for ill-conditioned Sigma0", dtrue > 100 * b_abs, f"true {dtrue} vs absolute-radius bound {b_abs:.2e}")
summary()
