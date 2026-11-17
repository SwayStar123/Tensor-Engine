"""Idea 2: Stieltjes / Gauss-Radau brackets. Given the query, mu(dz) = E[num; Z~ in dz] is a positive measure on [1, inf)
(Jensen floor) with closed-form moments E[num Z~^k]; z^-2 is completely monotone, so the N-point Gauss rule (moments
0..2N-1) is a lower bound and the Gauss-Radau rule with a fixed node at the floor (N free nodes, moments 0..2N) an upper
bound. Compared with idea 1 at equal maximal moment order K; then where the brackets stall (high precision)."""
import os
import time
import math
import numpy as np
import mpmath as mp
from hl_common import D, check, summary, cov_C, R_of, centering, Joint, bracket_same, chi_nodes, batch_moments, multisets

T0 = time.time()
QUICK = os.environ.get("QUICK") == "1"


def jacobi_from_moments(mu, nmax, ctx=np):
    """Recurrence (alpha_k, beta_k), k < nmax, of the monic orthogonal polynomials of the moment sequence mu (len >= 2 nmax);
    beta_0 = mu_0. Chebyshev algorithm (exact in exact arithmetic; ill-conditioned in floats)."""
    L = len(mu)
    sig_prev = [0.0] * L
    sig = list(mu)
    alpha = [mu[1] / mu[0]]
    beta = [mu[0]]
    for k in range(1, nmax):
        new = [0.0] * L
        for l in range(k, L - k):
            new[l] = sig[l + 1] - alpha[k - 1] * sig[l] - beta[k - 1] * sig_prev[l]
        alpha.append(new[k + 1] / new[k] - sig[k] / sig[k - 1])
        beta.append(new[k] / sig[k - 1])
        sig_prev, sig = sig, new
    return alpha, beta


def gauss_rule(alpha, beta, N, f, fixed=None):
    """N-point Gauss (fixed None) or Gauss-Radau with N free nodes + node `fixed` (needs alpha, beta up to index N)."""
    if fixed is None:
        a, b = [float(x) for x in alpha[:N]], [float(x) for x in beta[1:N]]
    else:
        # Radau: alpha~_N with p_{N+1}(fixed) = 0: alpha~_N = fixed - beta_N p_{N-1}(fixed)/p_N(fixed)
        p0, p1 = 1.0, fixed - alpha[0]
        for k in range(1, N):
            p0, p1 = p1, (fixed - alpha[k]) * p1 - beta[k] * p0
        aN = fixed - beta[N] * p0 / p1
        a = [float(x) for x in alpha[:N]] + [float(aN)]
        b = [float(x) for x in beta[1:N + 1]]
    Jm = np.diag(a) + np.diag(np.sqrt(b), 1) + np.diag(np.sqrt(b), -1)
    x, V = np.linalg.eigh(Jm)
    return float(beta[0]) * float((V[0] ** 2 * f(x)).sum())


def brackets_from_moments(raw, m, K, pw=2, tol=1e-7):
    """raw[k] = E[num Z^k] (k <= K). Variable x = (Z - m)/sc, f = Z^-pw. Returns (Gauss lower, Radau upper) with max order K,
    or None when float64 cannot resolve the central moments (relative round-off eps 2^K raw_0 m^K / |nu_K| > tol, or a
    non-positive recurrence coefficient): the caller then uses the Taylor bracket at that node."""
    nu = [sum(math.comb(k, j) * raw[j] * (-m) ** (k - j) for j in range(k + 1)) for k in range(K + 1)]
    if K < 2 or nu[2] <= 0:
        return None
    sc = math.sqrt(nu[2] / nu[0])
    even = K - K % 2
    if 2.3e-16 * 2 ** K * raw[0] * m ** even / abs(nu[even]) > tol:
        return None
    mu = [nu[k] / sc ** k for k in range(K + 1)]
    f = lambda x: (m + sc * x) ** -float(pw)
    x0 = (1 - m) / sc
    Ng, Nr = (K + 1) // 2, K // 2
    al, be = jacobi_from_moments(mu + [0.0], max(Ng, Nr + 1))
    if not all(np.isfinite(al)) or min(be[1:Nr + 1] + be[1:Ng]) <= 0:
        return None
    lo = gauss_rule(al, be, Ng, f)
    up = gauss_rule(al, be, Nr, f, fixed=x0)
    if not (np.isfinite(lo) and np.isfinite(up)) or lo > up:
        return None
    return lo, up


def part_compare():
    print("=== Part 1: conditional brackets at fixed |q|: Stieltjes (Gauss / Radau) vs idea 1 (Taylor + floor), equal moment order ===")
    for T in (8, 32):
        R = R_of(cov_C(T))
        for t in sorted({2, T - 1}):
            p = t + 1
            K_ = centering(R, [p])[0][0]
            for q2 in (8.0, 26.1):
                J = Joint(q2 / D ** 2 * K_, [p])
                raw = [J.mom2(R[:p, :p], (k,)) for k in range(7)]
                m = J.m[0]
                mom = {(k,): raw[k] for k in range(7)}
                for K in (2, 3, 4, 5, 6):
                    lo, up = brackets_from_moments(raw, m, K) or (float("nan"), float("nan"))
                    s1 = ""
                    if K % 2 == 0:
                        l1, u1 = bracket_same(mom, m, 2, K)
                        s1 = f"; idea 1 (n={K}) width {float(u1 - l1):.3e}"
                    print(f"   T={T} t={t} q2={q2} K={K}: Gauss {lo:.10f} Radau {up:.10f} width {up - lo:.3e}{s1}")
                l2, u2 = brackets_from_moments(raw, m, 2)
                Kh = 6 if brackets_from_moments(raw, m, 6) else 5
                l6, u6 = brackets_from_moments(raw, m, Kh)
                check(f"T={T} t={t} q2={q2}: brackets nested (K={Kh} inside K=2)", l6 >= l2 - 1e-14 and u6 <= u2 + 1e-14, f"[{l2:.8f},{u2:.8f}] vs [{l6:.8f},{u6:.8f}]")


def mc_truth(T, t, q2, N, rng):
    R = R_of(cov_C(T))
    p = t + 1
    K_ = centering(R, [p])[0][0]
    X = np.linalg.cholesky(q2 / D ** 2 * K_ + 1e-12 * np.eye(p)) @ rng.standard_normal((p, N))
    y = np.exp(X).T / p
    Z = y.sum(1)
    num = np.einsum("nu,uv,nv->n", y, R[:p, :p], y)
    J = Joint(q2 / D ** 2 * K_, [p])
    m = J.m[0]
    mom = {(k,): J.mom2(R[:p, :p], (k,)) for k in range(5)}
    lo4, up4 = bracket_same(mom, m, 2, 4)
    poly = num / m ** 2 * sum((k + 1) * (1 - Z / m) ** k for k in range(4))
    r = num / Z ** 2 - poly
    return float(lo4) + r.mean(), r.std() / math.sqrt(N), [mom[(k,)] for k in range(5)], m


def part_validate():
    print("\n=== Part 2: brackets contain the control-variate MC truth; control: swapped orientation must fail ===")
    rng = np.random.default_rng(5)
    for T, t, q2 in ((8, 7, 26.1), (32, 31, 26.1), (8, 2, 26.1)):
        tru, se, raw, m = mc_truth(T, t, q2, 2_000_000 if not QUICK else 100_000, rng)
        for K in (3, 4, 5):
            lo, up = brackets_from_moments(raw + [0.0] * 3, m, K) if K < 5 else brackets_from_moments(
                [Joint(q2 / D ** 2 * centering(R_of(cov_C(T)), [t + 1])[0][0], [t + 1]).mom2(R_of(cov_C(T))[:t + 1, :t + 1], (k,)) for k in range(6)], m, K)
            check(f"T={T} t={t} q2={q2} K={K}: Gauss <= truth <= Radau", lo - 4 * se <= tru <= up + 4 * se,
                  f"{lo:.10f} <= {tru:.10f} (+-{se:.1e}) <= {up:.10f}")
        # controls: the orientation matters -- Gauss_2 is NOT an upper bound and Radau_1 is NOT a lower bound
        lo, up = brackets_from_moments(raw, m, 3)
        check(f"T={T} t={t}: control 'Gauss_2 is an upper bound' must FAIL (truth - Gauss > 5 se)", tru - lo > 5 * se,
              f"truth - Gauss = {tru - lo:.2e}, se {se:.1e}")
        check(f"T={T} t={t}: control 'Radau_1 is a lower bound' must FAIL (Radau - truth > 5 se)", up - tru > 5 * se,
              f"Radau - truth = {up - tru:.2e}, se {se:.1e}")


def part_integrated():
    print("\n=== Part 3: integrated over |q| (chi_8 quadrature): same-row widths / Omega_tt, Stieltjes vs idea 1 ===")
    U = 9.0
    for T in (8, 32):
        R = R_of(cov_C(T))
        rows = []
        for t in range(1, T):
            p = t + 1
            K_ = centering(R, [p])[0][0]
            u, w, tail = chi_nodes(24, U)
            s = R[t, t] * u ** 2 / D ** 2
            Sig = s[:, None, None] * K_[None]
            mom = batch_moments(Sig, [p], 0, 0, R[:p, :p], [(k,) for k in range(6)])
            m = (np.exp(np.diagonal(Sig, axis1=1, axis2=2) / 2) / p).sum(1)
            res = {}
            for K in (2, 3, 4, 5):
                lt, ut_ = bracket_same(mom, m, 2, K - K % 2)
                br = np.array([brackets_from_moments([mom[(k,)][i] for k in range(K + 1)], m[i], K) or (lt[i], ut_[i]) for i in range(len(u))])
                br = np.clip(br, 0, R[:p, :p].max())
                res[f"S{K}"] = (w @ br[:, 0], w @ br[:, 1] + tail * R[:p, :p].max())
            for n in (2, 4):
                lo, up = bracket_same(mom, m, 2, n)
                res[f"F{n}"] = (w @ np.clip(lo, 0, 1), w @ np.clip(up, 0, 1) + tail)
            rows.append((t, res))
        print(f"   T={T}: max over rows of width/Omega_tt (and median)")
        for key in ("F2", "S2", "S3", "F4", "S4", "S5"):
            r_ = np.array([(r[key][1] - r[key][0]) / r[key][0] for _, r in rows])
            print(f"      {key}: max {r_.max():.3e} (row {rows[int(np.argmax(r_))][0]}), median {np.median(r_):.3e}")
        lo_all = max(max(r[k][0] for k in r) for _, r in rows[-1:])
        up_all = min(min(r[k][1] for k in r) for _, r in rows[-1:])
        check(f"T={T}: all brackets of the last row overlap (consistent)", lo_all <= up_all + 1e-15, f"max lower {lo_all:.10f}, min upper {up_all:.10f}")


def part_stall():
    print("\n=== Part 4: where the brackets stall (indeterminate moment problem); mpmath, 60 digits ===")
    mp.mp.dps = 60
    for p, s in ((2, 0.125), (2, 1.0), (2, 4.0), (3, 1.0), (3, 4.0)):
        R = R_of(cov_C(8))[:p, :p]
        K_ = centering(R_of(cov_C(8)), [p])[0][0]
        Sig = mp.matrix((s * K_).tolist())
        a = mp.mpf(1) / p
        Rm = mp.matrix(R.tolist())
        Kmax = 30 if not QUICK else 12
        raw = []
        for k in range(Kmax + 1):
            ii, cc = multisets(p, k)
            tot = mp.mpf(0)
            for row, c in zip(ii, cc):
                for u in range(p):
                    for v in range(p):
                        idx = list(row) + [u, v]
                        ex = mp.mpf(0)
                        for i in idx:
                            for j in idx:
                                ex += Sig[i, j]
                        tot += mp.mpf(int(round(c))) * a ** (k + 2) * Rm[u, v] * mp.e ** (ex / 2)
            raw.append(tot)
        m = sum(a * mp.e ** (Sig[u, u] / 2) for u in range(p))
        nu = [sum(mp.binomial(k, j) * raw[j] * (-m) ** (k - j) for j in range(k + 1)) for k in range(Kmax + 1)]
        sc = mp.sqrt(nu[2] / nu[0])
        mu = [nu[k] / sc ** k for k in range(Kmax + 1)]
        x0 = (1 - m) / sc
        widths = []
        for K in range(2, Kmax + 1):
            Ng, Nr = (K + 1) // 2, K // 2
            al, be = jacobi_from_moments(mu[:K + 1] + [mp.mpf(0)], max(Ng, Nr + 1))
            lo = mp_gauss(al, be, Ng, m, sc)
            up = mp_gauss(al, be, Nr, m, sc, fixed=x0)
            widths.append((K, up - lo, lo, up))
        line = ", ".join(f"K={K}: {mp.nstr(w_ / lo_, 3)}" for K, w_, lo_, _ in widths if K in (2, 4, 6, 8, 10, 14, 18, 22, 26, 30))
        print(f"   p={p} s={s} (|q|^2 = {s * D * D:.0f} at theta = 1): relative width {line}")
        ratios = [float(widths[i + 2][1] / widths[i][1]) for i in range(0, len(widths) - 2, 2)]
        print(f"      width ratio per +2 moments: {', '.join(f'{r:.3f}' for r in ratios)}")


def mp_gauss(alpha, beta, N, m, sc, fixed=None):
    if fixed is None:
        a, b = alpha[:N], beta[1:N]
    else:
        p0, p1 = mp.mpf(1), fixed - alpha[0]
        for k in range(1, N):
            p0, p1 = p1, (fixed - alpha[k]) * p1 - beta[k] * p0
        a = list(alpha[:N]) + [fixed - beta[N] * p0 / p1]
        b = beta[1:N + 1]
    n = len(a)
    Jm = mp.matrix(n, n)
    for i in range(n):
        Jm[i, i] = a[i]
        if i + 1 < n:
            Jm[i, i + 1] = Jm[i + 1, i] = mp.sqrt(b[i])
    E, Q = mp.eigsy(Jm)
    return beta[0] * sum(Q[0, i] ** 2 * (m + sc * E[i]) ** -2 for i in range(n))


def mp_moments(R, p, s, kmax):
    """E[num Z~^k], k <= kmax, in mpmath (same multiset formula, 50 digits)."""
    K_ = centering(R, [p])[0][0]
    Sig = [[mp.mpf(s) * mp.mpf(K_[i, j]) for j in range(p)] for i in range(p)]
    a = mp.mpf(1) / p
    out = []
    for k in range(kmax + 1):
        ii, cc = multisets(p, k)
        tot = mp.mpf(0)
        for row, c in zip(ii, cc):
            base = sum(Sig[i][j] for i in row for j in row)
            for u in range(p):
                cu = sum(Sig[u][i] for i in row)
                for v in range(p):
                    ex = base + 2 * cu + 2 * sum(Sig[v][i] for i in row) + Sig[u][u] + Sig[v][v] + 2 * Sig[u][v]
                    tot += mp.mpf(int(round(c))) * a ** (k + 2) * mp.mpf(R[u, v]) * mp.e ** (ex / 2)
        out.append(tot)
    m = sum(a * mp.e ** (Sig[u][u] / 2) for u in range(p))
    return out, m


def part_roundoff():
    print("\n=== Part 5: float64 Stieltjes rules vs the same rules in 50-digit arithmetic ===")
    mp.mp.dps = 50
    R = R_of(cov_C(8))
    for p, q2 in ((8, 8.0), (8, 2.0), (8, 0.5), (4, 26.1)):
        s = q2 / D ** 2
        raw, m = mp_moments(R, p, s, 5)
        J = Joint(s * centering(R, [p])[0][0], [p])
        raw64 = [J.mom2(R[:p, :p], (k,)) for k in range(6)]
        rel = max(abs(float(raw[k]) - raw64[k]) / float(raw[k]) for k in range(6))
        for K in (3, 4, 5):
            nu = [sum(mp.binomial(k, j) * raw[j] * (-m) ** (k - j) for j in range(k + 1)) for k in range(K + 1)]
            sc = mp.sqrt(nu[2] / nu[0])
            mu = [nu[k] / sc ** k for k in range(K + 1)]
            Ng, Nr = (K + 1) // 2, K // 2
            al, be = jacobi_from_moments(mu + [mp.mpf(0)], max(Ng, Nr + 1))
            lo, up = mp_gauss(al, be, Ng, m, sc), mp_gauss(al, be, Nr, m, sc, fixed=(1 - m) / sc)
            b64 = brackets_from_moments(raw64, float(m), K)
            if b64 is None:
                print(f"   p={p} q2={q2} K={K}: float64 rule declined (round-off guard); exact width {mp.nstr(up - lo, 3)}")
                continue
            err = max(abs(b64[0] - float(lo)), abs(b64[1] - float(up)))
            print(f"   p={p} q2={q2} K={K}: moments rel. err {rel:.1e}; |float64 - exact| {err:.2e} vs width {float(up - lo):.2e}")
            check(f"p={p} q2={q2} K={K}: float64 round-off < 1% of the bracket width", err < 0.01 * float(up - lo), f"{err:.2e} vs {float(up - lo):.2e}")


if __name__ == "__main__":
    part_compare()
    part_validate()
    part_integrated()
    part_stall()
    part_roundoff()
    summary()
