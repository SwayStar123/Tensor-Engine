"""p127 sections 7-8: block-0 exact contractions, Gamma-Laplace, RoPE. Usage: python block0.py [sections]"""
import math
import sys
import time
import numpy as np
from scipy import special, stats, integrate
from common import check, summary
from b0lib import (compositions, eq71, direct26, gf_moment, gf_forward, gf_bivariate, poslevel, gh, ugrid,
                   outer_same, outer_wishart, outer_indep, laplace, row_weights, mc, rope_laplace, rot_keys, SQ2)

SECS = sys.argv[1:] or ['1', '2', '3', '4', '5', '6']
rng = np.random.default_rng(127)


def zs(a, b, se):
    return (a - b) / se


# ===================== 1. (7.1) vs (2.6), counts =====================
if '1' in SECS:
    print('== 1. (7.1) vs direct (2.6) ==')
    worst, worst_ctrl, worst_c, ctrl_c = 0.0, np.inf, 0.0, np.inf
    for T in range(3, 7):
        for k in range(0, 5):
            A = rng.standard_normal((T, T))
            Sig = A @ A.T
            Sig *= 0.4 / np.mean(np.diag(Sig))
            a = rng.dirichlet(np.ones(T))
            R = rng.standard_normal((T, T))
            R = R + R.T
            if T ** (k + 2) <= 50000:
                Md = direct26(Sig, a, k)
                M71 = eq71(Sig, a, k)
                rel = np.abs(M71 - Md).max() / np.abs(Md).max()
                worst = max(worst, rel)
                relc = np.abs(eq71(Sig, a, k, drop_diag=True) - Md).max() / np.abs(Md).max()
                worst_ctrl = min(worst_ctrl, relc if k + 2 >= 2 else np.inf)
                con_d = np.sum(R * Md)
            else:
                con_d = None
            c71 = eq71(Sig, a, k, R=R)
            if con_d is not None:
                worst_c = max(worst_c, abs(c71 - con_d) / abs(con_d))
                ctrl_c = min(ctrl_c, abs(eq71(Sig, a, k, R=R, drop_diag=True) - con_d) / abs(con_d))
            print(f'  T={T} k={k} states={len(compositions(T, k + 2))} contraction={c71:.10g} direct={con_d}')
    check('(7.1) matrix == direct (2.6) tuple sum, T=3..6, k=0..4 (where T^(k+2)<=5e4)', worst < 1e-11,
          f'max rel err {worst:.2e}')
    check('(7.1) contraction r^T R r - sum R_ii r_i == <R, direct>', worst_c < 1e-11, f'max rel err {worst_c:.2e}')
    check('control: drop -diag r fires', worst_ctrl > 1e-3 and ctrl_c > 1e-4,
          f'min rel err matrix {worst_ctrl:.3f}, contraction {ctrl_c:.3f}')
    # MC independent sanity (T=4, k=2)
    T, k = 4, 2
    A = rng.standard_normal((T, T))
    Sig = A @ A.T
    Sig *= 0.3 / np.mean(np.diag(Sig))
    a = rng.dirichlet(np.ones(T))
    Lc = np.linalg.cholesky(Sig)
    n = 4 * 10**6
    acc, acc2 = np.zeros((T, T)), np.zeros((T, T))
    for _ in range(4):
        h = rng.standard_normal((n // 4, T)) @ Lc.T
        y = a * np.exp(h)
        Z = y.sum(1)
        X = y[:, :, None] * y[:, None, :] * (Z ** k)[:, None, None]
        acc += X.sum(0)
        acc2 += (X ** 2).sum(0)
    mu = acc / n
    se = np.sqrt((acc2 / n - mu ** 2) / n)
    zmax = np.abs((eq71(Sig, a, k) - mu) / se).max()
    check('(7.1) vs MC 4e6 (T=4,k=2), all 16 entries within 4 se', zmax < 4, f'max |z| = {zmax:.2f}')
    # state counts
    for T, D in [(3, 2), (5, 4), (6, 6), (8, 5)]:
        assert len(compositions(T, D)) == math.comb(T + D - 1, D)
    check('enumerated occupancy count == C(T+D-1,D) (4 cases)', True, 'exact')
    quoted = {(4, 32): 52360, (4, 256): 183181376, (6, 32): 2324784, (6, 256): 414356272512,
              (8, 32): 61523748, (8, 256): 509850594887712, (10, 32): 1121099408, (10, 256): 396323862426048128}
    bad = []
    for (D, T), v in quoted.items():
        val = math.comb(T + D - 1, D)
        print(f'  D={D} T={T}: C(T+D-1,D)={val}  quoted={v}  {"OK" if val == v else "MISMATCH"}')
        if val != v:
            bad.append((D, T, val, v))
    check('state-count table (8 quoted numbers)', not bad, f'mismatches {bad}')
    hs = all(sum(math.comb(t + D - 1, D) for t in range(1, T + 1)) == math.comb(T + D, D + 1)
             for T in range(1, 300) for D in range(0, 13))
    check('sum_t C(t+D-1,D) == C(T+D,D+1) for T<300, D<=12', hs, 'exact integer identity')
    q8 = {32: 273438880, 256: 14955617450039552}
    got = {T: math.comb(T + 8, 9) for T in q8}
    check('prefix totals at D=8 (273,438,880 ; 14,955,617,450,039,552)', got == q8, f'{got}')

# ===================== 2. theta=0 and stopping rule =====================
if '2' in SECS:
    print('== 2. section 7.2 ==')
    T = 9
    Om = np.zeros((T, T))
    for t in range(1, T + 1):
        for s in range(1, T + 1):
            pt = np.r_[np.full(t, 1 / t), np.zeros(T - t)]
            ps = np.r_[np.full(s, 1 / s), np.zeros(T - s)]
            Om[t - 1, s - 1] = pt @ ps
    ref = 1.0 / np.maximum.outer(np.arange(1, T + 1), np.arange(1, T + 1))
    check('Omega_0,ts = 1/max(t,s) (distinct tokens, theta=0)', np.abs(Om - ref).max() < 1e-15,
          f'max err {np.abs(Om - ref).max():.1e}')
    toe = max(abs(Om[i, i + 1] - Om[0, 1]) for i in range(T - 1))
    check('Omega_0 is not Toeplitz (diagonal constant fails)', toe > 0.1, f'|Om_12 - Om_89| etc max {toe:.3f}')
    # theta=0 MC through the brute-force sampler (sanity of sampler)
    rows, mean, se, _, _ = mc(['abcde'], n=2000, theta=0.0)
    check('sampler at theta=0 reproduces 1/max(t,s)', np.abs(mean - ref[:5, :5]).max() < 1e-12,
          f'max err {np.abs(mean - ref[:5, :5]).max():.1e}')
    viol, ctrl_fire, tight = 0, 0, 0.0
    for trial in range(4000):
        Mz = rng.standard_normal((6, 6))
        Om = Mz + Mz.T
        E = rng.standard_normal((6, 6))
        E = E + E.T
        if trial % 2 == 0:
            E = Om.copy()  # aligned worst case
        E /= np.linalg.norm(E, 2)
        tau = [1e-3, 0.05, 0.5, 2.0][trial % 4]
        nO = np.linalg.norm(Om, 2)
        for e in np.linspace(0, 3 * tau * nO, 400):
            nh = np.linalg.norm(Om + e * E, 2)
            if e <= tau / (1 + tau) * nh + 1e-15:
                if e > tau * nO * (1 + 1e-12):
                    viol += 1
                tight = max(tight, e / (tau * nO))
            if e <= tau * nh and e > tau * nO * (1 + 1e-9):
                ctrl_fire += 1
    check('stopping rule e <= tau/(1+tau)||Om_hat|| => e <= tau||Om|| (4000 trials incl. aligned worst case)',
          viol == 0, f'violations {viol}; max e/(tau||Om||) admitted {tight:.4f} (1 = tight)')
    check('control: naive e <= tau||Om_hat|| admits e > tau||Om|| (fires)', ctrl_fire > 0, f'{ctrl_fire} admissions')

# ===================== 3. (7.2) generating function =====================
if '3' in SECS:
    print('== 3. (7.2) generating function ==')
    cases = [('aaabc', [0.05, 0.3]), ('aaaaabbc', [0.1, 0.6]), ('abab', [0.2, 1.0]), ('abcab', [0.3])]
    worst, worstF, ctrl_ind = 0.0, 0.0, np.inf
    for seq, s2s in cases:
        toks = sorted(set(seq))
        w = [seq.count(c) / len(seq) for c in toks]
        for s2 in s2s:
            for k in range(0, 5):
                for beta in ([0] * len(toks), [2] + [0] * (len(toks) - 1), [1, 1] + [0] * (len(toks) - 2),
                             [0, 1] + [0] * (len(toks) - 2)):
                    gfv = gf_moment(w, beta, k, s2)
                    pl = poslevel([seq], np.array([[s2]]), [dict(zip(toks, beta))], [k])
                    worst = max(worst, abs(gfv - pl) / pl)
                    if sum(beta) == 2 and k >= 1:
                        # control: repeats as independent tokens
                        wi = [1 / len(seq)] * len(seq)
                        bi = [0] * len(seq)
                        bi[seq.index(toks[0])] = beta[0]
                        bi[seq.index(toks[1])] += beta[1]
                        ctrl_ind = min(ctrl_ind, abs(gf_moment(wi, bi, k, s2) - pl) / pl)
                F2 = gf_forward(w, k, s2)
                Fd = sum(w[c] ** 2 * gf_moment(w, [2 if i == c else 0 for i in range(len(w))], k, s2)
                         for c in range(len(w)))
                worstF = max(worstF, abs(F2 - Fd) / Fd)
    check('(7.2) == position-level (2.6) on (3,1,1),(5,2,1),abab,abcab, k=0..4, 4 beta marks', worst < 1e-11,
          f'max rel err {worst:.2e}')
    check('two-polynomial trick == sum_c w_c^2 E[Y_c^2 Z^k]', worstF < 1e-12, f'max rel err {worstF:.2e}')
    check('control: repeats as independent tokens fires', ctrl_ind > 1e-3, f'min rel err {ctrl_ind:.4f}')
    # MC (conditional on s): G_c iid N(0,s2)
    n = 8 * 10**6
    zmax = 0.0
    for seq, s2 in [('aaabc', 0.15), ('aaaaabbc', 0.1), ('abab', 0.2)]:  # light enough tails for MC
        toks = sorted(set(seq))
        w = np.array([seq.count(c) / len(seq) for c in toks])
        acc = {}
        for _ in range(8):
            G = math.sqrt(s2) * rng.standard_normal((n // 8, len(toks)))
            Y = np.exp(G - G @ w[:, None])
            Z = Y @ w
            for k in range(0, 5):
                for bi, beta in enumerate(([2] + [0] * (len(toks) - 1), [1, 1] + [0] * (len(toks) - 2))):
                    v = np.prod(Y ** np.array(beta), 1) * Z ** k
                    a = acc.setdefault((k, bi), [0.0, 0.0])
                    a[0] += v.sum()
                    a[1] += (v ** 2).sum()
                vF = (w ** 2 * Y ** 2).sum(1) * Z ** k
                a = acc.setdefault((k, 'F'), [0.0, 0.0])
                a[0] += vF.sum()
                a[1] += (vF ** 2).sum()
        for (k, bi), (s1_, s2_) in acc.items():
            mu = s1_ / n
            se = math.sqrt(max(s2_ / n - mu ** 2, 0.0) / n)
            if bi == 'F':
                ex = gf_forward(list(w), k, s2)
            else:
                beta = ([2] + [0] * (len(toks) - 1), [1, 1] + [0] * (len(toks) - 2))[bi]
                ex = gf_moment(list(w), beta, k, s2)
            zmax = max(zmax, abs(ex - mu) / se) if se > 0 else max(zmax, 0.0 if abs(ex - mu) < 1e-12 else np.inf)
        print(f'  {seq} s2={s2}: e.g. k=4 F: exact {gf_forward(list(w), 4, s2):.6f} MC {acc[(4, "F")][0] / n:.6f}')
    check('(7.2) and two-poly vs MC 8e6 (3 seqs x k=0..4 x 3 numerators)', zmax < 4, f'max |z| {zmax:.2f}')
    # bivariate cross-row: rows abcab(t=5, q=b) and abd (t=3, q=d), batch-shared tokens a,b
    zb, worstB, ctrl_tens = 0.0, 0.0, np.inf
    for name, r1, r2, S in [('distinct q', 'abcab', 'abd', None), ('same q', 'abcab', 'ab', 'same'),
                            ('same seq', 'abca', 'abcab', None)]:
        toks = sorted(set(r1 + r2))
        w1 = [r1.count(c) / len(r1) for c in toks]
        w2 = [r2.count(c) / len(r2) for c in toks]
        if S == 'same':
            qv = rng.standard_normal(8)
            S = np.full((2, 2), qv @ qv / 64 * 2.0)
        else:
            qv = rng.standard_normal((2, 8))
            S = qv @ qv.T / 64 * 2.0
        b1 = [1 if c == 'a' else 0 for c in toks]
        b2 = [1 if c == 'a' else 0 for c in toks]
        Lc = np.linalg.cholesky(S + 1e-14 * np.eye(2))
        n = 4 * 10**6
        Gs = [(rng.standard_normal((n, len(toks), 2)) @ Lc.T) for _ in range(1)]
        G = Gs[0]
        Y1 = np.exp(G[..., 0] - G[..., 0] @ np.array(w1)[:, None])
        Y2 = np.exp(G[..., 1] - G[..., 1] @ np.array(w2)[:, None])
        Z1, Z2 = Y1 @ np.array(w1), Y2 @ np.array(w2)
        ia = toks.index('a')
        for k1 in range(0, 4):
            for k2 in range(0, 4):
                dp = gf_bivariate(w1, w2, b1, b2, k1, k2, S)
                pl = poslevel([r1, r2], S, [{'a': 1}, {'a': 1}], [k1, k2])
                worstB = max(worstB, abs(dp - pl) / pl)
                v = Y1[:, ia] * Y2[:, ia] * Z1 ** k1 * Z2 ** k2
                zb = max(zb, abs(dp - v.mean()) / (v.std() / math.sqrt(n)))
                St = S.copy()
                St[0, 1] = St[1, 0] = 0
                if k1 + k2 >= 1:
                    ctrl_tens = min(ctrl_tens, abs(gf_bivariate(w1, w2, b1, b2, k1, k2, St) - pl) / pl)
        print(f'  bivariate {name}: k=(3,3) DP {gf_bivariate(w1, w2, b1, b2, 3, 3, S):.6f} pos-level '
              f'{poslevel([r1, r2], S, [{"a": 1}, {"a": 1}], [3, 3]):.6f}')
    check('bivariate DP == position-level (2.6), 3 row pairs (cross-batch, same q, same seq), k1,k2<=3',
          worstB < 1e-11, f'max rel err {worstB:.2e}')
    check('bivariate DP vs MC 4e6 (48 moments)', zb < 4, f'max |z| {zb:.2f}')
    check('control: tensorised rows (S12=0) fires', ctrl_tens > 1e-3, f'min rel err {ctrl_tens:.4f}')

# ===================== 5. tail bounds, truncation, Gauss-Legendre =====================
if '5' in SECS:
    print('== 5. (8.4), (8.5), truncation, Gauss-Legendre, chi_8 tail ==')
    x, wx = gh(80)

    def Lfun(lam, wc, beta, s2):
        s = math.sqrt(s2)
        H = beta * s2 + SQ2 * s * x
        return math.exp(0.5 * beta ** 2 * s2) * (np.exp(-np.multiply.outer(lam, wc * np.exp(H))) @ wx)

    def integrand(lam, w, s2, r=2):
        """lam^{r-1} sum_c w_c^2 L_c(2) prod_{b!=c} L_b(0) / Gamma(r) (Omega_ii integrand, r=2)."""
        L0 = [Lfun(lam, wc, 0.0, s2) for wc in w]
        out = 0.0
        for c, wc in enumerate(w):
            p = wc ** 2 * Lfun(lam, wc, 2.0, s2)
            for b in range(len(w)):
                if b != c:
                    p = p * L0[b]
            out = out + p
        return lam ** (r - 1) * out / math.gamma(r)

    def piece(w, s2, lo, hi):
        u = np.linspace(math.log(lo), math.log(hi), 6001)
        lam = np.exp(u)
        return integrate.simpson(integrand(lam, w, s2) * lam, x=u)

    viol, ratios, ctrl = 0, [], 0
    for w in ([1.0], [0.4, 0.4, 0.2], [0.5, 0.25, 0.25]):
        for s2 in (0.1, 0.5, 1.0, 2.0):
            total = piece(w, s2, 1e-14, 1e6)
            for tau in (1e-3, 1e-2, 0.1, 0.5):
                om = piece(w, s2, 1e-14, tau)
                bd = tau ** 2 / 2 * math.exp(4 * s2 / 2)
                wrong = tau ** 2 / 2 * math.exp(2 * s2 / 2)
                viol += om > bd
                ctrl += om > wrong
                ratios.append(om / bd)
                if tau == 0.1:
                    print(f'  w={w} s2={s2} Omega_ii={total:.6f} lower omitted(tau=0.1)={om:.3e} bound={bd:.3e}')
    check('(8.4) lower Laplace tail <= K tau^r/r! e^{r^2 s^2/2} (3 rows x 4 s2 x 4 tau)', viol == 0,
          f'violations {viol}; omitted/bound in [{min(ratios):.3f}, {max(ratios):.3f}]')
    check('control (8.4) with e^{r s^2/2} instead of e^{r^2 s^2/2} fires', ctrl > 0, f'{ctrl} violations')
    viol, ratios, ctrl = 0, [], 0
    for w in ([1.0], [0.4, 0.4, 0.2], [0.5, 0.25, 0.25]):
        vav_f = sum(wc ** 2 for wc in w)
        for s2 in (0.1, 0.5, 1.0, 2.0):
            for U in (20.0, 100.0, 1000.0):
                om = piece(w, s2, U, 1e12)
                for z0 in (0.05, 0.3, 0.7, 0.95):
                    Qv = math.exp(-U * z0) * (1 + U * z0)
                    ph = stats.norm.cdf(math.log(z0) / math.sqrt(vav_f * s2)) if len(w) > 1 else \
                        stats.norm.cdf(math.log(z0) / math.sqrt(s2))
                    bd = Qv + ph
                    viol += om > bd * (1 + 1e-9)
                    ratios.append(om / bd)
                    ctrl += om > Qv
    check('(8.5) upper Laplace tail <= K[Q(r,U z0) + Phi(log z0/sqrt v_av)] (3x4x3x4 cases)', viol == 0,
          f'violations {viol}; omitted/bound in [{min(ratios):.2e}, {max(ratios):.3f}]')
    check('control (8.5) without the Phi term fires', ctrl > 0, f'{ctrl} violations')
    # Gaussian truncation of the tilted inner factor
    viol, ratios = 0, []
    for s2 in (0.1, 0.5, 1.5):
        for beta in (0.0, 2.0, 4.0):
            for lamw in (0.3, 3.0, 30.0):
                for A in (1.5, 2.5, 3.5):
                    s = math.sqrt(s2)
                    f = lambda xi: math.exp(-lamw * math.exp(beta * s2 + s * xi)) * stats.norm.pdf(xi)
                    full = integrate.quad(f, -40, 40, epsabs=1e-16, epsrel=1e-13, points=[0])[0]
                    tr = integrate.quad(f, -A, A, epsabs=1e-16, epsrel=1e-13)[0]
                    err = math.exp(beta ** 2 * s2 / 2) * (full - tr)
                    bd = 2 * 1 * math.exp(beta ** 2 * s2 / 2) * stats.norm.cdf(-A)
                    viol += err > bd
                    ratios.append(err / bd)
    # 2-D (rank 2) case
    for A in (1.5, 2.5):
        Lch = np.array([[0.6, 0], [0.3, 0.7]])
        b = np.array([1.0, 1.0])
        S = Lch @ Lch.T
        mvec = S @ b
        g = lambda x2, x1: math.exp(-2 * math.exp(mvec[0] + Lch[0, 0] * x1) - 1 * math.exp(
            mvec[1] + Lch[1, 0] * x1 + Lch[1, 1] * x2)) * stats.norm.pdf(x1) * stats.norm.pdf(x2)
        full = integrate.dblquad(g, -12, 12, -12, 12, epsabs=1e-13)[0]
        tr = integrate.dblquad(g, -A, A, -A, A, epsabs=1e-13)[0]
        err = math.exp(b @ S @ b / 2) * (full - tr)
        bd = 2 * 2 * math.exp(b @ S @ b / 2) * stats.norm.cdf(-A)
        viol += err > bd
        ratios.append(err / bd)
    check('Gaussian truncation error <= 2 r_g e^{b^T S b/2} Phi(-A) (81 1-D + 2 rank-2 cases)', viol == 0,
          f'violations {viol}; err/bound in [{min(ratios):.2e}, {max(ratios):.3f}]')
    # Gauss-Legendre error constant: sandwich with inf/sup of f^(2q)
    ok, worst = True, []
    for (fname, f, a, b, d2q) in [('exp', np.exp, 0.0, 1.0, lambda q, xx: np.exp(xx)),
                                  ('exp[0,2]', np.exp, 0.0, 2.0, lambda q, xx: np.exp(xx)),
                                  ('1/(1+x)', lambda xx: 1 / (1 + xx), 0.0, 1.0,
                                   lambda q, xx: math.factorial(2 * q) / (1 + xx) ** (2 * q + 1))]:
        for q in range(1, 8):
            xg, wg = np.polynomial.legendre.leggauss(q)
            approx = (b - a) / 2 * (wg @ f((b - a) / 2 * xg + (a + b) / 2))
            exact = {'exp': math.e - 1, 'exp[0,2]': math.exp(2) - 1, '1/(1+x)': math.log(2)}[fname]
            err = exact - approx
            C = (b - a) ** (2 * q + 1) * math.factorial(q) ** 4 / ((2 * q + 1) * math.factorial(2 * q) ** 3)
            grid = np.linspace(a, b, 2001)
            dv = d2q(q, grid)
            lo, hi = C * dv.min(), C * dv.max()
            inside = lo * (1 - 1e-9) <= err <= hi * (1 + 1e-9)
            if abs(err) > 1e-12 and not inside:  # below that, float64 roundoff dominates
                ok = False
            worst.append((fname, q, err / hi))
    check('Gauss-Legendre error = C f^(2q)(xi): err in [C inf, C sup] (3 functions, q=1..7 where err>1e-12)', ok,
          'err/(C sup) e.g. ' + ', '.join(f'{n}/q{q}:{r:.3f}' for n, q, r in worst[:4]))
    C2 = lambda q: 2 * 1 * math.factorial(q) ** 4 / ((2 * q + 1) * math.factorial(2 * q) ** 3)
    xg, wg = np.polynomial.legendre.leggauss(3)
    err3 = math.e - 1 - 0.5 * (wg @ np.exp(0.5 * xg + 0.5))
    check('control: constant doubled (wrong) leaves the sandwich [C inf, C sup] (fires)', err3 < C2(3),
          f'err {err3:.3e} < 2C*inf {C2(3):.3e}')
    # chi_8 tail and (6.3)
    r = 8.0
    tail = math.exp(-r * r / 2) * (1 + r * r / 2 + r ** 4 / 8 + r ** 6 / 48)
    check('Pr(chi_8 > 8) formula & < 7.61e-11', abs(tail - stats.chi.sf(8, 8)) < 1e-20 and tail < 7.61e-11,
          f'{tail:.6e} vs scipy {stats.chi.sf(8, 8):.6e}')
    errs = []
    for p in (1, 2, 4, 6):
        for rr in (2.0, 4.0, 6.0):
            num = integrate.quad(lambda x_: x_ ** p * stats.chi.pdf(x_, 8), rr, 60, epsabs=1e-16)[0]
            fm = 2 ** (p / 2) * special.gammaincc((8 + p) / 2, rr * rr / 2) * special.gamma((8 + p) / 2) / 6.0
            errs.append(abs(num - fm) / num)
    check('(6.3) E[R^p 1{R>r}] = 2^{p/2} Gamma((8+p)/2, r^2/2)/Gamma(4)', max(errs) < 1e-9,
          f'max rel err {max(errs):.1e}')

# ===================== 4. Gamma-Laplace (8.1)-(8.3) vs brute-force MC =====================
QS = dict(same=dict(ng=60, ugr=(-24.0, 14.0, 0.4)), chol=dict(ng=20, ugr=(-18.0, 12.0, 0.5)))
QS_LO = dict(same=dict(ng=30, ugr=(-20.0, 12.0, 0.6)), chol=dict(ng=14, ugr=(-16.0, 11.0, 0.6)))


def setup(prefixes, betas_pos):
    """prefixes: list of row prefixes (J<=2); betas_pos: per row list of 1-based positions in the numerator."""
    toks = sorted(set(''.join(prefixes)))
    W = np.array([row_weights(p, toks) for p in prefixes])
    beta = np.zeros((len(prefixes), len(toks)))
    for i, pos in enumerate(betas_pos):
        for u in pos:
            beta[i, toks.index(prefixes[i][u - 1])] += 1
    return toks, W, beta


def evaluate(prefixes, terms, W, lo=False, tensorise=False, gamma_factor=True, theta=1.0):
    J = len(prefixes)
    if J == 1 or prefixes[0][-1] == prefixes[1][-1]:
        kind, outer = 'same', outer_same(24 if lo else 40)
        if tensorise and J == 2:
            kind, outer = 'chol', outer_indep(12, 12)
    else:
        kind = 'chol'
        outer = outer_indep(12, 12) if tensorise else (outer_wishart(9, 9, 9) if lo else outer_wishart(12, 12, 12))
    q = dict((QS_LO if lo else QS)[kind])
    if theta != 1.0:
        outer = (outer[0] * (theta ** 2 if kind == 'same' else theta), outer[1])
        q['ugr'] = (q['ugr'][0], q['ugr'][1] + 8.0, q['ugr'][2])
        q['ng'] = int(q['ng'] * 1.5)
    return laplace(terms, W, kind, outer, gamma_factor=gamma_factor, **q)


def omega_lap(seqs, r1, r2, **kw):
    p1, p2 = seqs[r1[0]][:r1[1]], seqs[r2[0]][:r2[1]]
    if r1 == r2:
        toks, W, _ = setup([p1], [[]])
        terms = [(W[0, c] ** 2, np.eye(len(toks))[c][None, :] * 2, [2]) for c in range(len(toks))]
        return evaluate([p1], terms, W, **kw)
    toks, W, _ = setup([p1, p2], [[], []])
    terms = [(W[0, c] * W[1, c], np.vstack([np.eye(len(toks))[c]] * 2), [1, 1]) for c in range(len(toks))
             if W[0, c] * W[1, c] > 0]
    return evaluate([p1, p2], terms, W, **kw)


def mono_lap(seqs, mono, **kw):  # noqa
    rows = sorted(set(r for r, _ in mono))
    prefixes = [seqs[b][:t] for b, t in rows]
    pos = [[u for r, u in mono if r == rr] for rr in rows]
    toks, W, beta = setup(prefixes, pos)
    rr = [len(p) for p in pos]
    coef = np.prod([1.0 / len(prefixes[i]) ** rr[i] for i in range(len(rows))])
    return evaluate(prefixes, [(coef, beta, rr)], W, **kw)


if '4' in SECS:
    print('== 4. Gamma-Laplace vs MC ==')
    N_MC = 12 * 10**6
    batches = {
        'abcab|abd': (['abcab', 'abd'],
                      [((0, 5), (0, 5)), ((1, 3), (1, 3)), ((0, 4), (0, 5)), ((0, 5), (1, 2)), ((0, 5), (1, 3)),
                       ((0, 1), (0, 4)), ((0, 3), (1, 3))],
                      [(((0, 5), 1), ((0, 5), 4), ((0, 5), 2), ((0, 5), 3)),
                       (((0, 5), 1), ((0, 5), 2), ((1, 3), 1), ((1, 3), 3)),
                       (((0, 5), 1), ((0, 5), 5), ((1, 2), 2), ((1, 2), 2)),
                       (((0, 4), 1), ((0, 4), 3), ((0, 5), 2), ((0, 5), 5))]),
        'abcab|aaab': (['abcab', 'aaab'],
                       [((1, 4), (1, 4)), ((0, 5), (1, 4)), ((0, 3), (1, 4)), ((0, 4), (1, 4))],
                       [(((1, 4), 1), ((1, 4), 1), ((1, 4), 4), ((1, 4), 4)),
                        (((0, 5), 2), ((0, 5), 4), ((1, 4), 3), ((1, 4), 4)),
                        (((0, 3), 1), ((0, 3), 3), ((1, 4), 1), ((1, 4), 4))]),
    }
    zall, qerr, ctrl = [], [], {}
    for name, (seqs, pairs, monos) in batches.items():
        t0 = time.time()
        rows, mean, se, mm, mse = mc(seqs, monos, n=N_MC, seed=hash(name) % 1000)
        print(f'  MC {name}: {N_MC:.1e} samples, {time.time() - t0:.0f}s')
        ri = {r: i for i, r in enumerate(rows)}
        for (r1, r2) in pairs:
            t0 = time.time()
            v = omega_lap(seqs, r1, r2)
            vlo = omega_lap(seqs, r1, r2, lo=True)
            m_, s_ = mean[ri[r1], ri[r2]], se[ri[r1], ri[r2]]
            z = zs(v, m_, s_)
            zall.append(z)
            qerr.append(abs(v - vlo) / s_)
            print(f'  Omega{r1}{r2}: Laplace {v:.10f} (lo-nodes diff {abs(v - vlo):.1e}) MC {m_:.7f} se {s_:.1e} '
                  f'z {z:+.2f} [{time.time() - t0:.1f}s]')
        for mi, mono in enumerate(monos):
            v = mono_lap(seqs, mono)
            vlo = mono_lap(seqs, mono, lo=True)
            z = zs(v, mm[mi], mse[mi])
            zall.append(z)
            qerr.append(abs(v - vlo) / mse[mi])
            print(f'  E[{"*".join(f"p{r}{u}" for r, u in mono)}]: Laplace {v:.6e} MC {mm[mi]:.6e} '
                  f'se {mse[mi]:.1e} z {z:+.2f}')
        if name == 'abcab|abd':
            # controls on this batch
            p = 'abcab'
            toks, W, _ = setup([p], [[]])
            terms = [(W[0, c] ** 2, np.eye(3)[c][None, :] * 2, [2]) for c in range(3)]
            v = evaluate([p], terms, W, gamma_factor=False)
            ctrl['drop lam^{r-1}/Gamma(r) (Omega_55)'] = zs(v, mean[ri[(0, 5)], ri[(0, 5)]], se[ri[(0, 5)], ri[(0, 5)]])
            v = mono_lap(seqs, monos[0], gamma_factor=False)
            ctrl['drop lam^{r-1}/Gamma(r) (r=4 monomial)'] = zs(v, mm[0], mse[0])
            # repeats as independent keys: positions as tokens, value Gram still token identity
            Wp = np.full((1, 5), 0.2)
            terms = []
            for c in 'abc':
                occ = [u for u in range(5) if p[u] == c]
                for a_ in occ:
                    for b_ in occ:
                        bb = np.zeros((1, 5))
                        bb[0, a_] += 1
                        bb[0, b_] += 1
                        terms.append((0.04, bb, [2]))
            v = laplace(terms, Wp, 'same', outer_same(40), **QS['same'])
            ctrl['repeats as independent keys (Omega_55)'] = zs(v, mean[ri[(0, 5)], ri[(0, 5)]], se[ri[(0, 5)], ri[(0, 5)]])
            for (r1, r2) in [((0, 5), (1, 3)), ((0, 5), (1, 2)), ((0, 4), (0, 5))]:
                v = omega_lap(seqs, r1, r2, tensorise=True)
                ctrl[f'tensorised rows Omega{r1}{r2}'] = zs(v, mean[ri[r1], ri[r2]], se[ri[r1], ri[r2]])
            v = mono_lap(seqs, monos[1], tensorise=True)
            ctrl['tensorised rows (cross-row monomial, distinct q)'] = zs(v, mm[1], mse[1])
    za = np.abs(zall)
    check(f'(8.1)-(8.3) Laplace vs MC ({len(zall)} quantities: Omega_ii, Omega_ij same/distinct q, '
          'cross-batch, 7 degree-4 monomials)', za.max() < 4, f'max |z| {za.max():.2f}, mean |z| {za.mean():.2f}')
    check('quadrature node-refinement differences < se/4', max(qerr) < 0.25, f'max |hi-lo|/se {max(qerr):.3f}')
    # theta = 3: cross-row coupling through shared keys with distinct queries is O(s^4); make it visible
    seqs = ['abcab', 'abd']
    monos3 = [(((0, 5), 1), ((0, 5), 2), ((1, 3), 1), ((1, 3), 3))]
    rows, mean, se, mm, mse = mc(seqs, monos3, n=4 * 10**6, seed=33, theta=3.0)
    ri = {r: i for i, r in enumerate(rows)}
    z3 = []
    for (r1, r2) in [((0, 5), (0, 5)), ((0, 5), (1, 3)), ((0, 4), (0, 5)), ((0, 3), (1, 3))]:
        v = omega_lap(seqs, r1, r2, theta=3.0)
        vlo = omega_lap(seqs, r1, r2, theta=3.0, lo=True)
        m_, s_ = mean[ri[r1], ri[r2]], se[ri[r1], ri[r2]]
        z3.append(zs(v, m_, s_))
        print(f'  theta=3 Omega{r1}{r2}: Laplace {v:.7f} (lo diff {abs(v - vlo):.1e}) MC {m_:.7f} se {s_:.1e} '
              f'z {z3[-1]:+.2f}')
        if r1 != r2:
            ctrl[f'theta=3 tensorised rows Omega{r1}{r2}'] = zs(omega_lap(seqs, r1, r2, theta=3.0, tensorise=True),
                                                                m_, s_)
    v = mono_lap(seqs, monos3[0], theta=3.0)
    z3.append(zs(v, mm[0], mse[0]))
    print(f'  theta=3 cross monomial: Laplace {v:.6e} MC {mm[0]:.6e} se {mse[0]:.1e} z {z3[-1]:+.2f}')
    ctrl['theta=3 tensorised rows (cross monomial)'] = zs(mono_lap(seqs, monos3[0], theta=3.0, tensorise=True),
                                                          mm[0], mse[0])
    check('theta=3 Laplace (incl. Wishart distinct-q) vs MC 4e6', max(abs(z) for z in z3) < 4,
          'z = ' + ', '.join(f'{z:+.2f}' for z in z3))
    for k_, z in ctrl.items():
        print(f'  control {k_}: z = {z:+.1f}')
    fired = {k_: abs(z) > 4 for k_, z in ctrl.items()}
    check('controls fire (|z|>4): ' + ', '.join(k_ for k_, f in fired.items() if f),
          sum(fired.values()) >= 4 and all(fired[k_] for k_ in fired if 'Gamma' in k_ or 'independent keys' in k_),
          'not fired: ' + (', '.join(k_ for k_, f in fired.items() if not f) or 'none'))
# ===================== 6. RoPE (section 8.5) =====================
OM_REAL = [10000 ** (-j / 4) for j in range(4)]
OM_LARGE = [2.0, 1.3, 0.7, 0.3]


def rope_cov_entries(q1, q2, offs, omega):
    """Covariance entries (x64) as functions of the two queries: same-row (q1,q1), (q2,q2) and cross (q1,q2) at
    relative offsets offs; Cov(q_a^T R_d k, q_b^T R_e k) = q_a^T R_{d-e} q_b."""
    out = []
    for qa, qb in ((q1, q1), (q2, q2), (q1, q2)):
        for d in offs:
            v = 0.0
            for j, w in enumerate(omega):
                c, s = math.cos(w * d), math.sin(w * d)
                a, b = qa[2 * j:2 * j + 2], qb[2 * j:2 * j + 2]
                v += a[0] * (c * b[0] - s * b[1]) + a[1] * (s * b[0] + c * b[1])
            out.append(v)
    return np.array(out)


if '6' in SECS:
    print('== 6. RoPE ==')
    # 6a covariance formula, conditional on q
    zmax, zctrl = 0.0, 0.0
    for omega in (OM_REAL, OM_LARGE):
        q = rng.standard_normal(8)
        k = rng.standard_normal((2 * 10**6, 8))
        t = 7
        G = {u: k @ rot_keys(np.eye(8), u - t, omega).T @ rot_keys(q, 0, omega) / 8 for u in range(1, t + 1)}
        # G_tu = (R_t q)^T R_u k / 8 = q^T R_{u-t} k / 8; rot_keys(eye) builds R_delta^T rows
        for (u, v) in [(1, 7), (2, 5), (3, 4), (6, 6), (1, 2)]:
            x_, y_ = G[u] - G[u].mean(), G[v] - G[v].mean()
            prod = x_ * y_
            cov, se = prod.mean(), prod.std() / math.sqrt(len(prod))
            rho = np.array([q[2 * j] ** 2 + q[2 * j + 1] ** 2 for j in range(4)])
            fml = (rho * np.cos(np.array(omega) * (u - v))).sum() / 64
            zmax = max(zmax, abs(cov - fml) / se)
            zctrl = max(zctrl, abs(cov - rho.sum() / 64) / se)
    check('RoPE Cov(G_iu,G_iv|q) = (1/64) sum_j ||q_j||^2 cos(w_j(u-v)) vs MC 2e6 (2 omega sets x 5 pairs)',
          zmax < 4, f'max |z| {zmax:.2f}')
    check('control: ignoring rotation (cov = ||q||^2/64) fires', zctrl > 10, f'max |z| {zctrl:.0f}')
    # 6b Omega with RoPE: Laplace (4 plane norms) vs brute-force MC
    seqs = ['aaab', 'abab', 'abcd']
    N_MC = 10**7
    res = {}
    for oname, omega in (('real', OM_REAL), ('large', OM_LARGE), ('none', None)):
        t0 = time.time()
        res[oname] = mc(seqs, n=N_MC, seed=11, omega=omega)
        print(f'  MC RoPE={oname}: {time.time() - t0:.0f}s')
    rows = res['real'][0]
    ri = {r: i for i, r in enumerate(rows)}
    zall, ctrl = [], {}
    for oname, omega in (('real', OM_REAL), ('large', OM_LARGE)):
        _, mean, se, _, _ = res[oname]
        for pref, r1, r2 in [(['aaab'], (0, 4), (0, 4)), (['abab'], (1, 4), (1, 4)), (['abcd'], (2, 4), (2, 4)),
                             (['ab', 'abab'], (1, 2), (1, 4)), (['abab', 'aaab'], (1, 4), (0, 4))]:
            t0 = time.time()
            v = rope_laplace(pref, omega, 'diag' if len(pref) == 1 else 'cross')
            vlo = rope_laplace(pref, omega, 'diag' if len(pref) == 1 else 'cross', n_plane=6, ng=10,
                               ugr=(-18.0, 12.0, 0.6))
            m_, s_ = mean[ri[r1], ri[r2]], se[ri[r1], ri[r2]]
            z = zs(v, m_, s_)
            zall.append(z)
            print(f'  RoPE={oname} Omega{r1}{r2} ({"|".join(pref)}): Laplace {v:.7f} (lo diff {abs(v - vlo):.1e}) '
                  f'MC {m_:.7f} se {s_:.1e} z {z:+.2f} [{time.time() - t0:.0f}s]')
            if pref == ['aaab']:
                toks, W, _ = setup(pref, [[]])
                terms = [(W[0, c] ** 2, np.eye(2)[c][None, :] * 2, [2]) for c in range(2)]
                ctrl[f'no-RoPE Laplace vs RoPE({oname}) MC, aaab'] = zs(evaluate(pref, terms, W), m_, s_)
            if pref == ['ab', 'abab']:
                ctrl[f'no-RoPE MC vs RoPE({oname}) MC, abab (2,4)'] = (res['none'][1][ri[r1], ri[r2]] - m_) / math.hypot(
                    s_, res['none'][2][ri[r1], ri[r2]])
    za = np.abs(zall)
    check('RoPE Laplace (4 plane norms, per-token Laplace factor) vs MC 1e7: Omega_tt aaab/abab/abcd, cross-row '
          'abab(2,4), cross-batch abab|aaab (4,4); real and large omega', za.max() < 4,
          f'max |z| {za.max():.2f} over {len(za)}')
    for k_, z in ctrl.items():
        print(f'  control {k_}: z = {z:+.1f}')
    check('controls: ignoring RoPE on repeated-token rows fires', all(abs(z) > 4 for z in ctrl.values()),
          ', '.join(f'{z:+.0f}' for z in ctrl.values()))
    # drop-out: all-distinct tokens
    toks, W, _ = setup(['abcd'], [[]])
    terms = [(W[0, c] ** 2, np.eye(4)[c][None, :] * 2, [2]) for c in range(4)]
    v0 = evaluate(['abcd'], terms, W)
    zd = []
    for oname in ('real', 'large', 'none'):
        _, mean, se, _, _ = res[oname]
        zd.append(zs(v0, mean[ri[(2, 4)], ri[(2, 4)]], se[ri[(2, 4)], ri[(2, 4)]]))
    toks, W, _ = setup(['abc', 'abcd'], [[], []])
    terms = [(W[0, c] * W[1, c], np.vstack([np.eye(4)[c]] * 2), [1, 1]) for c in range(4) if W[0, c] * W[1, c] > 0]
    v34 = evaluate(['abc', 'abcd'], terms, W)
    for oname in ('real', 'large'):
        _, mean, se, _, _ = res[oname]
        zd.append(zs(v34, mean[ri[(2, 3)], ri[(2, 4)]], se[ri[(2, 3)], ri[(2, 4)]]))
    check('all-distinct tokens: RoPE drops out (no-RoPE Laplace Omega_44 & Wishart Omega_34 of abcd vs RoPE MC)',
          max(abs(z) for z in zd) < 4, 'z = ' + ', '.join(f'{z:+.2f}' for z in zd) + f' (Omega_44 {v0:.6f}, Omega_34 {v34:.6f})')
    # 6c dimension table: Jacobian rank of q -> integrand covariances
    def jac_rank(f, x0, eps=1e-6):
        J = np.array([(f(x0 + eps * e) - f(x0 - eps * e)) / (2 * eps) for e in np.eye(len(x0))]).T
        sv = np.linalg.svd(J, compute_uv=False)
        return int((sv > 1e-7 * sv[0]).sum()), sv
    ranks = {}
    for oname, omega in (('real', OM_REAL), ('large', OM_LARGE)):
        x0 = rng.standard_normal(16)
        offs = list(range(-31, 32))
        ranks[(oname, 'two distinct q, many offsets')] = jac_rank(lambda z: rope_cov_entries(z[:8], z[8:], offs, omega), x0)[0]
        ranks[(oname, 'one row, many offsets')] = jac_rank(lambda z: rope_cov_entries(z[:8], z[:8], offs, omega)[:63], x0)[0]
        ranks[(oname, 'one row aaab (offsets 0..3)')] = jac_rank(
            lambda z: rope_cov_entries(z[:8], z[:8], [0, 1, 2], omega)[:3], x0)[0]
        ranks[(oname, 'no RoPE two q')] = jac_rank(lambda z: rope_cov_entries(z[:8], z[8:], [0], [0, 0, 0, 0]), x0)[0]
    for k_, v in ranks.items():
        print(f'  Jacobian rank {k_}: {v}')
    ok = all(ranks[(o, 'two distinct q, many offsets')] == 12 and ranks[(o, 'one row, many offsets')] == 4
             for o in ('real', 'large')) and ranks[('real', 'no RoPE two q')] == 3
    check('dimension table: generic outer dims 4 (one row) / 12 (two distinct q) with RoPE, 3 without', ok,
          f'{ranks}')
    # sufficiency: common per-plane rotation of both queries leaves all covariances unchanged; reflection does not
    q1, q2 = rng.standard_normal(8), rng.standard_normal(8)
    offs = list(range(-10, 11))
    base = rope_cov_entries(q1, q2, offs, OM_LARGE)
    Rq1, Rq2 = q1.copy(), q2.copy()
    Fq1, Fq2 = q1.copy(), q2.copy()
    for j in range(4):
        a = rng.uniform(0, 2 * math.pi)
        Rm = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        Rq1[2 * j:2 * j + 2] = Rm @ q1[2 * j:2 * j + 2]
        Rq2[2 * j:2 * j + 2] = Rm @ q2[2 * j:2 * j + 2]
    Fq1[1::2] *= -1
    Fq2[1::2] *= -1
    d_rot = np.abs(rope_cov_entries(Rq1, Rq2, offs, OM_LARGE) - base).max()
    d_ref = np.abs(rope_cov_entries(Fq1, Fq2, offs, OM_LARGE) - base).max()
    check('plane-wise (2 radii + signed relative angle) sufficient: common plane rotations invariant; '
          'reflection (sign of angle) changes integrand', d_rot < 1e-12 and d_ref > 1e-2,
          f'rotation change {d_rot:.1e}, reflection change {d_ref:.2f}')
    # key-factor rank: covariance of one token's occurrences
    kr = []
    for omega in (OM_REAL, OM_LARGE):
        dl = np.arange(12)
        q1, q2 = rng.standard_normal(8), rng.standard_normal(8)
        K1 = np.array([rot_keys(q1, -d, omega) for d in dl])  # rows: R_d^T q -> G = row . k
        K2 = np.vstack([K1, np.array([rot_keys(q2, -d, omega) for d in dl])])
        kr += [np.linalg.matrix_rank(K1, tol=1e-9), np.linalg.matrix_rank(K2, tol=1e-9)]
    check('key-factor rank with RoPE <= 8 and = 8 for 12 occurrences (one row / two rows)', kr == [8, 8, 8, 8],
          f'{kr}')
summary()
