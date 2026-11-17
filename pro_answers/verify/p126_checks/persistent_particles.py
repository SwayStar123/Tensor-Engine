"""P126 section 7 (persistent mean-field particles), numerical referee: (83)-(98).
1. exact discrete-seed-law test of (87)-(89), (93)-(96) (K = 3 atoms, depth 3, persistent nonlinear dynamics; E over multinomial counts);
2. the |mean| counterexample (84)/(85), the no-level-law claim, (98) on a Hoelder-eta mean functional;
3. persistent pre-norm-attention toy (LimitModel structure): 1/V expansion, fresh-chain comparison, coupled-particle multilevel, rough gate variant,
   Richardson vs coupled multilevel at equal work.
Blocks = heads of d coordinates (a head couples d coordinates, so the seed unit is a block); V = d * nb particles."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import itertools
import math
import time
import numpy as np
from scipy import special
SCALE = float(os.environ.get("P126_SCALE", "1"))                      # 1 = full run
from common import check, summary, A_of, attn_out, causal_mask, sqrtm_psd

# ======================= Part 1: exact discrete seed law =======================

K, LD = 3, 3
OM = 0.8 * np.array([[1.0, 0.7, -0.5, 0.4], [-0.8, 0.3, 0.9, -0.6], [0.5, -1.0, 0.2, 0.8]])     # atom k = seed (om0..om3)
W0 = np.array([0.5, 0.3, 0.2])


def Ufun(w, om=OM):
    """U(w): persistent nonlinear particle dynamics with atoms weighted by w (..., K); analytic in w."""
    X = np.broadcast_to(om[:, 0], w.shape).astype(complex if np.iscomplexobj(w) else float)
    for l in range(LD):
        m0 = (w * X).sum(-1, keepdims=True)
        m1 = (w * X * X).sum(-1, keepdims=True)
        X = X + 0.3 * np.tanh(X * m1 - m0) + 0.2 * om[:, l + 1] * np.sqrt(1 + m1)
    m0 = (w * X).sum(-1)
    m1 = (w * X * X).sum(-1)
    return np.log(1 + m1) + 0.5 * np.sin(2 * m0)


def cr(points, u, r, s=0.08, N=24):
    """r-th Taylor coefficient of t -> U(point + t u) at 0, via a Cauchy circle (spectral accuracy)."""
    nu = np.abs(u).max()
    if nu == 0:
        return np.zeros(len(points))
    rho = s / nu
    th = 2 * np.pi * np.arange(N) / N
    z = rho * np.exp(1j * th)
    f = Ufun(points[:, None, :] + z[None, :, None] * u[None, None, :])
    return ((f * np.exp(-1j * r * th)[None]).mean(1) / rho ** r).real


def Dmix(points, vs, **kw):
    """D^rU(point)[v1..vr] by polarization of the homogeneous r-forms."""
    r = len(vs)
    tot = np.zeros(len(points))
    for eps in itertools.product((1, -1), repeat=r):
        if eps[0] == -1:
            continue                                                    # eps -> -eps gives the same term
        u = sum(e * v for e, v in zip(eps, vs))
        tot += np.prod(eps) * cr(points, u, r, **kw)
    return 2 * tot / 2 ** r


XI = np.eye(K) - W0[None]                                               # rows xi_k = e_k - w


def coefficients(**kw):
    p = W0[None]
    Uw = Ufun(W0)
    D2 = np.array([Dmix(p, [XI[k]] * 2, **kw)[0] for k in range(K)])
    D3 = np.array([Dmix(p, [XI[k]] * 3, **kw)[0] for k in range(K)])
    D4 = np.array([[Dmix(p, [XI[k], XI[k], XI[l], XI[l]], **kw)[0] for l in range(K)] for k in range(K)])
    H = np.array([[Dmix(p, [XI[k], XI[l]], **kw)[0] for l in range(K)] for k in range(K)])
    c1 = 0.5 * W0 @ D2
    c2 = (W0 @ D3) / 6 + (W0 @ D4 @ W0) / 8
    return Uw, c1, c2, W0 @ D2, W0 @ H ** 2 @ W0, W0 @ D3, W0 @ D4 @ W0


def comps(V):
    a = np.arange(V + 1)
    c0, c1 = np.meshgrid(a, a, indexing="ij")
    m = c0 + c1 <= V
    return np.stack([c0[m], c1[m], V - c0[m] - c1[m]], 1)


def EU(V):
    c = comps(V)
    lp = special.gammaln(V + 1) - special.gammaln(c + 1).sum(1) + (c * np.log(W0)).sum(1)
    return (np.exp(lp) * Ufun(c / V)).sum()


def grid_simplex(step):
    n = int(round(1 / step))
    return np.array([[i, j, n - i - j] for i in range(n + 1) for j in range(n + 1 - i)], float) / n


def gamma_sup(r, step):
    pts = grid_simplex(step)
    best = 0.0
    for ms in itertools.combinations_with_replacement(range(K), r):
        d = np.abs(Dmix(pts, [XI[k] for k in ms]))
        best = max(best, d.max())
    return best


def run_part1():
    print("=" * 20, "Part 1: exact discrete seed law (K=3 atoms, depth 3, persistent nonlinear dynamics)")
    t0 = time.time()
    Uw, c1, c2, M2, EH2, ED3, ED4 = coefficients(s=0.04, N=32)
    Uw2, c1b, c2b, *_ = coefficients(s=0.1, N=24)
    check("derivative engine self-consistent (two Cauchy radii)", abs(c1 - c1b) < 1e-8 and abs(c2 - c2b) < 1e-7,
          f"c1 {c1:.10f} vs {c1b:.10f}; c2 {c2:.9f} vs {c2b:.9f}")
    print(f"   U(w) {Uw:.10f}; c1 = {c1:.8f}; c2 = {c2:.8f} (D3 part {ED3 / 6:.6f}, D4 part {ED4 / 8:.6f}); M2 {M2:.6f}, E H^2 {EH2:.6f}")
    # finite-difference cross-check of c1 by the exact V-sequence
    Vs = [3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
    EUs = {V: EU(V) for V in range(3, 257) if V in Vs or V in [v // 2 for v in Vs] or V in [2 * v for v in Vs if 2 * v <= 256]}
    bias = {V: EUs[V] - Uw for V in EUs}
    print("   V, V*(EU-U), V^2*(EU-U-c1/V), V^3*R_V:")
    R = {}
    for V in sorted(EUs):
        R[V] = bias[V] - c1 / V - c2 / V ** 2
        if V in Vs:
            print(f"     {V:4d} {V * bias[V]: .6f} {V ** 2 * (bias[V] - c1 / V): .6f} {V ** 3 * R[V]: .6f}")
    check("(87) V*(EU_V-U) -> c1", abs(256 * bias[256] - c1) < 0.05 * abs(c1) and abs(256 * bias[256] - c1) < abs(128 * bias[128] - c1),
          f"V=256: {256 * bias[256]:.6f} vs c1 {c1:.6f}")
    r256, r128 = 256 ** 2 * (bias[256] - c1 / 256), 128 ** 2 * (bias[128] - c1 / 128)
    c3 = 256 ** 3 * R[256]
    check("(88) V^2(EU_V-U-c1/V) -> c2 (error shrinks like c3/V)", abs(r256 - c2) < abs(r128 - c2) and abs((r256 - c2) / 256 ** -1 - c3) < 0.02 * abs(c3) + 0.05,
          f"V=128: {r128:.6f}, V=256: {r256:.6f}, c2 {c2:.6f}; (r-c2)*V = {(r256 - c2) * 256:.4f} vs V^3 R {c3:.4f}")
    V3R = {V: V ** 3 * R[V] for V in R}
    check("(87) V^3 R_V converges (|c3| finite)", abs(V3R[256] - V3R[128]) < 0.05 * abs(V3R[256]) and abs(V3R[192] - V3R[96]) < 0.1 * abs(V3R[192]),
          f"V^3R: V=96 {V3R[96]:.4f}, 128 {V3R[128]:.4f}, 192 {V3R[192]:.4f}, 256 {V3R[256]:.4f}")
    # controls
    for name, cw in (("1/4 instead of 1/8 on D4", (ED3 / 6 + ED4 / 4)), ("missing D3 term", ED4 / 8), ("1/2*D4 (wrong pairing weight)", ED3 / 6 + ED4 / 2)):
        res = {V: V ** 2 * (bias[V] - c1 / V - cw / V ** 2) for V in (128, 256)}
        off = c2 - cw
        check(f"control c2 with {name}: V^2-residual does not converge to it", abs(res[256]) > 0.5 * abs(off) and abs(res[256] - off) < 0.5 * abs(off),
              f"V^2*resid at V=128,256: {res[128]:.4f}, {res[256]:.4f} -> offset c2-c2_wrong = {off:.4f} (a converged residual would be ~0)")
    # Gamma_r over the simplex
    G = {}
    for r, st in ((4, 0.05), (5, 0.05), (6, 0.1)):
        G[r] = gamma_sup(r, st)
    G6f = gamma_sup(6, 0.05)
    G5c, G4c = gamma_sup(5, 0.1), gamma_sup(4, 0.1)
    print(f"   Gamma_r over the FULL simplex grid (step .05; r=6 step .1 {G[6]:.4g}, step .05 {G6f:.4g}; coarse r=5 {G5c:.4g}, r=4 {G4c:.4g})  [{time.time() - t0:.0f}s]")
    G[6] = max(G[6], G6f)
    # local version: mixtures within sup-distance 0.15 of w (what V>=64 empirical measures reach)
    def gamma_loc(r, rad, step=0.025):
        pts = grid_simplex(step)
        pts = pts[np.abs(pts - W0).max(1) <= rad]
        b = 0
        for ms in itertools.combinations_with_replacement(range(K), r):
            b = max(b, np.abs(Dmix(pts, [XI[k] for k in ms])).max())
        return b
    GL = {r: gamma_loc(r, 0.15) for r in (4, 5, 6)}
    B3 = G[4] / 6 + G[5] / 12 + G[6] / 48
    B3L = GL[4] / 6 + GL[5] / 12 + GL[6] / 48
    print(f"   Gamma full {[round(G[r]) for r in (4, 5, 6)]}, B3 = {B3:.4g}; Gamma local(|m-w|<=.15) {[round(GL[r]) for r in (4, 5, 6)]}, B3_local = {B3L:.4g}")
    worst = max(abs(R[V]) * V ** 3 for V in R if V >= 3)
    check("(89) |R_V| <= B3/V^3 for all computed V >= 3 (Gamma = numerical sup over simplex grid)", all(abs(R[V]) * V ** 3 <= B3 for V in R if V >= 3),
          f"max V^3|R_V| = {worst:.4g} vs B3 {B3:.4g}: looseness factor {B3 / worst:.0f}x (local-Gamma version {B3L / worst:.0f}x)")
    check("(89) with LOCAL Gamma (numerical, only |m-w|<=0.15) the bound would FAIL/hold?", True,
          f"max V^3|R_V| {worst:.4g} vs B3_local {B3L:.4g} -> {'holds' if worst <= B3L else 'violated (local sup is not enough, the full-simplex sup is required)'}")
    # Richardson
    Vr = [6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    rows = []
    for V in Vr:
        Rv = EUs[V // 2] / 3 - 2 * EUs[V] + 8 * EUs[2 * V] / 3 - Uw
        rows.append((V, Rv, V ** 3 * Rv))
    print("   Richardson V, bias, V^3 bias:", [(V, f"{b:.3e}", f"{x:.3f}") for V, b, x in rows])
    check("(93)/(94) Richardson |E R_V - U| <= 5 B3/V^3 (V = 6..128)", all(abs(b) * V ** 3 <= 5 * B3 for V, b, _ in rows),
          f"max V^3 |bias| = {max(abs(x) for *_, x in rows):.4g} vs 5B3 = {5 * B3:.4g}: loose by {5 * B3 / max(abs(x) for *_, x in rows):.0f}x")
    rb = {V: b for V, b, _ in rows}
    check("Richardson removes the V^-1, V^-2 terms: bias(R_V) falls like V^-3 (ratio bias(R_64)/bias(R_128) ~ 8)", 7 < rb[64] / rb[128] < 9.5,
          f"ratio {rb[64] / rb[128]:.3f}; R_64 bias {rb[64]:.3e} vs plain Q_128 bias {bias[128]:.3e} ({abs(bias[128] / rb[64]):.0f}x worse)")
    # (95)/(96) antithetic
    A = M2 ** 2 / 16 + EH2 / 8
    ns = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    out = {}
    tab = {}
    for n in ns:
        for m in (n, 2 * n):
            if m not in tab:
                c = comps(m)
                T = np.full((m + 1, m + 1), np.nan)
                u = Ufun(c / m)
                T[c[:, 0], c[:, 1]] = u
                lp = special.gammaln(m + 1) - special.gammaln(c + 1).sum(1) + (c * np.log(W0)).sum(1)
                tab[m] = (c, u, np.exp(lp), T)
        ca, ua, pa, _ = tab[n]
        Tf = tab[2 * n][3]
        s2 = s1 = 0.0
        for i in range(0, len(ca), 300):
            f0 = ca[i:i + 300, None, 0] + ca[None, :, 0]
            f1 = ca[i:i + 300, None, 1] + ca[None, :, 1]
            dl = Tf[f0, f1] - (ua[i:i + 300, None] + ua[None, :]) / 2
            w2 = pa[i:i + 300, None] * pa[None, :]
            s2 += (w2 * dl ** 2).sum()
            s1 += (w2 * dl).sum()
        EUn, EUn2 = (pa * ua).sum(), (pa * ua ** 2).sum()
        cf, uf, pf, _ = tab[2 * n]
        EUf, EUf2 = (pf * uf).sum(), (pf * uf ** 2).sum()
        ind = EUf2 - EUf * 2 * EUn + 0.25 * (2 * EUn2 + 2 * EUn ** 2)
        out[n] = (s2, s1, ind)
    print("   n, E Delta, n E Delta, E Delta^2, n^2 E Delta^2, (95) bound/E Delta^2 later, independent-coarse n*E Delta^2")
    for n in ns:
        s2, s1, ind = out[n]
        print(f"     {n:3d} {s1: .4e} {n * s1: .5f} {s2:.5e} {n * n * s2:.5f}  {n * ind:.5f}")
    nn = np.array(ns, float)
    v2 = np.array([out[n][0] for n in ns])
    vi = np.array([out[n][2] for n in ns])
    sl = np.polyfit(np.log(nn[-5:]), np.log(v2[-5:]), 1)[0]
    sli = np.polyfit(np.log(nn[-5:]), np.log(vi[-5:]), 1)[0]
    check("(95) E Delta^2 slope -2 (n = 12..64)", abs(sl + 2) < 0.1, f"slope {sl:.4f}")
    check("control: independent coarse systems give slope -1", abs(sli + 1) < 0.05, f"slope {sli:.4f}")
    check("E Delta = -c1/(2n)(1+O(1/n)): n E Delta -> -c1/2", abs(64 * out[64][1] + c1 / 2) < 0.03 * abs(c1), f"{64 * out[64][1]:.5f} vs {-c1 / 2:.5f}")
    # A from (96): fit n^2 E D^2 = A + a1/n + a2/n^2
    fits = {}
    for npar in (3, 4):
        X = np.vander(1 / nn[-7:], npar, increasing=True)
        fits[npar] = np.linalg.lstsq(X, (nn ** 2 * v2)[-7:], rcond=None)[0][0]
    Afit = fits[4]
    r64 = 64 ** 2 * out[64][0] / A
    check("(96) n^2 E Delta^2 -> A = M2^2/16 + E H^2/8 (extrapolated in 1/n; error shrinks with fit order)",
          abs(fits[4] - A) < 2e-3 * A and abs(fits[4] - A) < abs(fits[3] - A),
          f"A formula {A:.6f}; fit(3 par) {fits[3]:.6f}, fit(4 par) {fits[4]:.6f}; raw n=64 ratio {r64:.4f}")
    # controls for A: wrong constant versions
    for nm, Aw in (("M2^2/16 + EH^2/16", M2 ** 2 / 16 + EH2 / 16), ("M2^2/8+EH^2/8", M2 ** 2 / 8 + EH2 / 8), ("EH^2/8 only", EH2 / 8)):
        check(f"control A = {nm} is rejected", abs(Afit - Aw) > 0.02 * A, f"fitted {Afit:.5f} vs {Aw:.5f}")
    # Gamma4^G on pair laws
    rs = np.random.default_rng(5)
    AT = np.array([[k, l] for k in range(K) for l in range(K)])
    rho_star = np.outer(W0, W0).ravel()
    PX = np.eye(9) - rho_star[None]

    def Gfun(rho):
        r = rho.reshape(rho.shape[:-1] + (K, K))
        ra, rb = r.sum(-1), r.sum(-2)
        D = Ufun((ra + rb) / 2) - (Ufun(ra) + Ufun(rb)) / 2
        return D * D

    def cr_G(points, u, r, s=0.08, N=24):
        nu = np.abs(u).max()
        if nu == 0:
            return np.zeros(len(points))
        rho = s / nu
        th = 2 * np.pi * np.arange(N) / N
        z = rho * np.exp(1j * th)
        f = Gfun(points[:, None, :] + z[None, :, None] * u[None, None, :])
        return ((f * np.exp(-1j * r * th)[None]).mean(1) / rho ** r).real

    def D4G(points, vs):
        tot = np.zeros(len(points))
        for eps in itertools.product((1, -1), repeat=4):
            if eps[0] == -1:
                continue
            tot += np.prod(eps) * cr_G(points, sum(e * v for e, v in zip(eps, vs)), 4)
        return 2 * tot / 16

    # check D^4 G at rho* against Leibniz-derived A
    pts0 = rho_star[None]
    ED4G = 0.0
    for a in range(9):
        for b in range(9):
            ED4G += rho_star[a] * rho_star[b] * D4G(pts0, [PX[a], PX[a], PX[b], PX[b]])[0]
    check("(96) A = (1/8) E D^4G(rho*)[xi1,xi1,xi2,xi2] (fourth derivative of G on the pair law)", abs(ED4G / 8 - A) < 1e-4 * A, f"{ED4G / 8:.6f} vs A {A:.6f}")
    mix = np.vstack([rho_star[None], rs.dirichlet(np.ones(9), 40), rs.dirichlet(0.3 * np.ones(9), 20),
                     0.5 * rho_star[None] + 0.5 * rs.dirichlet(np.ones(9), 20), 0.9 * rho_star[None] + 0.1 * rs.dirichlet(np.ones(9), 20)])
    G4G = 0.0
    for ms in itertools.combinations_with_replacement(range(9), 4):
        G4G = max(G4G, np.abs(D4G(mix, [PX[k] for k in ms])).max())
    print(f"   Gamma4^G (sampled sup over {len(mix)} mixtures incl. rho*, numerical lower estimate) = {G4G:.4g}  [{time.time() - t0:.0f}s]")
    ok = all(out[n][0] <= G4G * (3 * n - 2) / (24 * n ** 3) for n in ns)
    ratios = [G4G * (3 * n - 2) / (24 * n ** 3) / out[n][0] for n in ns]
    check("(95) E Delta_n^2 <= Gamma4^G (3n-2)/(24 n^3) (Gamma numerical)", ok, f"bound/actual: n=2 {ratios[0]:.1f}x, n=16 {ratios[6]:.1f}x, n=64 {ratios[-1]:.1f}x")
    check("(95) with the sampled Gamma, 8 A <= Gamma4^G (necessary for (95)/(96) consistency)", 8 * A <= G4G, f"8A {8 * A:.4g} vs {G4G:.4g}")


def run_part2():
    from scipy import integrate
    print("=" * 20, "Part 2: (84)/(85) |mean| counterexample and the no-level-law claim; (98) Hoelder-eta check")
    rng = np.random.default_rng(84)
    # E min(A^2,B^2) = 1 - 2/pi by quadrature
    f = lambda a, b: min(a * a, b * b) * math.exp(-(a * a + b * b) / 2) / (2 * math.pi)
    val = 4 * integrate.dblquad(lambda b, a: f(a, b), 0, 8, 0, 8, epsabs=1e-11)[0]
    check("(85) E min(A^2,B^2) = 1 - 2/pi", abs(val - (1 - 2 / math.pi)) < 1e-7, f"quadrature {val:.9f} vs {1 - 2 / math.pi:.9f}")
    R = 2_000_000
    for V in (4, 16, 64):
        m = rng.standard_normal((R, V)).mean(1)
        u = np.abs(m)
        se = u.std() / math.sqrt(R)
        check(f"(84) E|mean of V N(0,1)| = sqrt(2/(pi V)), V = {V} (MC, particles simulated)", abs(u.mean() - math.sqrt(2 / (math.pi * V))) < 4 * se,
              f"{u.mean():.6f} +- {se:.6f} vs {math.sqrt(2 / (math.pi * V)):.6f}; V*(EU)^2 = {V * u.mean() ** 2:.4f} -> 2/pi = {2 / math.pi:.4f}; V*EU = {u.mean() * V:.4f} (grows like sqrt(V), no c1/V term)")
    for n in (4, 16, 64, 256):
        ma = rng.standard_normal((R, n)).mean(1)
        mb = rng.standard_normal((R, n)).mean(1)
        dl = np.abs((ma + mb) / 2) - (np.abs(ma) + np.abs(mb)) / 2
        e2, se = (dl ** 2).mean(), (dl ** 2).std() / math.sqrt(R)
        check(f"(85) E Delta_n^2 = (1/2 - 1/pi)/n, n = {n}", abs(e2 - (0.5 - 1 / math.pi) / n) < 4 * se, f"n*E Delta^2 = {n * e2:.5f} +- {n * se:.5f} vs {0.5 - 1 / math.pi:.5f}")
    # no level law: sum sqrt(v_k c_k) diverges; truncated optimum Var*cost grows like K^2
    v0 = 0.5 - 1 / math.pi
    ks = np.arange(0, 41)
    vk, ck = v0 / 2.0 ** ks, 4 * 2.0 ** ks
    part = np.cumsum(np.sqrt(vk * ck))
    check("no level law: partial sums of sqrt(v_k c_k) grow linearly (divergent)", abs(part[40] / part[20] - 41 / 21) < 1e-9, f"S_20 {part[20]:.4f}, S_40 {part[40]:.4f} (= (K+1) * 2 sqrt(v0))")
    for r in (0.5, 1.0, 1.5, 2.0):
        pk = 2.0 ** (-r * ks)
        pk /= pk.sum()
        print(f"   geometric p_k ~ 2^(-{r} k) truncated at 40: second moment sum v_k/p_k = {np.sum(vk / pk):.3e}, expected cost sum p_k c_k = {np.sum(pk * ck):.3e}")
    # (98): U = |m|^(1+eta), Gaussian mean
    for eta in (0.25, 0.5, 0.75):
        Z = rng.standard_normal((6_000_000, 2))
        a, b = Z[:, 0], Z[:, 1]                                              # n = 1 scale; Delta scales exactly as n^-(1+eta)/2
        Uf = lambda x: np.abs(x) ** (1 + eta)
        dl = Uf((a + b) / 2) - (Uf(a) + Uf(b)) / 2
        K = (1 + eta) * 2 ** (1 - eta)
        pt = np.abs(dl) / (K / ((1 + eta) * 2 ** (1 + eta)) * np.abs(a - b) ** (1 + eta))
        E2 = (dl ** 2).mean()
        # E|ma-mb|^4 = 12/n^2 (C4 = 12) -> bound with n=1 on the unit-scale variables
        bound = K ** 2 * 12 ** ((1 + eta) / 2) / ((1 + eta) ** 2 * 2 ** (2 + 2 * eta))
        check(f"(98) pointwise midpoint bound |Delta| <= K/((1+eta)2^(1+eta)) |ma-mb|^(1+eta), eta = {eta}", pt.max() <= 1 + 1e-9, f"max ratio {pt.max():.4f}")
        check(f"(98) E Delta^2 <= K^2 C4^((1+eta)/2)/((1+eta)^2 2^(2+2eta)) n^-(1+eta), eta = {eta}", E2 <= bound, f"E Delta^2 (n=1 scale) {E2:.5f} vs bound {bound:.5f}: loose by {bound / E2:.2f}x; rate n^-(1+eta) exact by scaling")


# ======================= Part 3: persistent attention toy =======================

B_, T_ = 2, 4
M = B_ * T_
EPS, AL2, LB = 0.1, 0.5, 4
ALPHA = math.sqrt(AL2)
MASK = causal_mask(B_, T_)
_rs = np.random.default_rng(7)
_S = _rs.standard_normal((M, M))
C0 = 0.5 * np.eye(M) + 0.5 * _S @ _S.T / M
C0 = C0 / np.sqrt(np.diag(C0))[:, None] / np.sqrt(np.diag(C0))[None]          # unit diagonal, PD, cross-token correlations
IDX = (0, 3)


def Fterm(C):
    return C[..., IDX[0], IDX[1]] / np.sqrt(C[..., IDX[0], IDX[0]] * C[..., IDX[1], IDX[1]])


def sigma_O(C, Z, d, rough=False):
    """(1/H) sum_h O_h O_h^T / d for heads h = blocks; C (R,M,M), Z (R,nb,3,M,d)."""
    A = A_of(C, EPS)
    Y = np.einsum("rab,rhjbd->rhjad", A, Z, optimize=True)
    Q, K, V = Y[:, :, 0], Y[:, :, 1], Y[:, :, 2]
    if rough:
        s = np.einsum("rhad,rhad->rha", Q, K) / d
        O = np.where(np.abs(s) < 0.5, 1.0, 0.0)[..., None] * V
    else:
        E = np.einsum("rhad,rhbd->rhab", Q, K, optimize=True) / d
        E = np.where(MASK, E, -np.inf)
        E = E - E.max(-1, keepdims=True)
        P = np.exp(E)
        P /= P.sum(-1, keepdims=True)
        O = np.einsum("rhab,rhbd->rhad", P, V, optimize=True)
    return np.einsum("rhad,rhbd->rab", O, O, optimize=True) / (Z.shape[1] * d)


def draw(rng, R, nb, d):
    return rng.standard_normal((R, nb * d, M)) @ np.linalg.cholesky(C0).T, rng.standard_normal((R, LB, nb * d, M)), rng.standard_normal((R, LB, nb, 3, M, d))


def run(X0, G, Z, d, rough=False):
    X = X0
    for l in range(LB):
        C = np.einsum("rvi,rvj->rij", X, X, optimize=True) / X.shape[1]
        S = sqrtm_psd(sigma_O(C, Z[:, l], d, rough))
        X = X + ALPHA * G[:, l] @ S
    return Fterm(np.einsum("rvi,rvj->rij", X, X, optimize=True) / X.shape[1])


def run_draw(rng, R, nb, d, rough=False):
    X0, G, Z = draw(rng, R, nb, d)
    return run(X0, G, Z, d, rough)


def coupled(rng, R, nb, d, rough=False, indep=False):
    """fine = union of two halves (nb blocks each); returns F_fine, F_a, F_b. indep: coarse systems get fresh seeds."""
    a, b = draw(rng, R, nb, d), draw(rng, R, nb, d)
    cat = [np.concatenate([a[0], b[0]], 1), np.concatenate([a[1], b[1]], 2), np.concatenate([a[2], b[2]], 2)]
    Ff = run(*cat, d, rough)
    if indep:
        a, b = draw(rng, R, nb, d), draw(rng, R, nb, d)
    return Ff, run(*a, d, rough), run(*b, d, rough)




def limit(d, rough=False, m=19, reps=1, seed0=0, chunk=2 ** 16):
    """Population recursion C^{l+1} = C^l + alpha^2 E_Z Sigma_O(C^l, Z) via scrambled-Sobol QMC; returns (mean, se) of F over scrambles."""
    from scipy.stats import qmc, norm
    vals = []
    for r in range(reps):
        Zall = norm.ppf(qmc.Sobol(3 * M * d, scramble=True, seed=1000 + seed0 + r).random_base2(m)).reshape(-1, 3, M, d)
        C = C0.copy()
        for _ in range(LB):
            S = np.zeros((M, M))
            for i in range(0, len(Zall), chunk):
                Z = Zall[None, i:i + chunk]
                S += sigma_O(C[None], Z, d, rough)[0] * Z.shape[1]
            C = C + AL2 * S / len(Zall)
        vals.append(Fterm(C))
    vals = np.array(vals)
    return vals.mean(), (vals.std(ddof=1) / math.sqrt(reps) if reps > 1 else 0.0)


def fresh_coupled(rng, R, nb, d, rough=False):
    """p122-style fresh chain: C^{l+1} = C^l + alpha^2 mean_h O_h O_h^T/d with fresh heads each stage (no particles)."""
    Cf = Ca = Cb = np.broadcast_to(C0, (R, M, M)).copy()
    for _ in range(LB):
        Za, Zb = rng.standard_normal((2, R, nb, 3, M, d))
        Cf = Cf + AL2 * sigma_O(Cf, np.concatenate([Za, Zb], 1), d, rough)
        Ca, Cb = Ca + AL2 * sigma_O(Ca, Za, d, rough), Cb + AL2 * sigma_O(Cb, Zb, d, rough)
    return Fterm(Cf), Fterm(Ca), Fterm(Cb)


def rich_runs(rng, R, nbs, d, nested):
    """plain runs at the block counts nbs; nested: prefixes of one draw, else independent draws."""
    out = []
    if nested:
        X0, G, Z = draw(rng, R, max(nbs), d)
        for nb in nbs:
            out.append(run(X0[:, :nb * d], G[:, :, :nb * d], Z[:, :, :nb], d))
    else:
        for nb in nbs:
            out.append(run_draw(rng, R, nb, d))
    return tuple(out)


def mlmc_terms(rng, R, nb0, K, d):
    """base plain Q_{nb0} and the level-K antithetic Delta (coarse nb0*2^K)."""
    Q = run_draw(rng, R, nb0, d)
    Ff, Fa, Fb = coupled(rng, R, nb0 * 2 ** K, d)
    return Q, Ff - (Fa + Fb) / 2


def worker(task):
    kind, R, args, seed = task
    rng = np.random.default_rng(seed)
    if kind == "cpl":
        return task[:3], coupled(rng, R, *args)
    if kind == "ind":
        return task[:3], coupled(rng, R, *args, indep=True)
    if kind == "fresh":
        return task[:3], fresh_coupled(rng, R, *args)
    if kind == "rich":
        return task[:3], rich_runs(rng, R, *args)
    if kind == "mlmc":
        return task[:3], mlmc_terms(rng, R, *args)
    if kind == "limit":
        return task[:3], (limit(*args),)
    raise ValueError(kind)


def split_tasks(kind, R, nb_cost, args, seeds, per=120_000):
    ch = max(1, int(per // nb_cost))
    return [(kind, min(ch, R - i), args, next(seeds)) for i in range(0, R, ch)]


def pool_run(tasks, procs=4):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procs) as p:
        res = p.map(worker, tasks, chunksize=1)
    return res


def gather(res, kind, args):
    parts = [r[1] for r in res if r[0][0] == kind and r[0][2] == args]
    return [np.concatenate(z) for z in zip(*parts)]


def lvl(Ff, Fa, Fb):
    dl = Ff - (Fa + Fb) / 2
    return dl


def wls(nbs, m, se, orders):
    X = np.array([[(2.0 ** -j - 1) / nb ** j for j in orders] for nb in nbs])
    W = 1 / np.asarray(se)
    coef, *_ = np.linalg.lstsq(X * W[:, None], np.asarray(m) * W, rcond=None)
    cov = np.linalg.inv((X * W[:, None]).T @ (X * W[:, None]))
    return coef, np.sqrt(np.diag(cov))


def slope(x, y):
    return np.polyfit(np.log(x), np.log(np.abs(y)), 1)[0]


def run_part3():
    print(f"   [SCALE = {SCALE}: replica counts are {SCALE} x the nominal ones; shared machine, nominal run did not fit the time budget]")
    print("=" * 20, f"Part 3: persistent attention toy (B={B_}, T={T_}, M={M}, depth {LB}, alpha^2 {AL2}, eps {EPS}); F = corr(C)[{IDX[0]},{IDX[1]}]; block = head of d coordinates")
    t0 = time.time()
    ss = iter(np.random.SeedSequence(2026).spawn(100000))
    seeds = (int(s.generate_state(1)[0]) for s in ss)
    NBS = [16, 32, 64, 128, 256, 512]
    RN = {nb: max(50, int(SCALE * r)) for nb, r in {16: 40000, 32: 40000, 64: 40000, 128: 40000, 256: 20000, 512: 8000}.items()}
    tasks = []
    for nb in NBS:
        tasks += split_tasks("cpl", RN[nb], 4 * nb, (nb, 2, False), seeds)
        tasks += split_tasks("fresh", RN[nb], 4 * nb, (nb, 2, False), seeds, per=300_000)
    for nb in (8, 16, 32, 64, 128):
        tasks += split_tasks("cpl", max(50, int(SCALE * 12000)), 4 * nb, (nb, 4, False), seeds)
    for nb in (16, 32, 64, 128, 256):
        tasks += split_tasks("cpl", max(50, int(SCALE * (40000 if nb < 256 else 20000))), 4 * nb, (nb, 2, True), seeds)
    for nb in (16, 32, 64, 128):
        tasks += split_tasks("ind", max(50, int(SCALE * 8000)), 8 * nb, (nb, 2, False), seeds)
    NR = max(200, int(SCALE * 40000))
    for nbc in (32, 64):
        for nested in (False, True):
            tasks += split_tasks("rich", NR, int(3.5 * nbc), ((nbc // 2, nbc, 2 * nbc), 2, nested), seeds)
    q = 2.0 ** -1.5
    rk = np.random.default_rng(99)
    for nb0 in (16, 32):
        Ks = rk.geometric(1 - q, NR) - 1
        for K in np.unique(Ks):
            tasks += split_tasks("mlmc", int((Ks == K).sum()), 4 * nb0 * 2 ** int(K) + nb0, (nb0, int(K), 2), seeds, per=60_000)
    for r in range(6):
        tasks.append(("limit", 1, (2, False, 19 if SCALE >= 0.9 else (18 if SCALE >= 0.2 else 13), 1, r), 0))

    def cost(t):
        kind, R, a, _ = t
        if kind == "limit":
            return 1e12
        if kind == "rich":
            return R * sum(a[0])
        return R * a[0] * (1 + 4 * 2 ** a[1]) if kind == "mlmc" else R * a[0]
    print(f"   {len(tasks)} tasks on 4 processes ...", flush=True)
    res = pool_run(sorted(tasks, key=cost, reverse=True))
    print(f"   simulations done [{time.time() - t0:.0f}s]", flush=True)

    # ---- F_inf
    Fl = np.array([r[1][0][0] for r in res if r[0][0] == "limit"])
    Finf, Finf_se = Fl.mean(), Fl.std(ddof=1) / math.sqrt(len(Fl))
    print(f"   F_inf (QMC population recursion, 6 scrambles) = {Finf:.6f} +- {Finf_se:.1e}")

    def levels(kind, d, rough=False):
        out = {}
        for r in res:
            if r[0][0] == kind and r[0][2][1] == d and (kind == "fresh" or r[0][2][2] == rough):
                out.setdefault(r[0][2][0], []).append(r[1])
        return {nb: [np.concatenate(z) for z in zip(*parts)] for nb, parts in out.items()}

    def analyse(kind, d, rough=False, label=""):
        L = levels(kind, d, rough)
        nbs = sorted(L)
        mu, se, e2, e2se, Fm, Fse = [], [], [], [], [], []
        for nb in nbs:
            Ff, Fa, Fb = L[nb]
            dl = lvl(Ff, Fa, Fb)
            mu.append(dl.mean())
            se.append(dl.std(ddof=1) / math.sqrt(len(dl)))
            e2.append((dl ** 2).mean())
            e2se.append((dl ** 2).std(ddof=1) / math.sqrt(len(dl)))
            Fm.append(np.concatenate([Fa, Fb]).mean())
            Fse.append(np.concatenate([Fa, Fb]).std(ddof=1) / math.sqrt(2 * len(Fa)))
        print(f"   [{label}] nb(blocks; V={d}nb), E Delta, SE, E Delta^2, nb^2 E Delta^2, E F_nb")
        for i, nb in enumerate(nbs):
            print(f"     {nb:4d} {mu[i]: .4e} {se[i]:.1e} {e2[i]:.4e} {nb * nb * e2[i]:.5f} {Fm[i]:.6f}")
        return nbs, np.array(mu), np.array(se), np.array(e2), np.array(e2se), np.array(Fm), np.array(Fse)

    # ---- persistent d=2
    nbs, mu, se, e2, e2se, Fm, Fse = analyse("cpl", 2, False, "persistent, d=2")
    nbf = np.array(nbs, float)
    sl_mu = slope(nbf[2:], -mu[2:])
    sl_e2 = slope(nbf[2:], e2[2:])
    check("persistent toy: bias leading order 1/V (not V^-1/2): slope of |E Delta| vs nb, nb = 64..512", abs(sl_mu + 1) < 0.15, f"slope {sl_mu:.3f} (1/V -> -1, V^-1/2 -> -0.5)")
    check("(95) persistent toy: E Delta_n^2 slope -2 (nb = 64..512)", abs(sl_e2 + 2) < 0.15, f"slope {sl_e2:.3f}")
    c3, c3se = wls(nbs, mu, se, (1, 2, 3))
    c2p, c2pse = wls(nbs[1:], mu[1:], se[1:], (1, 2))
    print(f"   persistent block-units fit (1/nb): c1' {c3[0]:.5f}+-{c3se[0]:.5f}, c2' {c3[1]:.4f}+-{c3se[1]:.4f}, c3' {c3[2]:.3f}+-{c3se[2]:.3f}; 2-par fit (nb>=32): c1' {c2p[0]:.5f}+-{c2pse[0]:.5f}, c2' {c2p[1]:.4f}+-{c2pse[1]:.4f}")
    pred = np.array([Finf + sum(c3[j] / nb ** (j + 1) for j in range(3)) for nb in nbs])
    z = (Fm - pred) / np.sqrt(Fse ** 2 + Finf_se ** 2)
    check("telescoping: plain E F_nb = F_inf(QMC) + c1'/nb + c2'/nb^2 + c3'/nb^3 with (c') from the coupled differences only", np.all(np.abs(z) < 4),
          "z = " + ", ".join(f"{t:.1f}" for t in z))
    nb_ = np.array(nbs, float)
    print("   leading coefficient estimate from each level: -2 nb E Delta =", [f"{-2 * nb_[i] * mu[i]:.4f}" for i in range(len(nbs))])
    # A-type constants: n^2 E Delta^2 vs c1'^2/4
    print(f"   (96): n^2 E Delta^2 at nb=512: {nbs[-1] ** 2 * e2[-1]:.5f}; mean part M2^2/16 = c1'^2/4 = {c3[0] ** 2 / 4:.5f} (M2 = 2 c1'); implied E H^2/8 = {nbs[-1] ** 2 * e2[-1] - c3[0] ** 2 / 4:.5f}")
    # Richardson bias. Telescoped: E R_c - F_inf = -sum_{nb >= c} E Delta_nb - tail + 8/3 E Delta_c - 1/3 E Delta_{c/2}; tail beyond the top level from the 3-par / 2-par fit
    Fmd = dict(zip(nbs, Fm))
    Fsed = dict(zip(nbs, Fse))
    mud, sed = dict(zip(nbs, mu)), dict(zip(nbs, se))
    top = nbs[-1]

    def q_bias(nb, coef, orders):
        tail = sum(c / (2 * top) ** j for c, j in zip(coef, orders))
        return -sum(mud[k] for k in nbs if k >= nb) + tail

    for nbc in (32, 64, 128):
        out = []
        for coef, orders in ((c3, (1, 2, 3)), (c2p, (1, 2))):
            qb = q_bias(nbc, coef, orders)
            out.append((-sum(mud[k] for k in nbs if k >= nbc) + sum(c / (2 * top) ** j for c, j in zip(coef, orders)) + 8 / 3 * mud[nbc] - mud[nbc // 2] / 3, qb))
        rse = math.sqrt(sum(sed[k] ** 2 for k in nbs if k >= nbc) + (8 / 3 * sed[nbc]) ** 2 + (sed[nbc // 2] / 3) ** 2)
        q2 = q_bias(2 * nbc, c3, (1, 2, 3))
        Rb = out[0][0]
        Rbp = Fmd[nbc // 2] / 3 - 2 * Fmd[nbc] + 8 * Fmd[2 * nbc] / 3 - Finf
        Rsep = math.sqrt(Fsed[nbc // 2] ** 2 / 9 + 4 * Fsed[nbc] ** 2 + 64 / 9 * Fsed[2 * nbc] ** 2 + Finf_se ** 2)
        print(f"   Richardson centered nb={nbc} (V={2 * nbc}): telescoped bias {Rb:.2e} +- {rse:.1e} (3-par tail) / {out[1][0]:.2e} (2-par tail); plain-mean estimate {Rbp:.1e} +- {Rsep:.1e}; "
              f"fit-based c3'/nb^3 = {c3[2] / nbc ** 3:.2e}; plain Q_nb bias {q_bias(nbc, c3, (1, 2, 3)):.2e}; plain Q_2nb bias {q2:.2e}")
        check(f"Richardson (93) centered nb = {nbc}: |bias| << plain Q_2nb bias (telescoped, V^-3 regime)", abs(Rb) < 0.1 * abs(q2) and abs(Rbp) < 4 * Rsep,
              f"R bias {Rb:.2e} +- {rse:.1e} vs plain Q_2nb {q2:.2e} (ratio {abs(Rb / q2):.3f}); direct plain-mean estimate {Rbp:.1e} +- {Rsep:.1e} (consistent with 0); B3 is not computable for this toy")
    rb = {nbc: (-sum(mud[k] for k in nbs if k >= nbc) + sum(c / (2 * top) ** j for c, j in zip(c3, (1, 2, 3))) + 8 / 3 * mud[nbc] - mud[nbc // 2] / 3) for nbc in (32, 64, 128)}
    print(f"   Richardson telescoped bias x nb_c^3: {[f'{nbc}: {rb[nbc] * nbc ** 3:.3f}' for nbc in rb]} (V^-3 scaling would make these constant); c3' = {c3[2]:.3f}")

    # ---- independent coarse control
    Li = levels("ind", 2)
    ni = sorted(Li)
    vi = [np.mean(lvl(*Li[nb]) ** 2) for nb in ni]
    sli = slope(np.array(ni, float), vi)
    print("   independent-coarse control: nb, E Delta^2, nb E Delta^2:", [(nb, f"{v:.3e}", f"{nb * v:.4f}") for nb, v in zip(ni, vi)])
    check("control: independent coarse systems give E Delta^2 ~ nb^-1", abs(sli + 1) < 0.15, f"slope {sli:.3f}")

    # ---- fresh chain
    nbF, muF, seF, e2F, _, FmF, FseF = analyse("fresh", 2, False, "fresh heads-only chain (p122 style), same nb")
    cF, cFse = wls(nbF, muF, seF, (1, 2, 3))
    print(f"   fresh chain fit: c1' {cF[0]:.5f}+-{cFse[0]:.5f}, c2' {cF[1]:.4f}+-{cFse[1]:.4f}, c3' {cF[2]:.3f}+-{cFse[2]:.3f}; slopes: E Delta {slope(np.array(nbF[2:], float), -muF[2:]):.3f}, E Delta^2 {slope(np.array(nbF[2:], float), e2F[2:]):.3f}")
    predF = np.array([Finf + sum(cF[j] / nb ** (j + 1) for j in range(3)) for nb in nbF])
    zF = (FmF - predF) / np.sqrt(FseF ** 2 + Finf_se ** 2)
    check("fresh chain: plain E F_nb = F_inf + fitted expansion (same QMC limit)", np.all(np.abs(zF) < 4), "z = " + ", ".join(f"{t:.1f}" for t in zF))
    dcz = (c3[0] - cF[0]) / math.hypot(c3se[0], cFse[0])
    print(f"   COMPARISON in 1/V units (V = 2 nb particles/coords): persistent c1 = {2 * c3[0]:.5f} +- {2 * c3se[0]:.5f}; fresh-chain c1 = {2 * cF[0]:.5f} +- {2 * cFse[0]:.5f}; "
          f"c2: persistent {4 * c3[1]:.4f} +- {4 * c3se[1]:.4f}, fresh {4 * cF[1]:.4f} +- {4 * cFse[1]:.4f}")
    check("persistent vs fresh chain: c1 differ (cross terms (1/V) sum x_i xi_i^T exist only for persistent particles)", abs(dcz) > 4, f"persistent {c3[0]:.5f}, fresh {cF[0]:.5f}, difference {dcz:.1f} SE")

    # ---- d=4
    n4, mu4, se4, e24, _, Fm4, _ = analyse("cpl", 4, False, "persistent, d=4")
    c4, c4se = wls(n4, mu4, se4, (1, 2, 3))
    print(f"   d=4: c1' {c4[0]:.5f}+-{c4se[0]:.5f} (block units), V = 4 nb: c1 = {4 * c4[0]:.5f}; slopes E Delta {slope(np.array(n4[1:], float), -mu4[1:]):.3f}, E Delta^2 {slope(np.array(n4[1:], float), e24[1:]):.3f}")
    check("d = 4: bias 1/V and E Delta^2 ~ nb^-2", abs(slope(np.array(n4[1:], float), -mu4[1:]) + 1) < 0.15 and abs(slope(np.array(n4[1:], float), e24[1:]) + 2) < 0.2,
          f"slopes {slope(np.array(n4[1:], float), -mu4[1:]):.3f}, {slope(np.array(n4[1:], float), e24[1:]):.3f}")

    # ---- rough
    nr, mur, ser, e2r, _, _, _ = analyse("cpl", 2, True, "ROUGH gate 1{|q.k/d|<0.5} v")
    slr_mu, slr_e2 = slope(np.array(nr[1:], float), -mur[1:]), slope(np.array(nr[1:], float), e2r[1:])
    cr_, crse = wls(nr, mur, ser, (1, 2))
    print(f"   rough: slope E Delta {slr_mu:.3f}, slope E Delta^2 {slr_e2:.3f} (nb {nr[1]}..{nr[-1]}); -2nb E Delta per level: {[f'{-2 * nb * m:.4f}' for nb, m in zip(nr, mur)]}; 2-par fit c1' {cr_[0]:.4f}+-{crse[0]:.4f}")
    print(f"   rough verdict inputs: bias slope {slr_mu:.2f} (1/V survives if ~ -1), level-variance slope {slr_e2:.2f} (-2 smooth, -3/2 per (98) with eta = 1/2, -1 worst)")

    # ---- estimators at equal work
    def pooled(kind, args_pred):
        return [r for r in res if r[0][0] == kind and args_pred(r[0][2])]
    print("   --- equal-work comparison (work in particle-steps units V; var from the replica counts above) ---")
    rows = []
    for nbc in (32, 64):
        for nested in (False, True):
            parts = [r[1] for r in res if r[0][0] == "rich" and r[0][2] == ((nbc // 2, nbc, 2 * nbc), 2, nested)]
            Qs = [np.concatenate(z) for z in zip(*parts)]
            Rh = Qs[0] / 3 - 2 * Qs[1] + 8 * Qs[2] / 3
            work = 2 * (nbc // 2 + nbc + 2 * nbc) if not nested else 2 * (nbc // 2 + nbc + 2 * nbc)
            m_, s_ = Rh.mean(), Rh.std(ddof=1) / math.sqrt(len(Rh))
            rows.append((f"Richardson nb {nbc // 2}/{nbc}/{2 * nbc} {'nested' if nested else 'independent'}", work, Rh.var(ddof=1), m_ - Finf, s_))
    for nb0 in (16, 32):
        Ks, Zs = [], []
        for r in res:
            if r[0][0] == "mlmc" and r[0][2][0] == nb0:
                Q, D = r[1]
                K = r[0][2][1]
                pk = (1 - q) * q ** K
                Zs.append(Q + D / pk)
                Ks.append(np.full(len(Q), K))
        Z, Kk = np.concatenate(Zs), np.concatenate(Ks)
        d_ = 2
        pk = (1 - q) * q ** np.arange(0, 60)
        Ework = d_ * nb0 + (pk * 4 * d_ * nb0 * 2.0 ** np.arange(0, 60)).sum()
        wreal = d_ * nb0 + (4 * d_ * nb0 * 2.0 ** Kk).mean()
        m_, s_ = Z.mean(), Z.std(ddof=1) / math.sqrt(len(Z))
        zz = (m_ - Finf) / math.hypot(s_, Finf_se)
        check(f"randomised coupled-particle multilevel (nb0 = {nb0}, p_k ~ 2^(-3k/2), always-on base): unbiased, E Z = F_inf", abs(zz) < 4,
              f"E Z {m_:.6f} +- {s_:.6f} vs F_inf {Finf:.6f} +- {Finf_se:.1e}: z {zz:.2f}; max K {Kk.max()}")
        rows.append((f"MLMC coupled-particle n0={nb0}", Ework, Z.var(ddof=1), m_ - Finf, s_))
        print(f"      (MLMC nb0={nb0}: expected work formula {Ework:.1f}, realised mean work {wreal:.1f})")
    print("   estimator, work, variance, Var*work, bias(+-SE)")
    for nm, w, v, b, s in rows:
        print(f"     {nm:46s} {w:7.1f} {v:.3e} {v * w:.4e}  {b: .2e} +- {s:.1e}")
    return rows


if __name__ == "__main__":
    run_part1()
    run_part2()
    run_part3()
    summary()
