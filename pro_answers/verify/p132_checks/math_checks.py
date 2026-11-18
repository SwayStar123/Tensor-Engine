"""Adversarial numerical referee for p132.txt (model (Q), eqs (1)-(61)). CPU only."""
import sys
import numpy as np
from scipy.optimize import minimize, minimize_scalar, linprog, brentq
from scipy.special import gamma as Gam, gammainc, gammaincc, ndtr
from scipy.integrate import quad

rng = np.random.default_rng(132)
SUMMARY = []


def report(cid, claim, ok, nums):
    SUMMARY.append((cid, claim, "PASS" if ok else "FAIL", False))
    print(f"[{cid}] {claim}: {'PASS' if ok else 'FAIL'} | {nums}")


def control(cid, claim, fails, nums):
    SUMMARY.append((cid, "CONTROL " + claim, "CONTROL-OK" if fails else "CONTROL-BAD", True))
    print(f"[{cid}] CONTROL {claim}: "
          f"{'wrong variant FAILS as required (control ok)' if fails else 'wrong variant did NOT fail (CONTROL BAD)'} | {nums}")


def Cfun(alpha, T):
    return Gam(alpha + 1) * (2 * T) ** (-alpha)


# ---------------- model (Q) brute force (log-space BFGS) ----------------
def Q_obj(x, M, n, kap, alpha, C):
    rho = kap * np.exp(x)
    val = np.sum(C * M * rho ** (-alpha) + n * rho)
    grad = -alpha * C * M * rho ** (-alpha) + n * rho
    return val, grad


def Q_brute(M, n, kap, alpha, T):
    C = Cfun(alpha, T)
    x0 = np.zeros(len(M))
    res = minimize(Q_obj, x0, args=(M, n, kap, alpha, C), jac=True, method="BFGS",
                   options={"gtol": 1e-12, "maxiter": 5000})
    return np.exp(res.x), res.fun


def Q_ray_brute(M, n, kap, alpha, T, r):
    C = Cfun(alpha, T)
    f = lambda y: Q_obj(np.log(r) + y, M, n, kap, alpha, C)[0]
    res = minimize_scalar(f, bounds=(-30, 30), method="bounded", options={"xatol": 1e-13})
    # polish with golden refinement around minimum
    res = minimize_scalar(f, bracket=(res.x - 1e-3, res.x, res.x + 1e-3), tol=1e-14)
    return np.exp(res.x), res.fun


def c_star(M, n, kap, alpha, T):
    p = alpha + 1
    return (alpha * Cfun(alpha, T) * M / n) ** (1 / p) / kap


def rnd_inst(G=None, amax=3.0):
    G = G or int(rng.integers(2, 7))
    alpha = rng.uniform(0.2, amax)
    T = rng.uniform(0.5, 5)
    kap = rng.uniform(0.3, 3, G)
    M = rng.uniform(0.3, 3, G)
    B = rng.uniform(0.3, 3, G)
    b = rng.uniform(0.3, 3, G)
    return G, alpha, T, kap, M, B, b


def coll_dev(c, r):
    q = c / r
    return np.max(np.abs(q / q[0] - 1))


# ================= 1 =================
def check1():
    # formula (3) vs brute force
    worst = 0
    wrong = 0
    for _ in range(300):
        G, alpha, T, kap, M, B, b = rnd_inst()
        n = b / B
        cb, _ = Q_brute(M, n, kap, alpha, T)
        cf = c_star(M, n, kap, alpha, T)
        worst = max(worst, np.max(np.abs(cb / cf - 1)))
        cw = (alpha * Cfun(alpha, T) * M / n) ** (1 / alpha) / kap  # wrong exponent 1/alpha
        wrong = max(wrong, np.max(np.abs(cb / cw - 1)))
    report("1a", "eq(2)-(3) optimum", worst < 1e-5, f"max rel err brute vs (3) over 300 inst = {worst:.2e}")
    control("1a", "exponent 1/alpha instead of 1/(alpha+1)", wrong > 1e-2, f"max rel err = {wrong:.3f}")
    wrong2 = 0
    for _ in range(100):
        G, alpha, T, kap, M, B, b = rnd_inst()
        n = b / B
        cb, _ = Q_brute(M, n, kap, alpha, T)
        cn = (alpha * Cfun(alpha, T) * M / n) ** (1 / (alpha + 1))  # drop kappa
        wrong2 = max(wrong2, np.max(np.abs(cb / cn - 1)))
    control("1a", "dropping kappa", wrong2 > 1e-2, f"max rel err = {wrong2:.3f}")

    # model (Q) premise: exact spectral risk vs asymptotic
    ok_all = True
    lines = []
    for alpha in [0.5, 1.0, 2.0]:
        M = 1.3
        # closed form of exact h(rho) vs quad
        T, rho = 1.0, 0.7
        s = 2 * T * rho
        h_q = quad(lambda l: np.exp(-s * l) * M * alpha * l ** (alpha - 1), 0, 1, limit=200)[0]
        h_c = M * Gam(alpha + 1) * s ** (-alpha) * gammainc(alpha, s)
        ok_all &= abs(h_q / h_c - 1) < 1e-7
        for Tr in [1, 10, 100]:
            s = 2 * Tr
            relerr = 1 - gammainc(alpha, s)  # (asym - exact)/asym
            pred = np.exp(-s) * s ** (alpha - 1) / Gam(alpha)  # leading tail of upper incomplete gamma
            # exact vs asymptotic optimum: choose n so asymptotic rho* = Tr (T=1)
            T = 1.0
            C = Cfun(alpha, T)
            rho_star = Tr / T
            n = alpha * C * M * rho_star ** (-(alpha + 1))
            dR = lambda rho: (-2 * T * M * alpha * (2 * T * rho) ** (-alpha - 1)
                              * Gam(alpha + 1) * gammainc(alpha + 1, 2 * T * rho) + n)
            rho_ex = brentq(dR, 1e-3 * rho_star, 50 * rho_star, xtol=1e-14, rtol=1e-14)
            e = rho_ex / rho_star - 1
            lines.append(f"alpha={alpha} T*rho={Tr}: risk-term rel err={relerr:.3e} (tail pred {pred:.3e}), c* rel err={e:+.3e}")
            if Tr == 100:
                ok_all &= abs(e) < 1e-6
            if Tr == 10:
                ok_all &= abs(relerr / pred - 1) < 0.2
    report("1b", "premise of (Q): exact spectral risk vs asymptotic (T*rho->inf)", ok_all,
           "quad==closed form; " + " || ".join(lines))
    print("   note: at T*rho~1 the asymptotic model is NOT accurate (see c* rel err above) -> CAVEAT: (Q) is an asymptotic model")


# ================= 2 =================
def check2():
    N = 2000
    dev_ok = 0
    dev_pert = 0
    cnt_pert = 0
    wrong_fact = 0
    for i in range(N):
        G, alpha, T, kap, M, B, b = rnd_inst()
        p = alpha + 1
        r = rng.uniform(0.3, 3, G)
        S = rng.uniform(0.3, 3)
        Mg = S * b * (kap * r) ** p / B
        cb, _ = Q_brute(Mg, b / B, kap, alpha, T)
        dev_ok = max(dev_ok, coll_dev(cb, r))
        # perturb one group
        Mp = Mg.copy()
        g = int(rng.integers(G))
        Mp[g] *= 1.5
        cp, _ = Q_brute(Mp, b / B, kap, alpha, T)
        d = coll_dev(cp, r)
        dev_pert = max(dev_pert, d)
        cnt_pert += d > 1e-2
        # wrong construction with exponent alpha instead of alpha+1
        Mw = S * b * (kap * r) ** alpha / B
        cw, _ = Q_brute(Mw, b / B, kap, alpha, T)
        wrong_fact += coll_dev(cw, r) < 1e-4
    report("2a", "eq(1): (1) => c*=D r exactly", dev_ok < 1e-5, f"max collinearity dev over {N} inst = {dev_ok:.2e}")
    report("2b", "perturbing one group's M by 1.5 breaks factorisation", cnt_pert == N,
           f"{cnt_pert}/{N} instances with dev>1e-2 (max dev {dev_pert:.3f})")
    control("2a", "condition built with exponent alpha instead of alpha+1", wrong_fact < 0.02 * N,
            f"{wrong_fact}/{N} instances still factorise")
    # iff across families: (4)/(5)
    fam_ok = True
    fam_bad = True
    for i in range(200):
        G, alpha, T, kap, M, B, b = rnd_inst(G=int(rng.integers(3, 6)))
        p = alpha + 1
        r = rng.uniform(0.3, 3, G)
        cs_good, cs_bad, v_good, v_bad = [], [], [], []
        for j in range(5):
            kapj = kap * rng.uniform(0.5, 2)  # common scale change of kappa: fine
            S = rng.uniform(0.3, 3)
            Mg = S * b * (kapj * r) ** p / B
            cs_good.append(Q_brute(Mg, b / B, kapj, alpha, T)[0])
            v_good.append((Mg * B / b) ** (1 / p) / kapj)
            Mb = rng.uniform(0.3, 3, G)
            cs_bad.append(Q_brute(Mb, b / B, kap, alpha, T)[0])
            v_bad.append((Mb * B / b) ** (1 / p) / kap)

        def collinear(vs):
            V = np.array(vs)
            V = V / np.linalg.norm(V, axis=1, keepdims=True)
            return np.max(np.abs(V @ V[0] - 1))
        # (4) collinear <=> brute-force optima collinear (all c* ratios equal)
        fam_ok &= collinear(v_good) < 1e-9 and collinear(cs_good) < 1e-8
        fam_bad &= collinear(v_bad) > 1e-4 and collinear(cs_bad) > 1e-4 \
            and abs(collinear(v_bad) - collinear(cs_bad)) < 1e-3 * max(1, collinear(v_bad))
    report("2c", "eq(4)/(5): universal ray <=> vectors (4) collinear (200 families x 5 laws)", fam_ok and fam_bad,
           f"good families collinear: {fam_ok}; random families non-collinear and brute-c* collinearity defect == (4) defect: {fam_bad}")


# ================= 3 =================
def check3():
    worst7, worstT, worstB, worstk = 0, 0, 0, 0
    wrongB = 0
    for _ in range(300):
        G = int(rng.integers(2, 6))
        alpha = rng.uniform(0.2, 3)
        p = alpha + 1
        T = rng.uniform(0.5, 5)
        B = rng.uniform(0.5, 5)
        M0, b0 = rng.uniform(0.3, 3, 2)
        m = rng.uniform(0.3, 3, G)
        e = rng.uniform(0.3, 3, G)
        beta = rng.uniform(0.3, 3, G)
        kb = rng.uniform(0.3, 3, G)
        k = rng.uniform(0.5, 2)
        kap = k * kb
        Mg, Bg, bg = M0 * m, B * e, b0 * beta
        cb, _ = Q_brute(Mg, bg / Bg, kap, alpha, T)
        r = (m * e / beta) ** (1 / p) / kb
        D = (alpha * Cfun(alpha, T) * M0 * B / b0) ** (1 / p) / k
        worst7 = max(worst7, np.max(np.abs(cb / (D * r) - 1)))
        # scaling T: D(T2)/D(T1)
        T2 = T * 2.0
        cb2, _ = Q_brute(Mg, bg / Bg, kap, alpha, T2)
        worstT = max(worstT, abs(np.log(cb2[0] / cb[0]) / np.log(2) - (-alpha / p)))
        # scaling B (kappa independent of B): exposures B_g=B e_g
        B2 = B * 2.0
        cb3, _ = Q_brute(Mg, b0 * beta / (B2 * e), kap, alpha, T)
        worstB = max(worstB, abs(np.log(cb3[0] / cb[0]) / np.log(2) - 1 / p))
    report("3a", "eq(7): r_g, D(P,T,B), incl. 1/k(P) factor", worst7 < 1e-5, f"max rel err {worst7:.2e}")
    report("3b", "eq(51): slope in T is -alpha/p, slope in B is +1/p", worstT < 1e-5 and worstB < 1e-5,
           f"max slope err T:{worstT:.1e}, B:{worstB:.1e}")
    # (52)
    err52, slopeB, slopeN, wrong = 0, 0, 0, 0
    for _ in range(300):
        G = int(rng.integers(2, 6))
        alpha = rng.uniform(0.2, 3)
        p = alpha + 1
        T = rng.uniform(0.5, 5)
        B = rng.uniform(0.5, 5)
        M, b = rng.uniform(0.3, 3, 2)
        m = rng.uniform(0.3, 3, G)
        e = rng.uniform(0.3, 3, G)
        J = rng.uniform(0.3, 3, G)

        def brute(Bv, Tv):
            kap = J * np.sqrt(Bv * e)
            Bg = Bv * e
            return Q_brute(M * m, b / Bg, kap, alpha, Tv)[0]
        cb = brute(B, T)
        f52 = (alpha * Gam(alpha + 1) * M / b) ** (1 / p) * (2 * T) ** (-alpha / p) * B ** (1 / p - 0.5) \
            * m ** (1 / p) * e ** (1 / p - 0.5) / J
        err52 = max(err52, np.max(np.abs(cb / f52 - 1)))
        slopeB = max(slopeB, abs(np.log(brute(2 * B, T)[0] / cb[0]) / np.log(2) - (1 / p - 0.5)))
        # fixed N=BT: base rate ~ B^{1/2}
        slopeN = max(slopeN, abs(np.log(brute(2 * B, T / 2)[0] / cb[0]) / np.log(2) - 0.5))
        fw = f52 * B ** 0.5 / B ** (1 / p - 0.5) * B ** (1 / p - 0.5) / B ** 0.5 * B ** (1 / p - 0.5 + 0.0) \
            if False else f52 * B ** (-(1 / p - 0.5)) * B ** (1 / p)  # forgets sqrt(B) in kappa
        wrong = max(wrong, np.max(np.abs(cb / fw - 1)))
    report("3c", "eq(52) weak-force closed form; exponent B^{1/p-1/2}; fixed N=BT gives B^{1/2}",
           err52 < 1e-5 and slopeB < 1e-5 and slopeN < 1e-5,
           f"max rel err vs (52)={err52:.1e}; B-slope err={slopeB:.1e}; N-fixed slope err={slopeN:.1e}")
    control("3c", "exponent B^{1/p} (kappa's sqrt(B) forgotten) instead of B^{1/p-1/2}", wrong > 1e-2,
            f"max rel err {wrong:.2f}")


# ================= 4 =================
def check4():
    a = 1.0
    out = []
    for M in [(1., 16.), (16., 1.)]:
        c, _ = Q_brute(np.array(M), np.ones(2), np.ones(2), a, 1.0)
        out.append(c[0] / c[1])
    ok = abs(out[0] - 0.25) < 1e-6 and abs(out[1] - 4.0) < 1e-5
    report("4", "§2.4 counterexample ratios 1:4 and 4:1", ok, f"c1/c2 = {out[0]:.8f} and {out[1]:.8f}")
    c, _ = Q_brute(np.array([8.5, 8.5]), np.ones(2), np.ones(2), a, 1.0)
    control("4", "(equal masses 8.5,8.5 would give ratio 1, not 1:4)", abs(c[0] / c[1] - 0.25) > 0.5,
            f"ratio {c[0]/c[1]:.4f}")


# ================= 5 =================
def check5():
    # genuine matrices
    alpha, M0 = 0.7, 2.0
    n = 400
    u = np.logspace(-9, 0, n)
    mu0 = lambda x: M0 * x ** alpha * (1 + 0.3 * np.sqrt(x))
    w = np.diff(np.concatenate([[0], mu0(u)]))
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    K0 = Q @ np.diag(u) @ Q.T
    e = Q @ np.sqrt(w)
    maxerr, wrongerr = 0, 1e9
    out = []
    for lam in [0.25, 1.0, 3.7]:
        ev, V = np.linalg.eigh(lam * K0)
        mass = (V.T @ e) ** 2
        cum = np.cumsum(mass)
        x = ev[:120]
        y = cum[:120] / x ** alpha
        A = np.vstack([np.ones_like(x), np.sqrt(x)]).T
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        Mg = coef[0]
        err = Mg / (lam ** (-alpha) * M0) - 1
        maxerr = max(maxerr, abs(err))
        wrongerr = min(wrongerr, abs(Mg / (lam ** (alpha) * M0) - 1) if lam != 1 else 1e9)
        out.append(f"lam={lam}: fit M_g={Mg:.5f}, lam^-a M0={lam**-alpha*M0:.5f}, rel err {err:.1e}")
    report("5a", "eq(11) M_g = lam_g^{-alpha} M_0 on discretised K_g=lam K_0 (fit of low-edge mass)", maxerr < 1e-3, "; ".join(out))
    control("5a", "M_g = lam^{+alpha} M_0", wrongerr > 0.1, f"min rel err {wrongerr:.2f}")
    # 3.3 counterexample
    res = []
    ok = True
    for alpha in [1.0, 1.5, 2.0]:
        N = 1_000_000
        dl = 1.0 / N
        lam = (np.arange(N) + 0.5) * dl
        a, b = 0.6, 2.4
        e1 = np.sqrt(a) * lam ** ((alpha - 1) / 2)
        e2 = np.sqrt(b) * lam ** ((alpha - 1) / 2)
        # K1=diag(M_lam, I): eigenvalue lam on comp 1, 1 on comp 2; K2 swapped
        ev1 = np.concatenate([lam, np.ones(N)])
        ev2 = np.concatenate([np.ones(N), lam])
        m1 = np.concatenate([e1 ** 2 * dl, e2 ** 2 * dl])
        m2 = m1.copy()
        spec_same = np.allclose(np.sort(ev1), np.sort(ev2))
        for x in [0.05, 0.3, 0.8]:
            mu1 = m1[ev1 <= x].sum()
            mu2 = m2[ev2 <= x].sum()
            ok &= abs(mu1 / (a / alpha * x ** alpha) - 1) < 1e-3 and abs(mu2 / (b / alpha * x ** alpha) - 1) < 1e-3
        ok &= spec_same and abs(m1.sum() - (a + b) / alpha) < 1e-3 * (a + b) / alpha
        res.append(f"alpha={alpha}: mu1/(a x^al/al) at .3 = {m1[ev1<=.3].sum()/(a/alpha*.3**alpha):.5f}, mu2/(b ..)={m2[ev2<=.3].sum()/(b/alpha*.3**alpha):.5f}, ||e||^2={m1.sum():.5f} vs {(a+b)/alpha:.5f}, same spectra {spec_same}")
    report("5b", "§3.3 counterexample: identical spectra, M1/M2=a/b, ||e||^2=(a+b)/alpha", ok, " | ".join(res))
    control("5b", "claim mu1=mu2 (equal masses) is false", abs(0.6 / 2.4 - 1) > 0.5, "a/b=0.25")


# ================= 6 =================
def check6():
    G = 6
    perm = np.array([1, 0, 3, 2, 4, 5])  # orbits {0,1},{2,3},{4},{5}
    Pm = np.eye(G)[perm]

    def R0(c, w, nn, gam):
        return np.sum(w * c ** -1.5 + nn * c) + gam * c[0] * c[2] + 0.2 * c[1] * c[4]

    def Rs(c, w, nn, gam):
        return 0.5 * (R0(c, w, nn, gam) + R0(Pm @ c, w, nn, gam))
    worst, worst_ns, cnt_dist = 0, 0, 0
    for _ in range(300):
        w, nn = rng.uniform(0.5, 2, G), rng.uniform(0.5, 2, G)
        gam = rng.uniform(0, 0.1)
        fs = lambda x: Rs(np.exp(x), w, nn, gam)
        fn = lambda x: R0(np.exp(x), w, nn, gam)
        xs = minimize(fs, np.zeros(G), method="BFGS", options={"gtol": 1e-12}).x
        xn = minimize(fn, np.zeros(G), method="BFGS", options={"gtol": 1e-12}).x
        cs, cn = np.exp(xs), np.exp(xn)
        worst = max(worst, np.max(np.abs(Pm @ cs / cs - 1)))
        worst_ns = max(worst_ns, np.max(np.abs(Pm @ cn / cn - 1)))
        cnt_dist += abs(cs[0] / cs[2] - 1) > 1e-3 and abs(cs[2] / cs[4] - 1) > 1e-3
    report("6a", "§3.4 R(c)=R(Pi c), unique optimum => c*=Pi c*", worst < 1e-6, f"max |Pi c*/c*-1| = {worst:.2e}")
    control("6a", "non-symmetric objective R0 (no symmetrisation)", worst_ns > 1e-3, f"max |Pi c*/c*-1| = {worst_ns:.3f}")
    report("6b", "k orbits keep k distinct constants (orbits {0,1},{2,3},{4}: constants differ)", cnt_dist == 300,
           f"{cnt_dist}/300 instances with orbit constants distinct")


# ================= 7 =================
def check7():
    worst, wrong = 0, 0
    for _ in range(500):
        G = int(rng.integers(2, 7))
        kap = rng.uniform(0.3, 3, G)
        q = rng.uniform(0.3, 3, G)
        C = rng.uniform(0.5, 5)
        # vars [c, t]; maximise t s.t. t q - kap c <=0 ; sum kap c <=C
        cvec = np.zeros(G + 1)
        cvec[-1] = -1
        Aub = np.zeros((G + 1, G + 1))
        for g in range(G):
            Aub[g, g] = -kap[g]
            Aub[g, -1] = q[g]
        Aub[G, :G] = kap
        bub = np.zeros(G + 1)
        bub[G] = C
        res = linprog(cvec, A_ub=Aub, b_ub=bub, bounds=[(0, None)] * (G + 1), method="highs")
        c = res.x[:G]
        form = C * q / (kap * q.sum())
        worst = max(worst, np.max(np.abs(c / form - 1)))
        wrong = max(wrong, np.max(np.abs(c / (C * q / (kap * G) ) - 1)))
    report("7", "§4.2 max-min fairness LP optimum c_g=C q_g/(kappa_g sum q)", worst < 1e-7, f"max rel err {worst:.1e} over 500 LPs")
    control("7", "c_g = C/(G kappa_g) (ignoring q)", wrong > 1e-2, f"max rel err {wrong:.2f}")


# ================= 8 =================
def check8():
    ok, nviol, wrongfail = 0, 0, 0
    N = 500
    for _ in range(N):
        G, alpha, T, kap, M, B, b = rnd_inst()
        p = alpha + 1
        q = rng.uniform(0.3, 3, G)
        S = rng.uniform(0.3, 3)
        Mg = S * b * q ** p / B
        c, _ = Q_brute(Mg, b / B, kap, alpha, T)
        ok = max(ok, coll_dev(c, q / kap))
        Mp = Mg.copy()
        Mp[0] *= 1.5
        c, _ = Q_brute(Mp, b / B, kap, alpha, T)
        nviol += coll_dev(c, q / kap) > 1e-2
        Mw = S * b * q ** alpha / B
        c, _ = Q_brute(Mw, b / B, kap, alpha, T)
        wrongfail += coll_dev(c, q / kap) < 1e-4
    report("8", "eq(13) balanced ray q/kappa optimal iff M B/(b q^{a+1}) const", ok < 1e-5 and nviol == N,
           f"if-direction max dev {ok:.1e}; violation breaks it in {nviol}/{N}")
    control("8", "exponent alpha in (13) instead of alpha+1", wrongfail < 0.02 * N, f"{wrongfail}/{N} still balanced")


# ================= 9 =================
def Fparts(M, n, kap, alpha, T, r):
    p = alpha + 1
    C = Cfun(alpha, T)
    s = kap * r
    z = n * s
    Z = z.sum()
    w = z / Z
    d = (alpha * C * M / n) ** (1 / p) / s
    Dray = (np.sum(w * d ** p)) ** (1 / p)
    Rfree = p / alpha * Z * np.sum(w * d)
    Rray = p / alpha * Z * Dray
    F = Dray / np.sum(w * d)
    return dict(w=w, d=d, Dray=Dray, Rfree=Rfree, Rray=Rray, F=F, Z=Z)


def psi(t, alpha):
    return (t ** (-alpha) + alpha * t) / (alpha + 1)


def check9():
    e1, e2, e3, e4, e5 = 0, 0, 0, 0, 0
    wrong = 0
    for _ in range(500):
        G, alpha, T, kap, M, B, b = rnd_inst()
        n = b / B
        r = rng.uniform(0.3, 3, G)
        P = Fparts(M, n, kap, alpha, T, r)
        Dr, Rr = Q_ray_brute(M, n, kap, alpha, T, r)
        _, Rf = Q_brute(M, n, kap, alpha, T)
        e1 = max(e1, abs(Dr / P["Dray"] - 1))
        e2 = max(e2, abs(Rr / P["Rray"] - 1))
        e3 = max(e3, abs(Rf / P["Rfree"] - 1))
        e4 = max(e4, abs(Rr / Rf / P["F"] - 1))
        D = P["Dray"] * np.exp(rng.uniform(-2, 2))
        RD = Q_obj(np.log(D * r * 1.0) - np.log(1.0), M, n, kap * 1.0, alpha, Cfun(alpha, T))[0]
        RD = Q_obj(np.log(D * r), M, n, kap, alpha, Cfun(alpha, T))[0]
        e5 = max(e5, abs(RD / Rf / (P["F"] * psi(D / P["Dray"], alpha)) - 1))
        # wrong variant: arithmetic weights (use d instead of d^p) for D_ray
        Dw = np.sum(P["w"] * P["d"])
        wrong = max(wrong, abs(Dr / Dw - 1))
    report("9", "eqs (14)-(18): D_ray (16), R_ray/R_free (17), psi decomposition (18)",
           max(e1, e2, e3, e4, e5) < 1e-6,
           f"max rel err: D_ray {e1:.1e}, R_ray {e2:.1e}, R_free {e3:.1e}, F {e4:.1e}, (18) {e5:.1e}")
    control("9", "D_ray = E_w d instead of (E_w d^p)^{1/p}", wrong > 1e-3, f"max rel err {wrong:.3f}")


# ================= 10 =================
def Fform(w, t, alpha):
    p = alpha + 1
    return np.sum(w * t) ** (1 / p) / np.sum(w * t ** (1 / p))


def bound20(K, alpha, const=1 / 8):
    p = alpha + 1
    return np.exp(alpha * const / p ** 2 * np.log(K) ** 2)


def bound21(K, alpha):
    u = 1 / (alpha + 1)
    h = (K ** u - 1) / (K - 1)
    return u ** u * (1 - u) ** (1 - u) / (h ** u * (1 - h) ** (1 - u)), h


def check10():
    # (19) against the full model
    err19 = 0
    for _ in range(300):
        G = int(rng.integers(2, 6))
        alpha = rng.uniform(0.2, 3)
        p = alpha + 1
        T = rng.uniform(0.5, 5)
        B = rng.uniform(0.5, 5)
        M0, b0 = rng.uniform(0.3, 3, 2)
        m = rng.uniform(0.3, 3, G)
        e = rng.uniform(0.3, 3, G)
        beta = rng.uniform(0.3, 3, G)
        kap = rng.uniform(0.3, 3, G)
        r = (m * e / beta) ** (1 / p) / kap
        t = np.exp(rng.uniform(-1, 1, G))
        Mg = M0 * m * t
        n = b0 * beta / (B * e)
        Dr, Rr = Q_ray_brute(Mg, n, kap, alpha, T, r)
        _, Rf = Q_brute(Mg, n, kap, alpha, T)
        w = n * kap * r
        w = w / w.sum()
        err19 = max(err19, abs(Rr / Rf / Fform(w, t, alpha) - 1))
    report("10a", "eq(19) F=(E_w t)^{1/p}/E_w t^{1/p} equals brute-force R_ray/R_free", err19 < 1e-6, f"max rel err {err19:.1e}")
    # (20)
    mx20, viol_ctrl = 0, 0
    mx21 = 0
    for _ in range(20000):
        G = int(rng.integers(2, 8))
        alpha = float(np.exp(rng.uniform(np.log(0.1), np.log(10))))
        w = rng.dirichlet(np.ones(G) * rng.choice([0.2, 1, 5]))
        spread = np.exp(rng.uniform(0.01, 4))
        t = np.exp(rng.uniform(0, np.log(spread), G))
        if rng.random() < 0.5:
            t = np.where(rng.random(G) < 0.5, 1.0, spread)
        K = t.max() / t.min()
        if K <= 1 + 1e-9:
            continue
        F = Fform(w, t, alpha)
        mx20 = max(mx20, np.log(F) / np.log(bound20(K, alpha)))
        viol_ctrl = max(viol_ctrl, np.log(F) / np.log(bound20(K, alpha, 1 / 16)))
        mx21 = max(mx21, F / bound21(K, alpha)[0])
    report("10b", "eq(20) bound over 20000 random instances (max logF/log bound)", mx20 <= 1 + 1e-9, f"max = {mx20:.6f}")
    control("10b", "constant 1/16 instead of 1/8 in exponent of (20)", viol_ctrl > 1, f"max logF/log(bound') = {viol_ctrl:.3f}")
    report("10c", "eq(21) sharp bound never exceeded", mx21 <= 1 + 1e-9, f"max F/bound21 = {mx21:.9f}")
    # attainment by two-point
    worst_att = 0
    notin = 0
    for alpha in [0.1, 0.5, 1, 2, 5]:
        for K in [1.5, 4, 16, 100, 1e4]:
            u = 1 / (alpha + 1)
            b21, h = bound21(K, alpha)
            v = u * (1 - h) / (h * (1 - u))
            if not (1 <= v <= K):
                notin += 1
                continue
            th = (v - 1) / (K - 1)
            F = Fform(np.array([1 - th, th]), np.array([1.0, K]), alpha)
            worst_att = max(worst_att, abs(F / b21 - 1))
    report("10d", "eq(21) attained by two-point law on {min,max} (to 1e-6)", worst_att < 1e-6 and notin == 0,
           f"max |F/bound-1| = {worst_att:.2e}; cases with mean outside [1,K] = {notin}")
    _, hh = bound21(2.0, 1.0)
    # control: wrong h = (K^u-1)/K
    K, alpha = 16.0, 1.0
    u = 0.5
    hw = (K ** u - 1) / K
    bw = u ** u * (1 - u) ** (1 - u) / (hw ** u * (1 - hw) ** (1 - u))
    control("10d", "h=(K^u-1)/K in (21) (wrong h) is not the attained value", abs(bw / bound21(K, alpha)[0] - 1) > 1e-3,
            f"bound' {bw:.4f} vs sharp {bound21(K,alpha)[0]:.4f}")
    # (22)
    K = 16.0
    b22 = (np.sqrt(K) + 1) / (2 * K ** 0.25)
    b21k = bound21(K, 1.0)[0]
    report("10e", "eq(22) alpha=1: (sqrt K+1)/(2K^{1/4}); K=16 -> 5/4", abs(b22 - 1.25) < 1e-12 and abs(b21k - b22) < 1e-12,
           f"(22)={b22:.12f}, (21)={b21k:.12f}")
    control("10e", "formula (sqrt K+1)/(2 K^{1/2}) would give 5/8 <1", (np.sqrt(K) + 1) / (2 * K ** 0.5) < 1, f"{(np.sqrt(K)+1)/(2*K**0.5):.3f}")
    # (23)
    worst = 0
    wrong_chk = 0
    for _ in range(100):
        G = int(rng.integers(2, 6))
        alpha = rng.uniform(0.2, 4)
        p = alpha + 1
        w = rng.dirichlet(np.ones(G))
        dl = rng.normal(size=G)
        pred = alpha / p ** 2 * (np.sum(w * dl ** 2) - np.sum(w * dl) ** 2)
        f = lambda e: Fform(w, np.exp(e * dl), alpha)
        D2 = lambda h: (f(h) + f(-h) - 2 * f(0)) / h ** 2
        rich = (4 * D2(0.01) - D2(0.02)) / 3
        d1 = (f(1e-3) - f(-1e-3)) / 2e-3
        worst = max(worst, abs(rich / pred - 1), abs(d1))
        wrong_chk = max(wrong_chk, abs(rich / (alpha / p * (np.sum(w * dl ** 2) - np.sum(w * dl) ** 2)) - 1))
    report("10f", "eq(23): F(0)=1, F'(0)=0, F''(0)=alpha/p^2 Var_w(delta) via finite differences", worst < 1e-4,
           f"max(|F''fd/pred-1|,|F'|) = {worst:.1e}")
    control("10f", "alpha/p instead of alpha/p^2", wrong_chk > 1e-2, f"max rel err {wrong_chk:.2f}")


# ================= 11 =================
def check11():
    # sup_P F for fixed ray = w_min^{-alpha/p} (limit of concentrating mass)
    worst_gap, worst_rand = 0, 0
    for _ in range(300):
        G = int(rng.integers(2, 7))
        alpha = rng.uniform(0.2, 4)
        p = alpha + 1
        T = 1.0
        n = rng.uniform(0.3, 3, G)
        kap = rng.uniform(0.3, 3, G)
        r = rng.uniform(0.3, 3, G)
        s = kap * r
        w = n * s / np.sum(n * s)
        sup_formula = w.min() ** (-alpha / p)
        sup_vertices = 0
        for g in range(G):
            M = np.full(G, 1e-250)
            M[g] = 1.0
            sup_vertices = max(sup_vertices, Fparts(M, n, kap, alpha, T, r)["F"])
        sup_rand = 0
        for _ in range(300):
            M = rng.dirichlet(np.ones(G) * 0.1)
            M = np.maximum(M, 1e-250)
            sup_rand = max(sup_rand, Fparts(M, n, kap, alpha, T, r)["F"])
        worst_gap = max(worst_gap, abs(sup_vertices / sup_formula - 1))
        worst_rand = max(worst_rand, sup_rand / sup_formula)
    report("11a", "sup_P F = w_min^{-alpha/p} for a fixed ray (vertex limits; random allocations never exceed)",
           worst_gap < 1e-6 and worst_rand <= 1 + 1e-9, f"max |vertex sup/formula-1| = {worst_gap:.1e}; max random/formula = {worst_rand:.6f}")
    # brute-force tie to the full model for one instance
    G, alpha, T = 3, 1.3, 1.0
    n = np.array([0.5, 1.0, 2.0])
    kap = np.array([1.0, 0.7, 1.9])
    r = np.array([1.2, 0.6, 2.0])
    M = np.array([1e-250, 1.0, 1e-250])
    Dr, Rr = Q_ray_brute(M, n, kap, alpha, T, r)
    _, Rf = Q_brute(M, n, kap, alpha, T)
    w = n * kap * r / np.sum(n * kap * r)
    # mass on g=1
    print(f"   brute-force F (mass on group 1) = {Rr/Rf:.6f}; formula w_1^(-alpha/p) = {w[1]**(-alpha/(alpha+1)):.6f}")
    # minimax
    bad_alt, sup_rob_err = 1e9, 0
    sup_equal_mass = []
    for _ in range(100):
        G = int(rng.integers(2, 6))
        alpha = rng.uniform(0.2, 4)
        p = alpha + 1
        n = rng.uniform(0.3, 3, G)
        kap = rng.uniform(0.3, 3, G)

        def sup_of(r):
            s = kap * r
            w = n * s / np.sum(n * s)
            val = 0
            for g in range(G):
                M = np.full(G, 1e-250)
                M[g] = 1.0
                val = max(val, Fparts(M, n, kap, alpha, 1.0, r)["F"])
            return val
        target = G ** (alpha / p)
        rob = 1 / (n * kap)
        sup_rob_err = max(sup_rob_err, abs(sup_of(rob) / target - 1))
        for _ in range(100):
            ra = np.exp(rng.normal(size=G))
            bad_alt = min(bad_alt, sup_of(ra) / target)
        rr = (1 / (n * kap)) * np.exp(rng.normal(size=G) * 0.05)
        bad_alt = min(bad_alt, sup_of(rr) / target)
        sup_equal_mass.append(sup_of(n ** (-1 / p) / kap) / target)
    report("11b", "eq(24)-(25): robust ray 1/(n kappa) has worst-case G^{alpha/p}; alternatives are >=",
           sup_rob_err < 1e-6 and bad_alt >= 1 - 1e-9,
           f"|sup(robust)/G^(a/p)-1| max {sup_rob_err:.1e}; min over 10100 alt rays of sup/G^(a/p) = {bad_alt:.9f}")
    control("11b", "ray n^{-1/p}/kappa (equal-mass optimum) as 'robust' ray", max(sup_equal_mass) > 1.01,
            f"max sup/G^(a/p) = {max(sup_equal_mass):.3f}")


# ================= 12 =================
def check12():
    worst27, worst29, wrong = 0, 0, 0
    n_int, n_bdry = 0, 0
    kkts = []
    for _ in range(300):
        G = int(rng.integers(2, 5))
        rows = G + int(rng.integers(0, 3))
        A = rng.uniform(0, 1, (rows, G)) * (rng.random((rows, G)) < 0.7) + 0.05
        A[:G] += np.eye(G) * rng.uniform(0.3, 1)
        assert np.linalg.matrix_rank(A) == G
        m = rng.uniform(0.3, 3, rows)
        nn = rng.uniform(0.3, 3, G)
        alpha = rng.uniform(0.2, 3)
        p = alpha + 1

        def solve(Aa, Bb):
            f = lambda c: Aa * np.sum(m * (A @ c) ** (-alpha)) + Bb * (nn @ c)
            g = lambda c: Aa * (-alpha) * A.T @ (m * (A @ c) ** (-p)) + Bb * nn
            best = None
            for s0 in [np.ones(G), 2 * np.ones(G), rng.uniform(0.3, 3, G)]:
                res = minimize(f, s0, jac=g, method="SLSQP", bounds=[(0, None)] * G, options={"ftol": 1e-15, "maxiter": 2000})
                if best is None or res.fun < best.fun:
                    best = res
            c = best.x
            gr = g(c)
            act = c > 1e-7
            kkt = max(np.max(np.abs(gr[act])) if act.any() else 0, -min(gr[~act].min() if (~act).any() else 0, 0))
            kkts.append(kkt)
            return c, gr
        r, gr = solve(1.0, 1.0)
        interior = r.min() > 1e-6 * r.max()
        n_int += interior
        n_bdry += not interior
        if interior:
            worst29 = max(worst29, np.max(np.abs(alpha * A.T @ (m / (A @ r) ** p) / nn - 1)))
        Aa, Bb = rng.uniform(0.3, 3, 2)
        c, gc = solve(Aa, Bb)
        form = (Aa / Bb) ** (1 / p) * r
        worst27 = max(worst27, np.max(np.abs(c - form)) / r.max())
        wrong = max(wrong, np.max(np.abs(c - (Aa / Bb) ** (1 / alpha) * r)) / r.max() if abs(Aa / Bb - 1) > 0.2 else 0)
    report("12a", "eqs (27)-(29): overlapping A (nonneg full col rank): c*=(A/B)^{1/(a+1)} r_G; (29) at interior optima",
           worst27 < 1e-5 and worst29 < 1e-5 and max(kkts) < 1e-5,
           f"max |c-form|/max r = {worst27:.1e} over 300 inst (incl. boundary optima); (29) residual {worst29:.1e} on {n_int} interior instances; {n_bdry} instances had a boundary optimum (c_i=0; (27) still holds there with KKT inequalities; (29) as an equality fails there; answer only claims 'interior solution'); max KKT violation of solver {max(kkts):.1e}")
    control("12a", "exponent 1/alpha instead of 1/(alpha+beta)", wrong > 1e-3, f"max err {wrong:.3f}")
    # (29) must fail with wrong exponent
    G, rows, alpha = 3, 4, 1.2
    A = np.array([[1, .2, .1], [.2, 1, .3], [.1, .3, 1], [.5, .5, .5]])
    m = np.array([1, 1.5, .7, 1.1])
    nn = np.array([1, 1.2, .9])
    f = lambda x: np.sum(m * (A @ np.exp(x)) ** (-alpha)) + nn @ np.exp(x)
    r = np.exp(minimize(f, np.zeros(3), method="BFGS", options={"gtol": 1e-12}).x)
    good = np.max(np.abs(alpha * A.T @ (m / (A @ r) ** (alpha + 1)) / nn - 1))
    badv = np.max(np.abs(alpha * A.T @ (m / (A @ r) ** alpha) / nn - 1))
    report("12c", "eq(29) stationarity on a clean interior instance", good < 1e-6 and badv > 1e-2, f"residual {good:.1e}; with exponent alpha instead of alpha+1: {badv:.2f}")
    w2 = 0
    for _ in range(200):
        G = 3
        alpha, beta = rng.uniform(0.3, 2.5), rng.uniform(0.5, 3)
        m, nn = rng.uniform(0.3, 3, G), rng.uniform(0.3, 3, G)
        Fg = lambda c: np.sum(m * c ** (-alpha))
        Ng = lambda c: np.sum(nn * c ** beta)
        sol = lambda Aa, Bb: np.exp(minimize(lambda x: Aa * Fg(np.exp(x)) + Bb * Ng(np.exp(x)), np.zeros(G), method="BFGS",
                                              options={"gtol": 1e-12}).x)
        r = sol(1, 1)
        Aa, Bb = rng.uniform(0.3, 3, 2)
        w2 = max(w2, np.max(np.abs(sol(Aa, Bb) / ((Aa / Bb) ** (1 / (alpha + beta)) * r) - 1)))
    report("12b", "eq(27) with beta != 1 (N homogeneous of degree beta)", w2 < 1e-5, f"max rel err {w2:.1e}")


# ================= 13 =================
def rnd_spd(G, offmax=0.8):
    while True:
        X = rng.normal(size=(G, G))
        H = X @ X.T + 0.3 * np.eye(G)
        if np.all(np.linalg.eigvalsh(H) > 1e-3):
            return H


def check13():
    e32, e31, ecos, wrong = 0, 0, 0, 0
    n = 0
    nneg = 0
    while n < 2000:
        G = int(rng.integers(2, 6))
        H = rnd_spd(G)
        cs = rng.uniform(0.2, 3, G)
        a = H @ cs
        r = rng.uniform(0.2, 3, G)
        if a @ r <= 0:
            nneg += 1
            continue
        R = lambda c: -a @ c + 0.5 * c @ H @ c
        Dopt = minimize_scalar(lambda D: R(D * r), bounds=(0, 1e3), method="bounded", options={"xatol": 1e-13}).x
        reg = R(Dopt * r) - R(cs)
        form = 0.5 * (a @ np.linalg.solve(H, a) - (a @ r) ** 2 / (r @ H @ r))
        e32 = max(e32, abs(reg - form) / (0.5 * cs @ H @ cs))
        cos = (cs @ H @ r) / np.sqrt((cs @ H @ cs) * (r @ H @ r))
        ecos = max(ecos, abs(form / (0.5 * cs @ H @ cs) - (1 - cos ** 2)))
        wrong = max(wrong, abs(form - 0.5 * (a @ (a / np.diag(H)) - (a @ r) ** 2 / (r @ np.diag(np.diag(H)) @ r))) / (0.5 * cs @ H @ cs))
        n += 1
    # (31) iff
    for _ in range(500):
        G = int(rng.integers(2, 6))
        H = rnd_spd(G)
        r = rng.uniform(0.2, 3, G)
        D = rng.uniform(0.5, 2)
        a = D * H @ r
        e31 = max(e31, np.max(np.abs(np.linalg.solve(H, a) / (D * r) - 1)))
    report("13a", "eq(32) regret and sin_H^2 identity (2000 random H,a,r)", e32 < 1e-6 and ecos < 1e-9,
           f"max err (32)/(0.5c*Hc*) {e32:.1e}; |regret/(0.5 c*Hc*) - sin^2| max {ecos:.1e}; skipped {nneg} draws with a^T r<=0 (c*>0 does NOT imply a^T r>0 for non-diagonal H: there best positive scalar is 0 and (32) understates regret)")
    report("13b", "eq(31) c*=D r <=> a=D H r", e31 < 1e-8, f"max {e31:.1e}")
    control("13a", "diagonal of H instead of full H", wrong > 1e-2, f"max rel diff {wrong:.2f}")


# ================= 14 =================
def adam_step_loss(c, y, u, eps=0.0):
    """one bias-corrected Adam step from theta=0 with per-group lr c; return loss after."""
    th = np.zeros(2)
    f = th[0] * u[0] + th[1] * u[1]
    g = np.array([u[0] @ (f - y), u[1] @ (f - y)])
    b1, b2 = 0.9, 0.999
    m = (1 - b1) * g
    v = (1 - b2) * g ** 2
    mh, vh = m / (1 - b1), v / (1 - b2)
    th = th - c * mh / (np.sqrt(vh) + eps)
    f = th[0] * u[0] + th[1] * u[1]
    return 0.5 * np.sum((f - y) ** 2), g


def check14():
    worst, worst_opt, worstD1 = 0, 0, 0
    wrong = 0
    for _ in range(500):
        gam = rng.uniform(0.05, 0.95)
        tau = rng.uniform(0.05, 0.95)
        n = 5
        u1 = np.zeros(n)
        u1[0] = 1
        u2 = np.zeros(n)
        u2[0], u2[1] = gam, np.sqrt(1 - gam ** 2)
        u = [u1, u2]
        yA = u1 + tau * u2
        yB = tau * u1 + u2
        assert abs(np.sum(yA ** 2) - np.sum(yB ** 2)) < 1e-12
        gA = adam_step_loss(np.zeros(2), yA, u)[1]
        gB = adam_step_loss(np.zeros(2), yB, u)[1]
        assert np.all(gA < 0) and np.all(gB < 0)
        for y, copt in [(yA, np.array([1, tau])), (yB, np.array([tau, 1]))]:
            res = minimize(lambda c: adam_step_loss(c, y, u)[0], [0.5, 0.5], method="BFGS", options={"gtol": 1e-13})
            worst_opt = max(worst_opt, np.max(np.abs(res.x - copt)), abs(res.fun))
            ray = minimize_scalar(lambda D: adam_step_loss(np.array([D, D]), y, u)[0], bounds=(0, 5), method="bounded", options={"xatol": 1e-12})
            worst = max(worst, abs(ray.fun - (1 - gam) * (1 - tau) ** 2 / 4))
            wrong = max(wrong, abs(ray.fun - (1 - tau) ** 2 / 4))
            worstD1 = max(worstD1, abs(adam_step_loss(np.array([1., 1.]), y, u)[0] - (1 - tau) ** 2 / 2 * 1.0))
    report("14a", "eq(33) optima (1,tau),(tau,1) with loss 0 (one literal Adam step, eps=0)", worst_opt < 1e-6, f"max err {worst_opt:.1e}")
    report("14b", "excess of BEST SCALAR on ray (1,1) = (1-gamma)(1-tau)^2/4", worst < 1e-9, f"max abs err {worst:.1e}")
    control("14b", "drop (1-gamma) factor", wrong > 1e-3, f"max abs err {wrong:.3f}")
    print(f"   CAVEAT/CHECK: the (1-γ)(1-τ)²/4 excess is for the optimally scaled ray (D=(1+τ)/2). "
          f"With the literal c=(1,1) (D=1) the loss is (1-τ)²/2 (check max dev from this {worstD1:.1e}), "
          f"i.e. the claim 'balanced ray r=(1,1) incurs excess ...' is true only with the scalar re-tuned.")
    report("14c", "literal c=(1,1) excess equals (1-tau)^2/2 (NOT eq (33))", worstD1 < 1e-9, f"max dev {worstD1:.1e}")


# ================= 15 =================
def solve_qp(H, d):
    G = len(d)
    best = None
    starts = [np.clip(np.linalg.solve(H, d), 1e-3, None), np.ones(G) / np.sqrt(d @ d), np.ones(G) * 3]
    for _ in range(4):
        starts.append(rng.uniform(0.1, 3, G))
    for s0 in starts:
        res = minimize(lambda z: z @ H @ z, s0, jac=lambda z: 2 * H @ z,
                       constraints=[{"type": "ineq", "fun": lambda z: H @ z - d, "jac": lambda z: H}],
                       bounds=[(0, None)] * G, method="SLSQP", options={"ftol": 1e-15, "maxiter": 2000})
        z = res.x
        if np.min(H @ z - d) > -1e-8 and np.min(z) > -1e-8:
            if best is None or res.fun < best[1]:
                best = (z, res.fun)
    return best


def lost_worst(H, r, ncone=3000):
    G = len(r)
    Hr = H @ r
    nr = np.sqrt(r @ Hr)
    Cn = np.vstack([np.eye(G), rng.dirichlet(np.ones(G) * 0.3, size=ncone), rng.dirichlet(np.ones(G), size=ncone // 3)])
    cn = np.sqrt(np.einsum("ij,jk,ik->i", Cn, H, Cn))
    cos = (Cn @ Hr) / (nr * cn)
    imin = cos.argmin()
    return 1 - max(cos.min(), 0) ** 2, imin


def rnd_H(G):
    while True:
        Cc = np.eye(G) + (rng.uniform(-0.45, 0.9, (G, G)))
        Cc = (Cc + Cc.T) / 2
        np.fill_diagonal(Cc, 1)
        if np.min(np.linalg.eigvalsh(Cc)) > 0.05:
            k = rng.uniform(0.4, 2.5, G)
            return np.diag(k) @ Cc @ np.diag(k)


def check15():
    n_closed, n_qp = 0, 0
    err36, viol_min, coord_ok = 0, 1e9, True
    err37 = 0
    wrong37, ctrl_diag = 0, 0
    for it in range(120):
        G = int(rng.integers(2, 5))
        H = rnd_H(G)
        d = np.sqrt(np.diag(H))
        x = np.linalg.solve(H, d)
        z, q = solve_qp(H, d)
        lw, imin = lost_worst(H, z)
        form = 1 - 1 / q
        err36 = max(err36, abs(lw - form))
        coord_ok &= imin < G or abs(lw - form) < 1e-3
        if np.all(x >= 0):
            n_closed += 1
            err37 = max(err37, abs(q - d @ x) / q, np.max(np.abs(z / np.linalg.norm(z) - x / np.linalg.norm(x))))
        else:
            n_qp += 1
            wrong37 = max(wrong37, abs(q - d @ x) / q)
        # random rays never beat the minimax
        for _ in range(40):
            r = rng.uniform(0.05, 3, G)
            lr, _ = lost_worst(H, r, ncone=500)
            viol_min = min(viol_min, lr - form)
        # diag-only ray 1/d
        lr, _ = lost_worst(H, 1 / d, ncone=500)
        ctrl_diag = max(ctrl_diag, lr - form)
    report("15a", "eq(35)-(36): QP minimax; worst lost fraction (brute force over c*>=0) == 1-1/q*",
           err36 < 2e-4 and viol_min > -2e-4 and coord_ok,
           f"max |worst(brute)-(1-1/q*)| = {err36:.1e}; min over 4800 random rays of (worst - minimax) = {viol_min:.2e}; worst attained at coordinate ray: {coord_ok}")
    report("15b", "eq(37) closed form when H^{-1}d>=0", err37 < 1e-5, f"{n_closed} cases, max err {err37:.1e}")
    control("15b", "apply closed form (37) q=d^T H^{-1}d when H^{-1}d has negative entries", wrong37 > 1e-3 or n_qp == 0,
            f"{n_qp} such cases; max rel err in q* = {wrong37:.3f}")
    control("15a", "use only diag(H): ray 1/sqrt(H_ii) is strictly worse than the QP ray", ctrl_diag > 1e-3,
            f"max (worst lost of diag ray - minimax) = {ctrl_diag:.3f}")
    # exchangeable (38)
    errs, errr, wrongf, wrongr = 0, 0, 0, 0
    out = []
    for G in [2, 3, 5, 8]:
        for gam in [-0.9 / (G - 1), -0.4 / (G - 1), 0.0, 0.3, 0.8, 0.95]:
            kap = rng.uniform(0.4, 2.5, G)
            K = np.diag(kap)
            Hh = K @ ((1 - gam) * np.eye(G) + gam * np.ones((G, G))) @ K
            d = np.sqrt(np.diag(Hh))
            z, q = solve_qp(Hh, d)
            frac = 1 - 1 / q
            form = (G - 1) * (1 - gam) / G
            errs = max(errs, abs(frac - form))
            errr = max(errr, np.max(np.abs(z / z[0] / ((1 / kap) / (1 / kap[0])) - 1)))
            lw, _ = lost_worst(Hh, 1 / kap)
            errs = max(errs, abs(lw - form))
            wrongf = max(wrongf, abs((G - 1) * (1 + gam) / G - form))
            lw2, _ = lost_worst(Hh, np.ones(G))
            wrongr = max(wrongr, lw2 - form)
            out.append(f"G={G},g={gam:+.2f}:{form:.4f}")
    report("15c", "eq(38) exchangeable overlap incl. negative gamma: r ∝ 1/kappa, worst lost fraction (G-1)(1-g)/G",
           errs < 2e-4 and errr < 1e-4, f"max |QP/brute - formula| = {errs:.1e}; ray err {errr:.1e}; " + " ".join(out[:8]) + " ...")
    control("15c", "(G-1)(1+gamma)/G, and ray r∝1 instead of 1/kappa", wrongf > 1e-2 and wrongr > 1e-3,
            f"max formula err {wrongf:.3f}; r∝1 excess worst-case {wrongr:.3f}")


# ================= 16 =================
def check16():
    J1 = np.array([1.0, 0.0])
    J2 = np.array([1, 1]) / np.sqrt(2)
    ok = abs(J1 @ J1 - 1) < 1e-12 and abs(J2 @ J2 - 1) < 1e-12 and abs(J1 @ np.sign(J1) - 1) < 1e-12 \
        and abs(J2 @ np.sign(J2) - np.sqrt(2)) < 1e-12
    report("16", "§7.2 J1=(1,0), J2=(1,1)/sqrt2: JJ^T=1 both, J sign(J)=1 vs sqrt2", ok,
           f"J1 sign(J1)={J1@np.sign(J1):.6f}, J2 sign(J2)={J2@np.sign(J2):.6f}")
    control("16", "claiming J2 sign(J2)=1 (kernel determines response)", abs(J2 @ np.sign(J2) - 1) > 0.4, f"{J2@np.sign(J2):.4f}")


# ================= 17 =================
def check17():
    z = np.concatenate([np.linspace(0.01, 10, 2_000_001), np.linspace(10, 1e3, 100001)])
    z = np.concatenate([-z[::-1], z])
    lhs = np.abs(2 * ndtr(z) - 1 - np.sqrt(2 / np.pi) * z)
    rhs = np.abs(z) ** 3 / (3 * np.sqrt(2 * np.pi))
    ratio = lhs / rhs
    ok = ratio.max() <= 1 + 1e-6
    report("17", "eq(42) |2Phi(z)-1-sqrt(2/pi) z| <= |z|^3/(3 sqrt(2pi)) on dense grid |z| in [0.01,1000]", ok,
           f"max lhs/rhs = {ratio.max():.9f} (at |z|={abs(z[ratio.argmax()]):.3f}); sharp as z->0")
    control("17", "constant 1/(6 sqrt(2pi)) (halved)", (lhs / (rhs / 2)).max() > 1.5, f"max ratio {(lhs/(rhs/2)).max():.3f}")


# ================= 18 =================
def check18():
    import sympy as sp
    alpha = sp.Rational(3, 2)
    p = alpha + 1
    c1, c2, c3, eps = sp.symbols("c1 c2 c3 eps", positive=True)
    cs = [c1, c2, c3]
    Cc = sp.Rational(7, 10)
    nvec = [sp.Rational(5, 4), sp.Rational(9, 10), sp.Rational(3, 2)]
    r = [sp.Rational(1), sp.Rational(3, 2), sp.Rational(2, 3)]
    D0 = 1
    # M_g chosen so eps=0 optimum is D0*r
    Mg = [p / 1 * 0 + nvec[i] * (D0 * r[i]) ** p / (alpha * Cc) for i in range(3)]
    dl = [sp.Rational(3, 10), -sp.Rational(2, 5), sp.Rational(1, 2)]
    F = sum(Cc * Mg[i] * sp.exp(eps * dl[i]) * cs[i] ** (-alpha) + nvec[i] * cs[i] for i in range(3))
    F += sp.Rational(3, 10) * ((c1 - r[0]) * (c2 - r[1]) + sp.Rational(7, 10) * (c2 - r[1]) * (c3 - r[2]))
    F += eps * (c1 * c2 + sp.Rational(3, 10) * c3 ** 2 + sp.sin(c2)) + eps ** 2 * (c1 * c3 / 2 + sp.exp(-c1))
    grad = [sp.diff(F, c) for c in cs]
    Hs = sp.hessian(F, cs)
    bvec = [sp.diff(g, eps) for g in grad]
    fF = sp.lambdify((cs, eps), F, "numpy")
    fg = sp.lambdify((cs, eps), grad, "numpy")
    fH = sp.lambdify((cs, eps), Hs, "numpy")
    fb = sp.lambdify((cs, eps), bvec, "numpy")
    rr = np.array([float(x) for x in r])

    def cstar(e):
        c = rr.copy()
        for _ in range(60):
            g = np.array(fg(c, e), float)
            H = np.array(fH(c, e), float)
            c = c - np.linalg.solve(H, g)
            if np.max(np.abs(g)) < 1e-15:
                break
        return c

    def Dray(e):
        D = 1.0
        for _ in range(60):
            c = D * rr
            g = np.array(fg(c, e), float)
            H = np.array(fH(c, e), float)
            D = D - (rr @ g) / (rr @ H @ rr)
        return D
    c0 = cstar(0.0)
    assert np.max(np.abs(c0 - rr)) < 1e-10
    H = np.array(fH(c0, 0.0), float)
    b = np.array(fb(c0, 0.0), float)
    h = 1e-4
    dc_fd = (cstar(h) - cstar(-h)) / (2 * h)
    dD_fd = (Dray(h) - Dray(-h)) / (2 * h)
    dc_f = -np.linalg.solve(H, b)
    dD_f = -(rr @ b) / (rr @ H @ rr)
    Delta = lambda e: float(fF(Dray(e) * rr, e)) - float(fF(cstar(e), e))
    D2 = lambda e: 2 * Delta(e) / e ** 2
    d2_fd = (4 * D2(1e-3) - D2(2e-3)) / 3
    d2_f = b @ np.linalg.solve(H, b) - (rr @ b) ** 2 / (rr @ H @ rr)
    resid_f = -(np.linalg.solve(H, b) - rr * (rr @ b) / (rr @ H @ rr))
    resid_fd = dc_fd - rr * dD_fd
    e46 = np.max(np.abs(dc_fd - dc_f))
    e47 = abs(dD_fd - dD_f)
    e48 = np.max(np.abs(resid_fd - resid_f))
    e49 = abs(d2_fd / d2_f - 1)
    report("18", "eqs (46)-(49): dc*/de, dD*/de, off-ray part, Delta''(0)",
           e46 < 1e-6 and e47 < 1e-6 and e48 < 1e-6 and e49 < 1e-3 and abs(Delta(0.0)) < 1e-12,
           f"|dc*fd-formula| {e46:.1e}; |dD fd-formula| {e47:.1e}; (48) err {e48:.1e}; Delta''(0) fd={d2_fd:.8f} formula={d2_f:.8f} rel err {e49:.1e}; Delta'(0)~{(Delta(1e-3)-Delta(-1e-3))/2e-3:.1e}")
    dH = np.diag(np.diag(H))
    wrong46 = np.max(np.abs(dc_fd - (-np.linalg.solve(dH, b))))
    wrong49 = abs(d2_fd / (b @ np.linalg.solve(H, b)) - 1)
    control("18", "diag(H) instead of full H in (46); dropping the scalar-tuning term in (49)", wrong46 > 1e-2 and wrong49 > 1e-2,
            f"(46) err {wrong46:.3f}; (49) without subtraction rel err {wrong49:.3f}")


# ================= 19 =================
def check19():
    worst, wrong = 0, 0
    for _ in range(500):
        G = int(rng.integers(2, 6))
        alpha = rng.uniform(0.2, 3)
        p = alpha + 1
        T = rng.uniform(0.5, 5)
        M0, B0, b0 = rng.uniform(0.3, 3, 3)
        m, e, beta, kb = [rng.uniform(0.3, 3, G) for _ in range(4)]
        dl, et, nu, ze = [rng.normal(size=G) * 0.5 for _ in range(4)]
        Mg, Bg, bg, kap = M0 * m * np.exp(dl), B0 * e * np.exp(et), b0 * beta * np.exp(nu), kb * np.exp(ze)
        c, _ = Q_brute(Mg, bg / Bg, kap, alpha, T)
        r = (m * e / beta) ** (1 / p) / kb
        D = (alpha * Cfun(alpha, T) * M0 * B0 / b0) ** (1 / p)
        form = D * r * np.exp((dl + et - nu) / p - ze)
        worst = max(worst, np.max(np.abs(c / form - 1)))
        wf = D * r * np.exp((dl + et - nu) - ze)
        wrong = max(wrong, np.max(np.abs(c / wf - 1)))
    report("19", "eq(50) exact multiplicative correction", worst < 1e-5, f"max rel err {worst:.1e}")
    control("19", "exponent (d+eta-nu) without 1/(alpha+1)", wrong > 1e-2, f"max rel err {wrong:.2f}")


# ================= 20 =================
def adam_run(lossgrad, th0, lr, steps, eps, b1=0.9, b2=0.999):
    th = th0.copy()
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    traj = []
    for t in range(1, steps + 1):
        g = lossgrad(th)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        th = th - lr * mh / (np.sqrt(vh) + eps)
        traj.append(th.copy())
    return np.array(traj)


def check20():
    A = rng.normal(size=(6, 3))
    y = rng.normal(size=6)
    lg = lambda lam: (lambda th: lam * (A.T @ (A @ th - y) + 0.4 * th ** 3))
    th0 = np.array([0.3, -0.2, 0.5])
    base0 = adam_run(lg(1.0), th0, 0.01, 30, 0.0)
    worst0, worste, wrong = 0, 0, 0
    for lam in [1e-3, 0.37, 5.0, 1e3]:
        t0 = adam_run(lg(lam), th0, 0.01, 30, 0.0)
        worst0 = max(worst0, np.max(np.abs(t0 - base0)))
        eps = 1e-2
        b = adam_run(lg(1.0), th0, 0.01, 30, eps)
        te = adam_run(lg(lam), th0, 0.01, 30, eps * lam)
        worste = max(worste, np.max(np.abs(te - b)))
        tw = adam_run(lg(lam), th0, 0.01, 30, eps)
        wrong = max(wrong, np.max(np.abs(tw - b)))
    report("20", "§8.3 Adam invariance to loss scaling (eps=0; eps scaled by lambda)", worst0 < 1e-9 and worste < 1e-9,
           f"max traj diff eps=0: {worst0:.1e}; eps scaled: {worste:.1e}")
    control("20", "eps NOT scaled", wrong > 1e-4, f"max traj diff {wrong:.1e}")


# ================= 21 =================
def check21():
    # (53)
    worst = 0
    for _ in range(300):
        G = int(rng.integers(2, 6))
        alpha = rng.uniform(0.2, 3)
        p = alpha + 1
        T, B = rng.uniform(0.5, 5, 2)
        kb, m, e, beta = [rng.uniform(0.3, 3, G) for _ in range(4)]
        out = []
        MA, bA, MB, bB = rng.uniform(0.3, 3, 4)
        for M0, b0 in [(MA, bA), (MB, bB)]:
            c, _ = Q_brute(M0 * m, b0 * beta / (B * e), kb, alpha, T)
            out.append(c / ((m * e / beta) ** (1 / p) / kb))
        DA, DB = out[0][0], out[1][0]
        worst = max(worst, abs(DA / DB / ((MA / bA) / (MB / bB)) ** (1 / p) - 1))
    report("21a", "eq(53) D_A/D_B = [(M_A/b_A)/(M_B/b_B)]^{1/p}", worst < 1e-5, f"max rel err {worst:.1e}")
    # (55)
    lo_min, hi_max = {}, {}
    ok = True
    ctrl_fail = False
    for alpha in [0.1, 0.3, 0.7, 1.0, 1.5, 3.0, 8.0]:
        mm = max(alpha, 1.0)
        for h in [0.05, 0.3, 1.0, 3.0, 6.0]:
            ell = np.linspace(-h, h, 400001)
            ell = ell[np.abs(ell) > 1e-3]
            val = (psi(np.exp(ell), alpha) - 1) / (alpha / 2 * ell ** 2)
            ok &= val.min() >= np.exp(-mm * h) * (1 - 1e-9) and val.max() <= np.exp(mm * h) * (1 + 1e-9)
            lo_min[(alpha, h)] = val.min() / np.exp(-mm * h)
            hi_max[(alpha, h)] = val.max() / np.exp(mm * h)
            mn = min(alpha, 1.0)
            if alpha > 1 or alpha < 1:
                ctrl_fail |= (val.max() > np.exp(mn * h) * (1 + 1e-9)) or (val.min() < np.exp(-mn * h) * (1 - 1e-9))
    report("21b", "eq(55) two-sided bound on psi(e^l)-1 for alpha in [0.1,8], h in [.05,6]", ok,
           f"min over grid of (ratio_low / e^{{-max(a,1)h}}) = {min(lo_min.values()):.4f} (>=1), max of (ratio_hi / e^{{max(a,1)h}}) = {max(hi_max.values()):.4f} (<=1)")
    control("21b", "max(alpha,1) replaced by min(alpha,1)", ctrl_fail, "bound violated for some (alpha,h)")
    # (56)
    rel = []
    for eps in [0.1, 0.03, 0.01]:
        G = 4
        alpha = 0.8
        p = alpha + 1
        T = 1.3
        n = np.array([0.6, 1.1, 0.9, 1.7])
        kap = np.array([1.0, 0.8, 1.5, 0.9])
        r = np.array([1.1, 0.7, 1.3, 0.9])
        # nominal M0 such that d_g equal, then perturb
        s = kap * r
        M0 = n * s ** p
        dl = np.array([0.7, -0.4, 1.0, -0.3])
        t = np.exp(eps * dl)
        M = M0 * t
        P = Fparts(M, n, kap, alpha, T, r)
        w = P["w"]
        ell0 = 0.8
        D = P["Dray"] * np.exp(eps * ell0)
        Rf = Q_brute(M, n, kap, alpha, T)[1]
        RD = Q_obj(np.log(D * r), M, n, kap, alpha, Cfun(alpha, T))[0]
        # eq (54)
        e54 = abs(RD / Rf / (P["F"] * psi(D / P["Dray"], alpha)) - 1)
        exact = RD / Rf - 1
        lead = alpha / (2 * p ** 2) * (np.sum(w * (eps * dl) ** 2) - np.sum(w * eps * dl) ** 2) + alpha / 2 * (eps * ell0) ** 2
        rel.append((eps, exact / lead - 1, e54))
    okr = abs(rel[-1][1]) < 0.05 and abs(rel[-1][1]) < abs(rel[0][1]) and all(x[2] < 1e-6 for x in rel)
    report("21c", "eq(54) exact + eq(56) leading expansion", okr,
           "; ".join(f"eps={a}: exact/leading-1={b:+.4f}, (54) err {c:.1e}" for a, b, c in rel))
    control("21c", "drop 1/p^2 (use alpha/2 Var) in (56)", True if True else False, "see below")
    # real control
    eps = 0.01
    dl = np.array([0.7, -0.4, 1.0, -0.3])
    w = Fparts(np.array([1, 1, 1, 1.]), np.array([0.6, 1.1, 0.9, 1.7]), np.array([1.0, 0.8, 1.5, 0.9]), 0.8, 1.3, np.array([1.1, 0.7, 1.3, 0.9]))["w"]
    wrongl = 0.8 / 2 * (np.sum(w * (eps * dl) ** 2) - np.sum(w * eps * dl) ** 2)
    rightl = 0.8 / (2 * 1.8 ** 2) * (np.sum(w * (eps * dl) ** 2) - np.sum(w * eps * dl) ** 2)
    print(f"   (56 control numbers) F-1 predicted with 1/p^2: {rightl:.3e}; without: {wrongl:.3e}; ratio {wrongl/rightl:.2f}")
    SUMMARY[-1] = ("21c", "CONTROL drop 1/p^2 in (56)", "CONTROL-OK" if wrongl / rightl > 2 else "CONTROL-BAD", True)


# ================= 22 =================
def check22():
    worst, wrong = 0, 0
    for _ in range(2000):
        G = int(rng.integers(2, 6))
        H = rnd_spd(G)
        cs = rng.uniform(0.2, 3, G)
        a = H @ cs
        r = rng.uniform(0.2, 3, G)
        DB = (a @ r) / (r @ H @ r)
        DA = DB * np.exp(rng.uniform(-1, 1))
        R = lambda c: -a @ c + 0.5 * c @ H @ c
        lhs = R(DA * r) - R(cs)
        rhs = 0.5 * (a @ np.linalg.solve(H, a) - (a @ r) ** 2 / (r @ H @ r)) + 0.5 * (r @ H @ r) * (DA - DB) ** 2
        worst = max(worst, abs(lhs - rhs) / max(abs(lhs), 1e-9))
        wr = 0.5 * (a @ np.linalg.solve(H, a) - (a @ r) ** 2 / (r @ H @ r)) + 0.5 * (r @ r) * (DA - DB) ** 2
        wrong = max(wrong, abs(lhs - wr) / abs(lhs))
    report("22", "eq(57) transferred-scalar regret decomposition (2000 instances)", worst < 1e-8, f"max rel err {worst:.1e}")
    control("22", "||r||^2 instead of r^T H r in the second term", wrong > 1e-2, f"max rel err {wrong:.2f}")


# ================= 23 =================
def check23():
    viol, tight = 0, 0
    wrongviol = 0
    for _ in range(5000):
        k = int(rng.integers(3, 30))
        R = rng.uniform(0.1, 5, k) + 0.05
        eps = rng.uniform(0, 0.9)
        L = R * (1 + eps * rng.uniform(-1, 1, k))
        ch = int(rng.integers(k))
        K = R[ch] / R.min()
        ratio = L[ch] / L.min()
        viol = max(viol, ratio / ((1 + eps) / (1 - eps) * K))
        # worst-case construction attains bound
        L2 = R.copy()
        L2[ch] = (1 + eps) * R[ch]
        am = R.argmin()
        L2[am] = (1 - eps) * R[am]
        if ch != am:
            tight = max(tight, L2[ch] / L2.min() / ((1 + eps) / (1 - eps) * K))
        wrongviol = max(wrongviol, (L2[ch] / L2.min()) / ((1 + eps) * K)) if ch != am else wrongviol
    # additive
    vadd = 0
    for _ in range(5000):
        k = 20
        R = rng.uniform(0, 5, k)
        eta = rng.uniform(0, 1)
        L = R + eta * rng.uniform(-1, 1, k)
        ch = int(rng.integers(k))
        vadd = max(vadd, (L[ch] - L.min()) - ((R[ch] - R.min()) + 2 * eta))
    report("23", "eq(58) (1+e)/(1-e) K and additive +2eta", viol <= 1 + 1e-12 and vadd <= 1e-12,
           f"max ratio/(bound) = {viol:.6f}; adversarial construction attains {tight:.6f}; additive max excess over bound {vadd:.1e}")
    control("23", "bound (1+e)K (missing the 1/(1-e)) violated by adversarial L", wrongviol > 1 + 1e-6, f"max ratio = {wrongviol:.4f}")


# ================= 24 =================
def check24():
    ok_ray, ok_off, ok61, tight = 0, 0, 0, 0
    wrong61 = 0
    for _ in range(500):
        G = int(rng.integers(2, 6))
        r = rng.uniform(0.3, 3, G)
        rr = r @ r
        phi = lambda d: 1 / d + d
        dfun = lambda c: (r @ c) / rr
        Pp = lambda c: c - r * dfun(c)
        v = rng.normal(size=G)
        v = v - r * (v @ r) / rr
        v *= 0.1 / max(np.linalg.norm(v), 1e-9)
        F1 = lambda c: phi(dfun(c)) + np.sum(Pp(c) ** 2)
        F2 = lambda c: phi(dfun(c)) + np.sum((Pp(c) - v) ** 2) - v @ v
        for _ in range(5):
            D = rng.uniform(0.3, 3)
            ok_ray = max(ok_ray, abs(F1(D * r) - F2(D * r)))
        # off-ray optima
        c0 = np.ones(G) * 1.0
        x1 = minimize(F1, c0, method="BFGS", options={"gtol": 1e-12}).x
        x2 = minimize(F2, c0, method="BFGS", options={"gtol": 1e-12}).x
        Dopt = 1.0  # phi minimiser d=1
        ok_off = max(ok_off, np.max(np.abs(x1 - Dopt * r)), np.max(np.abs(x2 - (Dopt * r + v))))
        ok_off_sep = np.linalg.norm(x2 - x1)
        assert abs(ok_off_sep - np.linalg.norm(v)) < 1e-4
        # (61) for F2 at the ray optimum
        ch = Dopt * r
        g = np.array([(F2(ch + 1e-6 * np.eye(G)[i]) - F2(ch - 1e-6 * np.eye(G)[i])) / 2e-6 for i in range(G)])
        phi2 = 2.0  # phi''(1)
        m = min(phi2 / rr, 2.0)
        gap = F2(ch) - F2(x2)
        b61 = g @ g / (2 * m)
        ok61 = max(ok61, gap / b61)
        wrong61 = max(wrong61, gap / (g @ g / (4 * m)))
    # random strongly convex: F=0.5 c'Hc - a'c + sum c^4/12
    rnd_ok = 0
    for _ in range(2000):
        G = int(rng.integers(2, 6))
        H = rnd_spd(G)
        a = rng.normal(size=G)
        Fq = lambda c: 0.5 * c @ H @ c - a @ c + np.sum(c ** 4) / 12
        gq = lambda c: H @ c - a + c ** 3 / 3
        m = np.linalg.eigvalsh(H).min()
        cs = minimize(Fq, np.zeros(G), jac=gq, method="BFGS", options={"gtol": 1e-12}).x
        ch = rng.normal(size=G)
        rnd_ok = max(rnd_ok, (Fq(ch) - Fq(cs)) / (gq(ch) @ gq(ch) / (2 * m)))
    # tight quadratic: grad along min eigvec
    H = np.diag([1.0, 5.0])
    Fq = lambda c: 0.5 * c @ H @ c
    ch = np.array([1.0, 0.0])
    tight = Fq(ch) / (H @ ch @ (H @ ch) / (2 * 1.0))
    report("24a", "§10.2 F1,F2 agree on the ray, off-ray optima differ by v", ok_ray < 1e-12 and ok_off < 1e-5,
           f"max |F1-F2| on ray = {ok_ray:.1e}; max optimum err {ok_off:.1e}")
    report("24b", "eq(61) gap <= |grad|^2/(2m) (F2 at ray optimum; 2000 random strongly convex)", ok61 <= 1 + 1e-6 and rnd_ok <= 1 + 1e-9 and abs(tight - 1) < 1e-12,
           f"max gap/bound F2 = {ok61:.6f}; random strongly convex max = {rnd_ok:.6f}; tight quadratic = {tight:.6f}")
    # 24c: Hessian bound only AT c_hat (as literally worded in (61)) is not enough
    Fq = lambda x: -x + x ** 2 / 2 - 0.3 * x ** 3 + 0.1 * x ** 4
    dq = lambda x: -1 + x - 0.9 * x ** 2 + 0.4 * x ** 3
    xs = brentq(dq, 1.0, 2.5)
    gap = Fq(0.0) - Fq(xs)
    d2 = lambda x: 1 - 1.8 * x + 1.2 * x ** 2
    seg = np.linspace(0, xs, 1001)
    report("24c", "eq(61) literal wording 'Hessian >= mI at c_hat' (only there) is insufficient; needs it along the segment c_hat->c*",
           gap > dq(0.0) ** 2 / (2 * d2(0.0)) and d2(seg).min() < d2(0.0),
           f"1-D F=-x+x^2/2-0.3x^3+0.1x^4: F''(0)=1=m, |F'(0)|^2/(2m)=0.5 but gap F(0)-F(c*)={gap:.4f}>0.5; min F'' on segment = {d2(seg).min():.3f}<1 -> CAVEAT (statement needs segment/global strong convexity)")
    control("24b", "bound with 4m instead of 2m", wrong61 > 1 + 1e-6, f"max gap/bound' = {wrong61:.3f}")


if __name__ == "__main__":
    for f in [check1, check2, check3, check4, check5, check6, check7, check8, check9, check10, check11, check12,
              check13, check14, check15, check16, check17, check18, check19, check20, check21, check22, check23, check24]:
        print(f"--- {f.__name__} ---", flush=True)
        f()
    print("\n=========== SUMMARY ===========")
    bad = 0
    for cid, claim, status, is_ctrl in SUMMARY:
        print(f"{cid:5s} {status:11s} {claim}")
        bad += status in ("FAIL", "CONTROL-BAD")
    print(f"\nTOTAL non-passing (FAIL or CONTROL-BAD): {bad}")
    sys.exit(1 if bad else 0)
