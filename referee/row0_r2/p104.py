"""P104 checks: coincident and independent first-step gain under weak anticoncentration and small U (Gamma(nu, lambda)).

Every quantity is an exact quadrature of the defining integral via the sign-disagreement identities (8.3) and (4.1), which are
themselves checked against direct quadrature. Run: python -m referee.row0_r2.p104.
"""
import mpmath as mp

from tools.referee_p85.common import Angular, K, check, slope, summary
from .mpcache import trim

mp.mp.dps = 25
U0 = mp.mpf("1.3")
ANG = Angular(8, "0.7")
P0 = ANG.p0
AL = mp.mpf(2) / 3
DD = (1 - 2 ** -AL) ** mp.mpf(-0.5)
EPSS = [mp.mpf(10) ** -k for k in range(4, 13)]
H = ANG.beta / 2
LP = max(abs(mp.diff(ANG.p, s, 2)) for s in mp.linspace(0, H, 101)) / 2


def spts(eps, u, extra=()):
    sig = mp.sqrt(eps / u)
    pts = {mp.mpf(0), ANG.beta}
    x = sig
    while x < ANG.beta:
        pts.add(x)
        x *= 3
    k1 = (eps ** AL - eps) / u   # K = 1
    if k1 > 0 and mp.sqrt(k1) < ANG.beta:
        pts.add(mp.sqrt(k1))
    pts.update(e for e in extra if 0 < e < ANG.beta)
    return sorted(pts)


def sint(g, eps, u, extra=()):
    """int p(s) g(K(s)) ds over the support."""
    trim()
    return 2 * mp.quad(lambda s: ANG.p(s) * g(K(s, eps, u)), spts(eps, u, extra))


def q(s):
    """p(s) - p0 without cancellation at small s (the s^-j weights below amplify it)."""
    z = abs(s) / ANG.beta
    return P0 * mp.expm1(ANG.alpha * mp.log1p(-z * z)) if z < 1 else -P0


def qint(j, signed):
    """Q_j / Omega_j = int (p - p0) |s|^-j (signed / absolute), including |s| > beta where p = 0."""
    f = (lambda s: q(s) * s ** -j) if signed else (lambda s: abs(q(s)) * s ** -j)
    out = -2 * P0 * ANG.beta ** (1 - j) / (j - 1)
    return 2 * mp.quad(f, [0, ANG.beta / 2, ANG.beta]) + (out if signed else -out)


def gamma_law(nu, lam):
    dens = lambda u: lam ** nu / mp.gamma(nu) * u ** (nu - 1) * mp.exp(-lam * u)
    mom = lambda r: lam ** r * mp.gamma(nu - r) / mp.gamma(nu)
    return dens, mom


def uint(f, nu, lam):
    dens, _ = gamma_law(nu, lam)
    return mp.quad(lambda u: dens(u) * f(u), [0, mp.mpf("1e-8"), mp.mpf("1e-4"), mp.mpf("0.01"), mp.mpf("0.3"), 1, 3, 10, 40, mp.inf])


# ------------------------------------------------------------------ coincident, fixed u
def coinc_identity():
    """(2.2)/(8.3): mu_eps - mu_0 = -2 int p K H(1/K) against direct quadrature over a of int p K sign(b + aK), b = -1, a ~ t^g."""
    g = mp.mpf("0.5")
    eps = mp.mpf("1e-5")
    direct = mp.quad(lambda a: g * a ** (g - 1) * (sint(lambda k: k * mp.sign(-1 + a * k), eps, U0, (thr(eps, a),)) - 2 * P0 / mp.sqrt(U0)), [0, mp.sqrt(eps) / mp.sqrt(1), mp.mpf("0.01"), mp.mpf("0.1"), 1])
    viaH = -2 * sint(lambda k: k * min(1 / k, 1) ** g, eps, U0)
    # mu_0 uses 2 p0 / sqrt u; the density mass error is separate: int p K - 2p0/sqrt u
    mass = sint(lambda k: k, eps, U0) - 2 * P0 / mp.sqrt(U0)
    check("(8.3) coincident identity, b = -1, a ~ t^0.5", abs(direct - (viaH + mass)) < 1e-12, f"direct {mp.nstr(direct, 15)} vs identity {mp.nstr(viaH + mass, 15)}")


def thr(eps, a):
    """|s| where a K = 1."""
    x = (eps * a) ** AL - eps
    return mp.sqrt(x / U0) if x > 0 else mp.mpf(0)


def coinc_rates():
    om = ANG.omega()
    dens_err = lambda eps: 2 * om / (3 * mp.sqrt(3) * U0) * mp.sqrt(eps)
    for g in (mp.mpf("0.3"), mp.mpf("0.5"), AL, mp.mpf("0.8"), mp.mpf(1)):
        vals, rems, worst = [], [], 0
        for eps in EPSS:
            d = mp.sqrt(eps)
            mu = -2 * sint(lambda k: k * min(1 / k, 1) ** g, eps, U0) + sint(lambda k: k, eps, U0) - 2 * P0 / mp.sqrt(U0)
            if g < AL:
                lead = -2 * P0 / mp.sqrt(U0) * mp.beta(1 - 3 * g / 2, mp.mpf(1) / 2) * eps ** (g / 2)
                rt = DD / 2 * (1 + AL / (AL - g)) * d ** AL
            elif g == AL:
                lead = -2 * P0 / (3 * mp.sqrt(U0)) * mp.cbrt(eps) * mp.log(1 / eps)
                rt = (mp.log(2) + DD / 2) * d ** AL
            else:
                lead = -2 * P0 / mp.sqrt(U0) * g / (g - AL) * mp.cbrt(eps)
                rt = mp.mpf(1) / 2 * (g / (g - AL) + 2 * AL / (2 * AL - g)) * d ** g
            bound = 4 * P0 / mp.sqrt(U0) * rt + dens_err(eps)
            vals.append(mu)
            rems.append(mu - lead)
            worst = max(worst, abs(mu - lead) / bound)
        tag = f"gamma={mp.nstr(g, 4)}"
        num = {True: "(2.10)/(2.9)", False: "(2.14)/(2.13)" if g == AL else "(2.17)/(2.16)"}[g < AL]
        check(f"{num} remainder bound, {tag}", worst <= 1, f"max |mu - mu0 - lead| / bound {mp.nstr(worst, 4)}")
        pred_order = g / 2 if g < AL else mp.mpf(1) / 3
        sl = slope(EPSS[4:], vals[4:])
        ok = abs(sl - pred_order) < 0.03 if g != AL else abs(sl - (mp.mpf(1) / 3 - 1 / mp.log(mp.mpf(10) ** 10))) < 0.03
        check(f"order, {tag}", ok, f"slope 1e-8..1e-12 {sl:.4f} (pred {mp.nstr(pred_order, 4)}{' minus the log' if g == AL else ''})")
        print(f"      {tag}: (mu - mu0)/lead at 1e-4 {mp.nstr(vals[0] / (vals[0] - rems[0]), 7)}, at 1e-12 {mp.nstr(vals[-1] / (vals[-1] - rems[-1]), 7)}")
        if g == AL:
            r = [x / mp.cbrt(e) for x, e in zip(rems, EPSS)]
            check("(2.14) critical log coefficient: (mu - mu0 - lead)/eps^1/3 bounded", max(abs(x) for x in r[3:]) - min(abs(x) for x in r[3:]) < 0.05 * abs(r[-1]) + 0.05,
                  f"(mu - mu0 - lead)/eps^1/3 over 1e-7..1e-12: {[mp.nstr(x, 6) for x in r[3:]]}")


def coinc_random_b():
    """(6.3): b = -|g|, a ~ t^gamma independent: c_C = E|g|^gamma. Exact H(t) = E[min(t|g|, 1)^gamma]."""
    for g in (mp.mpf("0.5"), AL):
        mg = 2 ** (g / 2) * mp.gamma((g + 1) / 2) / mp.sqrt(mp.pi)
        Hf = lambda t: (t ** g * mg * mp.gammainc((g + 1) / 2, 0, 1 / (2 * t * t), regularized=True) + mp.erfc(1 / (t * mp.sqrt(2)))) if t < 1e3 else mp.mpf(1)
        L = 2 ** ((g + 1) / 2) * mp.gamma((g + 2) / 2) / mp.sqrt(mp.pi)   # |H - c t^g| <= E|g|^(g+1) t^(g+1): tau = 1
        res, worst = [], 0
        for eps in (mp.mpf("1e-6"), mp.mpf("1e-8"), mp.mpf("1e-10"), mp.mpf("1e-12")):
            d = mp.sqrt(eps)
            mu = -2 * sint(lambda k: k * Hf(1 / k), eps, U0) + sint(lambda k: k, eps, U0) - 2 * P0 / mp.sqrt(U0)
            if g < AL:
                lead = -2 * P0 * mg / mp.sqrt(U0) * mp.beta(1 - 3 * g / 2, mp.mpf(1) / 2) * eps ** (g / 2)
                r = (g + AL) / 2
                rt = L * mp.beta(1 - r / AL, mp.mpf(1) / 2) / 2 * d ** r + DD / 2 * (1 + AL * mg / (AL - g)) * d ** AL
            else:
                lead = -2 * P0 * mg / (3 * mp.sqrt(U0)) * mp.cbrt(eps) * mp.log(1 / eps)
                rt = (AL * L / 2 + (mg + L) * mp.log(2) + DD / 2) * d ** AL
            bound = 4 * P0 / mp.sqrt(U0) * rt + 2 * ANG.omega() / (3 * mp.sqrt(3) * U0) * d
            worst = max(worst, abs(mu - lead) / bound)
            res.append(mu / lead)
        check(f"(6.3) with (2.9)/(2.13): c_C = E|b|^gamma, gamma={mp.nstr(g, 4)}", worst <= 1 and abs(res[-1] - 1) < abs(res[0] - 1),
              f"max |mu - mu0 - lead|/bound {mp.nstr(worst, 4)}; (mu - mu0)/lead {[mp.nstr(x, 6) for x in res]}")


def phi(z):
    """1 - sqrt(1 - z^(2/3)) without cancellation (z^(2/3) reaches 1e-2000 below)."""
    return z ** AL / (1 + mp.sqrt(1 - z ** AL)) if z < 1 else mp.mpf(1)


def T_of(Hf, dHf, delta):
    """T_delta = E[W Phi(delta / R)] = int Phi(delta/t) dH(t), in log t."""
    f = lambda y: phi(delta / mp.e ** y) * dHf(mp.e ** y) * mp.e ** y
    ld = mp.log(delta)
    return mp.quad(f, [ld - 60, ld - 5, ld, ld + 5, ld / 2, 0]) + (1 - Hf(1)) * phi(delta) * 0


def cesaro():
    """(7.1)-(7.5): H(t) = t^(2/3)[1 + sin(log log(e/t))/4] on (0, 1]: T/(delta^(2/3) log(1/delta)) oscillates; (7.1) bound with C = 5/4."""
    Lf = lambda y: 1 + mp.sin(mp.log(1 - y)) / 4                     # L(t) in y = log t
    dH = lambda y: mp.e ** (AL * y) * (AL * Lf(y) - mp.cos(mp.log(1 - y)) / (4 * (1 - y)))   # dH/dy
    worst, vals = 0, []
    for k in (10, 30, 100, 300, 1000, 3000):
        delta = mp.mpf(10) ** -k
        ld = mp.log(delta)
        grid = sorted({ld - 40, ld - 10, ld} | set(mp.linspace(ld, 0, int(-ld / 4) + 2)))
        T = mp.quad(lambda y: phi(delta / mp.e ** y) * dH(y), grid)
        approx = AL / 2 * delta ** AL * mp.quad(Lf, [x for x in grid if x >= ld])
        worst = max(worst, abs(T - approx) / ((mp.mpf(5) / 4 * mp.log(2) + DD / 2) * delta ** AL))
        Ld = mp.log(mp.e / delta)
        vals.append((k, T / (delta ** AL * mp.log(1 / delta)), (1 + (mp.sin(mp.log(Ld)) - mp.cos(mp.log(Ld))) / 8) / 3))
    check("(7.1) log-Cesaro bound", worst <= 1, f"max |T - Cesaro|/bound {mp.nstr(worst, 4)}")
    gaps = [abs(v - p) * mp.log(mp.mpf(10) ** k) for k, v, p in vals]
    spread = max(v for _, v, _ in vals) - min(v for _, v, _ in vals)
    check("(7.5) no limiting critical coefficient", max(gaps) < 2 and spread > 0.02,
          f"max |ratio - formula| log(1/delta) {mp.nstr(max(gaps), 4)}; T/(d^(2/3) log 1/d) vs (1/3)[1 + (sin log L - cos log L)/8]: "
          f"{[(k, mp.nstr(v, 6), mp.nstr(p, 6)) for k, v, p in vals]}")


def counterexamples():
    # 7.2: p uniform on [-1, 1], b = 1: mu = 1/sqrt(u + eps)
    eps = mp.mpf("1e-6")
    mu = mp.quad(lambda s: mp.mpf(1) / 2 * K(s, eps, U0), [-1, 0, 1])
    check("(7.2) exact order-1 example", abs(mu - 1 / mp.sqrt(U0 + eps)) < 1e-20, f"{mp.nstr(mu, 15)}")
    # 7.3 Pareto: H(t) = (t^k - k t)/(1 - k), rate eps^(k/2) with coefficient (2.10), c = 1/(1-k), L = k/(1-k), tau = 1 - k
    kap = mp.mpf("0.4")
    Hf = lambda t: (t ** kap - kap * t) / (1 - kap) if t < 1 else mp.mpf(1)
    rs, worst = [], 0
    c, L, r = 1 / (1 - kap), kap / (1 - kap), (kap + AL) / 2
    for eps in (mp.mpf("1e-6"), mp.mpf("1e-9"), mp.mpf("1e-12")):
        d = mp.sqrt(eps)
        mu = -2 * sint(lambda k: k * Hf(1 / k), eps, U0) + sint(lambda k: k, eps, U0) - 2 * P0 / mp.sqrt(U0)
        lead = -2 * P0 * c / mp.sqrt(U0) * mp.beta(1 - 3 * kap / 2, mp.mpf(1) / 2) * eps ** (kap / 2)
        rt = L * mp.beta(1 - r / AL, mp.mpf(1) / 2) / 2 * d ** r + DD / 2 * (1 + AL * c / (AL - kap)) * d ** AL
        worst = max(worst, abs(mu - lead) / (4 * P0 / mp.sqrt(U0) * rt + 2 * ANG.omega() / (3 * mp.sqrt(3) * U0) * d))
        rs.append(mu / lead)
    check("(7.3) Pareto ratio tail: eps^(kappa/2), (2.10) coefficient within (2.9)", worst <= 1 and abs(rs[-1] - 1) < abs(rs[0] - 1),
          f"max |R|/bound {mp.nstr(worst, 4)}; ratio {[mp.nstr(x, 6) for x in rs]}")
    # 7.3 log tail: Pr(X > x) = 1/(1 + log x), b = -X, a ~ U(0,1), p uniform, u = 1: mu0 - mu >= 2/(sqrt(1+eps)(1 + log(1/sqrt eps)))
    ok = True
    for e in (mp.mpf("1e-4"), mp.mpf("1e-8"), mp.mpf("1e-12")):
        # H(t) = Pr(a/X <= t) = E min(tX, 1) for t < 1
        # X = e^y, density 1/(1+y)^2 dy; tail beyond y0 = log(1/t) is exactly 1/(1 + y0)
        Hl = lambda t: (mp.quad(lambda y: t * mp.e ** y / (1 + y) ** 2, [0, -mp.log(t)]) + 1 / (1 - mp.log(t))) if t < 1 else mp.mpf(1)
        sig = mp.sqrt(e)
        pts = sorted({mp.mpf(0), mp.mpf(1)} | {sig * 3 ** k for k in range(60) if sig * 3 ** k < 1})
        gap = 2 * mp.quad(lambda s: K(s, e, 1) * Hl(1 / K(s, e, 1)), pts) + 1 - 1 / mp.sqrt(1 + e)
        ok = ok and gap >= 2 / (mp.sqrt(1 + e) * (1 + mp.log(1 / mp.sqrt(e))))
        print(f"      (7.3) log tail eps={mp.nstr(e, 2)}: mu0 - mu = {mp.nstr(gap, 6)}, lower bound {mp.nstr(2 / (mp.sqrt(1 + e) * (1 + mp.log(1 / mp.sqrt(e)))), 6)}")
    check("(7.3) no polynomial rate (lower bound)", ok, "holds at 1e-4, 1e-8, 1e-12")
    # 8.1 a = X^2: H = sqrt t
    rs = []
    for eps in (mp.mpf("1e-6"), mp.mpf("1e-12")):
        mu = -2 * sint(lambda k: k * min(1 / k, 1) ** mp.mpf(0.5), eps, U0) + sint(lambda k: k, eps, U0) - 2 * P0 / mp.sqrt(U0)
        rs.append((mu + 2 * P0 / mp.sqrt(U0) * mp.beta(mp.mpf(1) / 4, mp.mpf(1) / 2) * eps ** mp.mpf(0.25)) / mp.cbrt(eps))
    check("(8.1) square amplitude: remainder O(eps^1/3)", abs(rs[1]) < 2 * abs(rs[0]) + 1, f"(mu - mu0 - lead)/eps^1/3 = {mp.nstr(rs[0], 6)}, {mp.nstr(rs[1], 6)}")


# ------------------------------------------------------------------ coincident, random U
def mass_EU(nu, lam, eps):
    """A_eps - A_0 = int q(s) E_U K(s) ds, E_U K = eps^(nu-1/2) |s|^(-2nu) lam^nu U(nu, nu - 1/2, lam eps / s^2) (Tricomi).
    The tail |s| > beta (q = -p0) is integrated in w = lam eps / s^2, then v = w^(nu - 1/2)."""
    hb = nu - mp.mpf(1) / 2
    euk = lambda s: eps ** hb * abs(s) ** (-2 * nu) * lam ** nu * mp.hyperu(nu, hb, lam * eps / (s * s))
    d = mp.sqrt(eps)
    pts = sorted({mp.mpf(0), ANG.beta / 2, ANG.beta} | {d * 10 ** k for k in range(0, 6) if d * 10 ** k < ANG.beta})
    inner = 2 * mp.quad(lambda s: q(s) * euk(s), pts)
    wb = lam * eps / ANG.beta ** 2
    # w^(nu - 3/2) dw = dv / (nu - 1/2) with v = w^(nu - 1/2): removes the endpoint singularity
    tail = eps ** hb * lam ** nu * (lam * eps) ** (-nu + mp.mpf(1) / 2) / 2 / hb * mp.quad(lambda v: mp.hyperu(nu, hb, v ** (1 / hb)), [0, wb ** hb])
    return inner - 2 * P0 * tail


def mass_term():
    """(3.8)-(3.9), (8.2): A_eps - A_0 = int q E_U K against D_nu eps^(nu - 1/2); no log at nu = 1."""
    for nu in (mp.mpf(1), mp.mpf("0.75"), mp.mpf("0.6"), mp.mpf(5) / 6):
        lam = nu
        cnu = lam ** nu * mp.gamma(mp.mpf(3) / 2 - nu) / mp.gamma(mp.mpf(3) / 2)
        dnu = cnu * qint(2 * nu, True)
        anu = lam ** mp.mpf(1.25) * mp.gamma(mp.mpf(1.25)) * mp.gamma(mp.mpf(0.25)) / (mp.gamma(nu) * mp.gamma(mp.mpf(1.5)))
        om52 = qint(mp.mpf(2.5), False)
        worst, rs = 0, []
        for eps in EPSS:
            diff = mass_EU(nu, lam, eps)
            rs.append(diff - dnu * eps ** (nu - mp.mpf(1) / 2))
            worst = max(worst, abs(rs[-1]) / (anu * om52 * eps ** mp.mpf(0.75)))
        check(f"(3.9) mass remainder nu={mp.nstr(nu, 4)}", worst <= 1, f"max |A_eps - A_0 - D_nu eps^(nu-1/2)| / (A_nu Omega_5/2 eps^3/4) = {mp.nstr(worst, 4)}")
        sl = slope(EPSS[3:], rs[3:])
        print(f"      nu={mp.nstr(nu, 4)}: D_nu = {mp.nstr(dnu, 8)}; remainder slope {sl:.3f} (bound 3/4); remainder/D_nu eps^beta at 1e-12 {mp.nstr(rs[-1] / (dnu * EPSS[-1] ** (nu - 0.5)), 4)}")
        if nu == 1:
            check("(3.9) no log at nu = 1: remainder after 2 lambda Q_2 sqrt(eps) is o(sqrt eps)", sl > 0.6, f"remainder slope {sl:.3f}; 2 lambda Q_2 = {mp.nstr(dnu, 10)}")


def coinc_random_U():
    """(3.4)-(3.7): a ~ N(0,1), b ~ N(0, 0.8^2) independent, V = sign(a): H(t) = atan(0.8 t)/pi, H0 = 1."""
    sb = mp.mpf("0.8")
    Hf = lambda t: mp.atan(sb * t) / mp.pi
    for nu in (mp.mpf(1), mp.mpf("0.75"), mp.mpf(5) / 6):
        lam = nu
        dens, mom = gamma_law(nu, lam)
        m = mom(mp.mpf(1) / 2)
        cnu = lam ** nu * mp.gamma(mp.mpf(3) / 2 - nu) / mp.gamma(mp.mpf(3) / 2)
        dnu = cnu * qint(2 * nu, True)
        anu = lam ** mp.mpf(1.25) * mp.gamma(mp.mpf(1.25)) * mp.gamma(mp.mpf(0.25)) / (mp.gamma(nu) * mp.gamma(mp.mpf(1.5)))
        om52, om2n = qint(mp.mpf(2.5), False), qint(2 * nu, False)
        r = (1 - 2 * nu / 3) / 2
        cnr = lam ** nu * mp.gamma(3 * (1 - r) / 2 - nu) / mp.gamma(3 * (1 - r) / 2)
        # E|a/b|^(-2/3) restricted to ab < 0: W = 1{ab<0}, R = |a/b|; L_alpha = E[W R^-2/3] = (1/2) sb^(2/3) E|N|^(2/3) E|N|^(-2/3)
        ma = lambda q: 2 ** (q / 2) * mp.gamma((q + 1) / 2) / mp.sqrt(mp.pi)
        La = sb ** AL * ma(AL) * ma(-AL) / 2
        worst, out = 0, []
        for eps in (mp.mpf("1e-4"), mp.mpf("1e-6"), mp.mpf("1e-8"), mp.mpf("1e-10"), mp.mpf("1e-12")):
            d = mp.sqrt(eps)
            # exact (8.3): H0 (A_eps - A_0) - 2 E_{U,s}[p K H(1/K)], the second term by 2-D quadrature over (u, s)
            mass = mass_EU(nu, lam, eps)
            nonlin = uint(lambda u: 2 * sint(lambda k: k * Hf(1 / k), eps, u), nu, lam)
            exact = mass - nonlin
            # model (3.4): T_delta = int_0^inf (1+x^2)^-3/2 H(d (1+x^2)^3/2) dx (the p0 part is -4 p0 m T_delta)
            T = mp.quad(lambda x: (1 + x * x) ** mp.mpf(-1.5) * Hf(d * (1 + x * x) ** mp.mpf(1.5)), [0, 1, 10, 1 / d ** AL, mp.inf])
            model = -4 * P0 * m * T + dnu * eps ** (nu - mp.mpf(1) / 2)
            # (3.5) second expectation: E[W min{C_nu, C_nu,r (d/R)^r}] over R = |a/b| on ab < 0, density of R: (1/pi) sb / (1 + sb^2 t^2)
            ex = mp.quad(lambda t: sb / mp.pi / (1 + sb * sb * t * t) * min(cnu, cnr * (d / t) ** r), [0, d, 1, mp.inf])
            bound = anu * om52 * eps ** mp.mpf(0.75) + 2 * om2n * eps ** (nu - mp.mpf(1) / 2) * ex
            worst = max(worst, abs(exact - model) / bound)
            out.append((eps, exact, -2 * P0 * m * La * mp.cbrt(eps) + dnu * eps ** (nu - mp.mpf(1) / 2)))
        check(f"(3.4)-(3.5) decomposition and bound, nu={mp.nstr(nu, 4)}", worst <= 1, f"max |exact - model| / (3.5) {mp.nstr(worst, 4)}")
        ratios = [ex / ld for _, ex, ld in out]
        sl = slope([e for e, _, _ in out[-3:]], [x for _, x, _ in out[-3:]])
        pred = min(mp.mpf(1) / 3, nu - mp.mpf(1) / 2)
        check(f"(3.11) leading terms, nu={mp.nstr(nu, 4)}", abs(ratios[-1] - 1) < 0.03 and abs(ratios[-1] - 1) <= abs(ratios[0] - 1),
              f"exact/(-2p0 m E[W|B/a|^2/3] eps^1/3 + H0 D_nu eps^(nu-1/2)): {[mp.nstr(x, 6) for x in ratios]}; slope {sl:.3f} (min power {mp.nstr(pred, 4)})")


# ------------------------------------------------------------------ independent
def indep():
    """(4.1): B_eps - B_0 = 2 E F(K) with a = 1, b = -Y, Y ~ t^kappa, so F(t) = min(t, 1)^kappa; fixed u and nu = 1."""
    hlog = abs(mp.log(H))
    cs = max(2 * (P0 + LP * H ** 2), 1 / H)
    cp = 2 * P0 * (1 + hlog) + mp.mpf(4) / 3 * LP * H ** 2 + 1 / H
    pj = lambda j: 2 * mp.quad(lambda s: ANG.p(s) * s ** -j, [0, ANG.beta / 2, ANG.beta])
    for kap in (mp.mpf("0.2"), mp.mpf(1) / 3, mp.mpf("0.6"), mp.mpf(1)):
        for law in ("fixed", "nu=1"):
            if law == "fixed":
                E = lambda f: f(U0)
                mr = lambda q: U0 ** -q
                lu = U0 ** mp.mpf(-0.5) * abs(mp.log(U0))
                thmax = 3
            else:
                E = lambda f: uint(f, mp.mpf(1), mp.mpf(1))
                mr = lambda q: mp.gamma(1 - q)
                lu = mp.quad(lambda u: mp.exp(-u) * u ** -0.5 * abs(mp.log(u)), [0, 1, mp.inf])
                thmax = 2
            m = mr(mp.mpf(1) / 2)
            vals, worst = [], 0
            for eps in (EPSS[::2] if law == "fixed" else [mp.mpf("1e-6"), mp.mpf("1e-9"), mp.mpf("1e-12")]):
                B = E(lambda u: 2 * sint(lambda k: min(k, 1) ** kap, eps, u))
                if kap < mp.mpf(1) / 3:
                    zeta = (mp.mpf(1) / 3 - kap) / 2
                    qs = kap + zeta
                    lead = 2 * m_(mr, 3 * kap / 2) * pj(3 * kap) * eps ** kap
                    bound = 2 * eps ** qs * (2 * mr(3 * qs / 2) * pj(3 * qs) + mr(3 * kap / 2 + zeta) * pj(3 * kap + 2 * zeta))
                elif kap == mp.mpf(1) / 3:
                    lead = 4 * P0 * m / 3 * mp.cbrt(eps) * mp.log(1 / eps)
                    beta = mp.mpf(1)
                    bound = ((2 * cp + 3 * cs + 2 * 2 * cs * 3 * beta / (3 * beta - 1)) * m + 4 * P0 * lu) * mp.cbrt(eps)
                else:
                    th = min(thmax, 3 * kap) * mp.mpf("0.9") if min(thmax, 3 * kap) > 1 else None
                    th = (1 + min(thmax, 3 * kap)) / 2
                    lead = 4 * P0 * m * kap / (kap - mp.mpf(1) / 3) * mp.cbrt(eps)
                    dth = max(2 * LP / 3 * H ** (3 - th), H ** -th + 2 * P0 * H ** (1 - th))
                    bound = 2 * dth * mr(th / 2) * kap / (kap - th / 3) * eps ** (th / 3) + 4 * P0 * m * mp.sqrt(eps)
                vals.append(B / lead)
                worst = max(worst, abs(B - lead) / bound)
            tag = f"kappa={mp.nstr(kap, 4)}, U {law}"
            num = "(4.7)-(4.8)" if kap < mp.mpf(1) / 3 else "(4.9)-(4.11)" if kap == mp.mpf(1) / 3 else "(4.16)-(4.17)"
            check(f"{num} bound, {tag}", worst <= 1, f"max |B - B0 - lead|/bound {mp.nstr(worst, 4)}; (B - B0)/lead {[mp.nstr(v, 6) for v in vals]}")


def m_(mr, q):
    return mr(q)


def indep_adam():
    """(5.7): Adam removes the small-b singularity: b = -Y, Y ~ t^0.2 (sign: eps^0.2), B = b + Z_eta, fixed u."""
    eta = mp.mpf(1) / 2
    kap = mp.mpf("0.2")
    G = lambda z: mp.mpf(1) / 2 + mp.sign(z) * abs(z) / (2 * (abs(z) + eta))
    fZ = lambda z: eta / (2 * (eta + abs(z)) ** 2)
    # F(t) = Pr(-t <= Z - Y < 0) = E_Y[G(Y) - G(Y - t)]
    F = lambda t: mp.quad(lambda y: kap * y ** (kap - 1) * (G(y) - G(y - t)), [0, min(t, 1), 1]) if t < 50 else \
        mp.quad(lambda y: kap * y ** (kap - 1) * G(y), [0, 1]) - mp.quad(lambda y: kap * y ** (kap - 1) * G(y - t), [0, 1])
    coef = mp.quad(lambda y: kap * y ** (kap - 1) * mp.quad(lambda z: fZ(z) * (y - z) ** (-mp.mpf(1) / 3), [-mp.inf, -1, 0, y]), [0, mp.mpf("0.01"), 1])
    lead = lambda eps: 4 * P0 / mp.sqrt(U0) * coef * mp.cbrt(eps)
    rs = []
    for eps in (mp.mpf("1e-6"), mp.mpf("1e-9"), mp.mpf("1e-12")):
        B = 2 * sint(F, eps, U0)
        rs.append(B / lead(eps))
    check("(5.7) Adam independent: eps^1/3 with 4 p0 m E[1{B<0}|a/B|^1/3]", abs(rs[-1] - 1) < 0.02 and abs(rs[-1] - 1) < abs(rs[0] - 1),
          f"(B - B0)/lead {[mp.nstr(x, 6) for x in rs]} (sign descent with this b has order eps^0.2)")
    worst = max(EN_abs(eta, b, r) / ((2 - r) / (1 - r) * eta ** -r) for b in (0, mp.mpf("0.3"), mp.mpf(-2)) for r in (mp.mpf(1) / 3, mp.mpf("0.9")))
    check("(5.5) E|b + Z|^-r bound", worst <= 1, f"max ratio {mp.nstr(worst, 4)}")


def EN_abs(eta, b, r):
    fZ = lambda z: eta / (2 * (eta + abs(z)) ** 2)
    return mp.quad(lambda z: fZ(z) * abs(b + z) ** -r, sorted({-mp.inf, -b - 1, -b, -b + 1, mp.mpf(0), mp.inf}))


def lower_bounds():
    """(4.21) with U ~ Exp(1), W = 1, F = min(t, 1)^kappa, c = 1; h with p >= p0/2 on [-h, h]."""
    h = mp.findroot(lambda s: ANG.p(s) - P0 / 2, ANG.beta / 2)
    h = min(h, mp.mpf(1))
    pi_ = mp.exp(-1) - mp.exp(-2)
    ok, msg = True, []
    for kap in (mp.mpf("0.2"), mp.mpf(1) / 3, mp.mpf("0.6")):
        for eps in (mp.mpf("1e-7"), mp.mpf("1e-10")):
            B = uint(lambda u: 2 * sint(lambda k: min(k, 1) ** kap, eps, u), mp.mpf(1), mp.mpf(1))
            if kap < mp.mpf(1) / 3:
                lb = P0 * pi_ * 3 ** (-3 * kap / 2) * h ** (1 - 3 * kap) * eps ** kap
                valid = eps <= h ** 3 / 8
            elif kap == mp.mpf(1) / 3:
                lb = P0 * pi_ / (3 * mp.sqrt(3)) * mp.cbrt(eps) * mp.log(1 / eps)
                valid = eps <= h ** 6
            else:
                lb = 2 * P0 * pi_ * 27 ** -kap * mp.cbrt(eps)
                valid = eps <= (h / 2) ** 3
            ok = ok and (not valid or B >= lb)
            msg.append(f"k={mp.nstr(kap, 3)} e={mp.nstr(eps, 2)}: {mp.nstr(B / lb, 4)}{'' if valid else ' (eps out of range)'}")
    check("(4.21) lower bounds", ok, "; ".join(msg))


PARTS = (coinc_identity, coinc_rates, coinc_random_b, cesaro, counterexamples, mass_term, indep, indep_adam, lower_bounds, coinc_random_U)

if __name__ == "__main__":
    import sys
    for part in PARTS:
        if len(sys.argv) == 1 or part.__name__ in sys.argv[1:]:
            part()
    summary()
