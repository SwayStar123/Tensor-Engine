"""P114 referee: the answer's counterexamples (§1), normalisation lemmas (§2), joint-law lemmas (§3.4) and sign/Adam
perturbation bounds (§8). Every check compares a stated prediction with an independent computation (executed model,
quadrature or Monte Carlo) and prints PASS/FAIL; controls must FAIL-as-expected (printed as PASS when they fire)."""
import numpy as np
from scipy import integrate, special, stats

rng = np.random.default_rng(114)
NFAIL = 0


def check(name, ok, detail=""):
    global NFAIL
    NFAIL += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def softmax(f):
    p = np.exp(f - f.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


# ---------------- §1.1 heavy-tailed embeddings: q_n bias decays like n^(1-rho), not 1/n ----------------
def s11(rho, eps=1.0, eta=1.0, K=3, ns=(10, 31, 100, 316, 1000), S=200_000):
    mu = rho / (rho - 1)
    qinf = mu / (mu + eps)
    Crho = eps * mu ** 2 / (2 * (mu + eps) ** 2 * (2 * mu + eps) * (2 * mu) ** rho)
    out = []
    for n in ns:
        bias, a_gap = [], []
        for _ in range(S // 20_000):
            Y = (1 - rng.random((20_000, n))) ** (-1 / rho)           # Pr(Y > y) = y^-rho
            Sn = Y.mean(1)
            q = Sn / (Sn + eps)
            bias.append(qinf - q)
            # executed readout-only model: f ~ N(0, q/n I_K); A = eta q ||r||^2 with one fixed label
            f = rng.standard_normal((20_000, K)) * np.sqrt(q / n)[:, None]
            r = softmax(f)
            r[:, 0] -= 1
            a_gap.append(eta * (K - 1) / K * qinf - eta * q * (r ** 2).sum(1))
        b, g = np.concatenate(bias), np.concatenate(a_gap)
        out.append((n, b.mean(), b.std() / np.sqrt(len(b)), g.mean(), g.std() / np.sqrt(len(g)), Crho))
    return out


for rho in (1.5, 3.0):
    res = s11(rho)
    ns = np.array([r[0] for r in res])
    bs = np.array([r[1] for r in res])
    slope = np.polyfit(np.log(ns), np.log(bs), 1)[0]
    print(f"§1.1 rho={rho}: n, q_inf-E q_n (se), A_inf-A_n (se), C_rho n^(1-rho)")
    for n, b, bse, g, gse, C in res:
        print(f"   {n:5d}  {b:.5e} ({bse:.1e})  {g:.5e} ({gse:.1e})  {C * n ** (1 - rho):.3e}")
    if rho < 2:
        check("(1.1) q_inf - E q_n >= C_rho n^(1-rho) at every n",
              all(b - 3 * bse >= C * n ** (1 - rho) for n, b, bse, *_ , C in [(r[0], r[1], r[2], r[5]) for r in res]))
        check("(1.1) log-log slope is 1-rho = -0.5, not -1", abs(slope - (1 - rho)) < 0.08, f"slope {slope:.3f}")
        K, eta = 3, 1.0
        check("(1.2) A_inf - A_n >= eta a* C_rho n^(1-rho) - eta K/(4n)",
              all(g + 3 * gse >= eta * (K - 1) / K * C * n ** (1 - rho) - eta * K / (4 * n) for n, b, bse, g, gse, C in res))
    else:
        check("control rho=3 (finite variance): slope -1 (the rate failure needs rho<2)", abs(slope + 1) < 0.1,
              f"slope {slope:.3f}")

# ---------------- §1.2 sign readout: n^-1/2 gain term, frozen residual gives the wrong curvature limit -------------
def s12_executed(n, p, eps=1.0, eta=1.0, S=400_000):
    """Executed: Rademacher embedding, final RMSNorm, R ~ N(0,1/n^2), K=2, two training labels, sign step on R with
    multiplier eta/n; T, W=0 from the actual update. Returns per-draw a, b, ||T-T0||^2."""
    c = (1 + eps) ** -0.5
    # z_i = eps_i c; only f = R z matters and the update direction; f_k ~ N(0, c^2/n) iid
    f = rng.standard_normal((S, 2)) * c / np.sqrt(n)
    q = softmax(f)
    ytr = (rng.random((S, 2)) < p).astype(float)                   # 1 = class 0 ("Y=1")
    yte = (rng.random(S) < p).astype(float)
    rtr = np.stack([q[:, 0] - ytr.mean(1), q[:, 1] - (1 - ytr.mean(1))], 1)   # mean training residual
    # gradient wrt R_{k,i} = rtr_k z_i ; sign = sign(rtr_k) eps_i ; T_k = -(eta/n) sum_i sign(rtr_k) eps_i z_i
    T = -eta * c * np.sign(rtr)
    rtr0 = np.stack([0.5 - ytr.mean(1), 0.5 - (1 - ytr.mean(1))], 1)
    T0 = -eta * c * np.sign(rtr0)
    rte = np.stack([q[:, 0] - yte, q[:, 1] - (1 - yte)], 1)
    a = -(rte * T).sum(1)
    H = q[:, 0] * q[:, 1]
    b = H * (T[:, 0] - T[:, 1]) ** 2
    return a, b, ((T - T0) ** 2).sum(1)


def s12_exact(n, p, eps=1.0, eta=1.0):
    c = (1 + eps) ** -0.5
    sd = np.sqrt(2) * c / np.sqrt(n)
    Eabs = integrate.quad(lambda d: abs(special.expit(d) - 0.5) * stats.norm.pdf(d, scale=sd), -40 * sd, 40 * sd,
                          points=[0], limit=400, epsabs=1e-16, epsrel=1e-13)[0]
    Esech = integrate.quad(lambda d: np.cosh(d / 2) ** -2 * stats.norm.pdf(d, scale=sd), -40 * sd, 40 * sd,
                           limit=400, epsabs=1e-16, epsrel=1e-13)[0]
    A = eta * c * (2 * p - 1) ** 2 + 4 * eta * c * p * (1 - p) * Eabs
    return A, eta ** 2 * c ** 2 * Esech, c


p = 0.7
for n in (4, 64):
    a, b, dT = s12_executed(n, p)
    A, B, c = s12_exact(n, p)
    za = (a.mean() - A) / (a.std() / np.sqrt(len(a)))
    zb = (b.mean() - B) / (b.std() / np.sqrt(len(b)))
    check(f"(1.3)/(1.5) executed sign readout vs exact, n={n}", abs(za) < 4 and abs(zb) < 4, f"z_a {za:.2f} z_b {zb:.2f}")
    zt = (dT.mean() - 4 * c ** 2 * p * (1 - p)) / (dT.std() / np.sqrt(len(dT)))
    check(f"(1.7) E||T-T0||^2 = 4 eta^2 c^2 p(1-p), n={n}", abs(zt) < 4, f"z {zt:.2f}")
c = (1 + 1.0) ** -0.5
Ainf = c * (2 * p - 1) ** 2
coef = 2 * c ** 2 * p * (1 - p) / np.sqrt(np.pi)
for n in (100, 10_000, 1_000_000):
    A, B, _ = s12_exact(n, p)
    RA = Ainf + coef / np.sqrt(n) - A
    RB = B / c ** 2 - 1 + c ** 2 / (2 * n)
    check(f"(1.4)/(1.5) remainders within the stated bounds, n={n}",
          0 <= RA <= 2 * c ** 4 * p * (1 - p) / (3 * np.sqrt(np.pi)) * n ** -1.5 * 1.0000001
          and -1e-15 <= RB <= c ** 4 / (2 * n ** 2) * 1.0000001,
          f"sqrt(n)(A-Ainf)={np.sqrt(n) * (A - Ainf):.6f} vs {coef:.6f}")
A1, _, _ = s12_exact(10_000, p)
A2, _, _ = s12_exact(40_000, p)
check("control: n (A_n - A_inf) is not O(1): it doubles from n=1e4 to 4e4",
      abs((40_000 * (A2 - Ainf)) / (10_000 * (A1 - Ainf)) - 2) < 0.01)
check("frozen-residual curvature limit eta^2 c^2 (p^2+(1-p)^2) != true eta^2 c^2",
      abs(s12_exact(10 ** 8, p)[1] - c ** 2) < 1e-6 and abs(c ** 2 * (p ** 2 + (1 - p) ** 2) - c ** 2) > 0.1)

# ---------------- §1.3 damped Adam, readout, one label ----------------
for lam in (0.05, 0.2):
    n, eta, S = 16, 1.0, 400_000
    f = rng.standard_normal((S, 2)) * c / np.sqrt(n)
    pr = softmax(f)
    rr = pr[:, 1]                                               # wrong-class prob; label 0
    g0, g1 = -rr * c, rr * c                                    # |grad wrt R_{k,i}| = rr c (per eps_i sign)
    T = -eta * c * np.stack([g0 / (abs(g0) + lam), g1 / (abs(g1) + lam)], 1)
    r_te = np.stack([pr[:, 0] - 1, pr[:, 1]], 1)
    a = -(r_te * T).sum(1)
    formula = 2 * eta * c ** 2 * rr ** 2 / (c * rr + lam)
    gap = eta * c - a.mean()
    check(f"(1.8) Adam readout: A formula and eta lam/2 <= eta c - A <= 2 eta lam, lam={lam}",
          np.allclose(a, formula) and eta * lam / 2 <= gap <= 2 * eta * lam, f"gap/lam {gap / lam:.3f}")


# ---------------- §2.1 normalisation derivative bounds ----------------
def d2_unit(v):
    """Bilinear-norm sup of D^2 g at v, g(v) = v / sqrt(|v|^2 + 1), by the max over unit (h,h) (symmetric form)."""
    d = len(v)
    s2 = v @ v + 1
    # D^2 g[h,h] = -2 h (v.h)/s^3 - v (h.h)/s^3 + 3 v (v.h)^2/s^5
    best = 0
    for _ in range(400):
        h = rng.standard_normal(d)
        h /= np.linalg.norm(h)
        val = -2 * h * (v @ h) / s2 ** 1.5 - v * (h @ h) / s2 ** 1.5 + 3 * v * (v @ h) ** 2 / s2 ** 2.5
        best = max(best, np.linalg.norm(val))
    return best


sup = max(d2_unit(rng.standard_normal(d) * s) for d in (1, 2, 4, 8) for s in (0.1, 0.5, 1, 2, 5) for _ in range(5))
check("(2.2) sup ||D^2 [v/sqrt(|v|^2+1)]|| <= 6 (so ||D^2 N_eps|| <= 6/(sqrt(d) eps))", sup <= 6, f"sup {sup:.3f}")


def polar(fn, d, tau):
    """E fn(r, u) for X ~ N(0, I_d), r = |X|, u = X_1/|X|, split at r = tau."""
    wu = lambda u: (1 - u * u) ** ((d - 3) / 2) / special.beta(0.5, (d - 1) / 2)
    inner = lambda r: integrate.quad(lambda u: fn(r, u) * wu(u), -1, 1, limit=200)[0] * stats.chi.pdf(r, d)
    return integrate.quad(inner, 0, tau, limit=200)[0] + integrate.quad(inner, tau, 12, limit=200)[0]


for d in (3, 5):
    tau = 1.0
    # (2.4): l = 0.5 |N_tau|^2; true F''(0) = E[l (X1^2-1)] (Gaussian reweighting), a.s. jet = 1{r<tau}/tau^2
    l = lambda r, u: 0.5 * (r * r / tau ** 2 if r < tau else 1.0)
    true = polar(lambda r, u: l(r, u) * (r * r * u * u - 1), d, tau)
    pred = stats.chi.cdf(tau, d) / tau ** 2 - stats.chi.pdf(tau, d) / (d * tau)
    check(f"(2.4) hard-clamp surface term, d={d}", abs(true - pred) < 1e-7,
          f"true {true:.8f} pred {pred:.8f} a.s.-jet {stats.chi.cdf(tau, d) / tau ** 2:.6f}")
    # (2.5): l = softplus(e1.N_tau(x)); a.s. second jet d11 l
    sig = special.expit
    def d11(r, u):
        if r < tau:
            return sig(u * r / tau) * (1 - sig(u * r / tau)) / tau ** 2
        x1 = u * r
        w = u                                                 # e1.N = x1/r
        dw = 1 / r - x1 ** 2 / r ** 3
        ddw = -3 * x1 / r ** 3 + 3 * x1 ** 3 / r ** 5
        return sig(w) * (1 - sig(w)) * dw ** 2 + sig(w) * ddw
    sp = lambda r, u: np.logaddexp(0, u * r / tau if r < tau else u)
    true = polar(lambda r, u: sp(r, u) * (r * r * u * u - 1), d, tau)
    asj = polar(d11, d, tau)
    wu = lambda u: (1 - u * u) ** ((d - 3) / 2) / special.beta(0.5, (d - 1) / 2)
    surf = -stats.chi.pdf(tau, d) / tau * integrate.quad(lambda u: u ** 3 * sig(u) * wu(u), -1, 1)[0]
    check(f"(2.5) cross-entropy surface term, d={d}", abs(true - asj - surf) < 1e-7 and surf < 0,
          f"true-a.s. {true - asj:.3e} pred {surf:.3e}")
# relevance at the shipped clamp tau=1e-12, d_k=8: surface ~ f_chi(tau)/tau
print(f"   info: f_chi8(1e-12)/1e-12 = {stats.chi.pdf(1e-12, 8) / 1e-12:.2e} (the surface term at the shipped clamp)")

# (2.3) inverse-chi moments
for d, s in ((5, 2.0), (9, 3.0)):   # MC needs 2s < d (finite variance)
    G = rng.standard_normal((2_000_000, d)) * 1.3
    mc = (np.linalg.norm(G, axis=1) ** -s).mean()
    th = 1.3 ** -s * 2 ** (-s / 2) * special.gamma((d - s) / 2) / special.gamma(d / 2)
    check(f"(2.3) E||G||^-s, d={d}, s={s}", abs(mc / th - 1) < 0.03, f"mc {mc:.4f} th {th:.4f}")

# ---------------- §3.4 joint-law lemmas ----------------
Z = rng.standard_normal(4_000_000)
Y2 = (Z ** 2 - 1) / np.sqrt(2)
check("(3.15) E[Y sign Y] = 2 sqrt2 phi(1) for Y=(Z^2-1)/sqrt2; differs from sqrt(2/pi)",
      abs((Y2 * np.sign(Y2)).mean() - 2 * np.sqrt(2) * stats.norm.pdf(1)) < 2e-3
      and abs(2 * np.sqrt(2) * stats.norm.pdf(1) - np.sqrt(2 / np.pi)) > 0.1)
X = rng.standard_normal(4_000_000)
Yg = 0.6 * X + 0.8 * rng.standard_normal(4_000_000)
Yg *= 1.7
lam = 0.3
lhs16 = (X * np.sign(Yg)).mean()
lhs17 = (X * Yg / (abs(Yg) + lam)).mean()
rhs17 = 0.6 * 1.7 * (lam / (abs(Yg) + lam) ** 2).mean()
check("(3.16)/(3.17) Gaussian sign/damped contractions",
      abs(lhs16 - np.sqrt(2 / np.pi) * 0.6 * 1.7 / 1.7) < 3e-3 and abs(lhs17 - rhs17) < 3e-3,
      f"{lhs16:.4f} vs {np.sqrt(2 / np.pi) * 0.6:.4f}; {lhs17:.4f} vs {rhs17:.4f}")

# ---------------- §8 sign / Adam perturbation ----------------
for q, lam in ((1, 0.1), (2, 0.05), (2, 0.5)):
    F = lambda t: 2 * stats.norm.cdf(t) - 1
    lhs = 2 * integrate.quad(lambda g: (lam / (g + lam)) ** q * stats.norm.pdf(g), 0, np.inf)[0]
    rhs = q * lam ** q * integrate.quad(lambda t: F(t) / (t + lam) ** (q + 1), 0, np.inf)[0]
    check(f"(8.5) exact Adam-to-sign identity q={q} lam={lam}", abs(lhs - rhs) < 1e-8, f"{lhs:.6g} {rhs:.6g}")
# (8.6) with alpha=1 (|N(0,1)|: F(t) <= sqrt(2/pi) t), t0=1, q=2 > alpha
for lam in (0.01, 0.1):
    L, t0, q = np.sqrt(2 / np.pi), 1.0, 2
    lhs = 2 * integrate.quad(lambda g: (lam / (g + lam)) ** q * stats.norm.pdf(g), 0, np.inf)[0]
    bound = L * special.gamma(2) * special.gamma(q - 1) / special.gamma(q) * lam + (lam / t0) ** q
    check(f"(8.6) bound, lam={lam}", lhs <= bound, f"{lhs:.4g} <= {bound:.4g}")
# (8.1)-(8.2) optimal example: Pr(G<=x)=x^alpha, Delta=-2G 1{G<=t}
alpha, pexp = 1.0, 2.0
for t in (0.01, 0.1):
    G = rng.random(2_000_000) ** (1 / alpha)
    Dl = -2 * G * (G <= t)
    mis = (np.sign(G + Dl) != np.sign(G)).mean()
    dl = np.sqrt((Dl ** 2).mean())
    check(f"(8.1) optimality example t={t}: mismatch t^alpha, ||Delta||_p^p = 2^p a t^(a+p)/(a+p)",
          abs(mis / t ** alpha - 1) < 0.03 and abs(dl ** 2 / (4 * t ** 3 / 3) - 1) < 0.03)
    L = 1.0
    ts = (pexp * dl ** pexp / (alpha * L)) ** (1 / (pexp + alpha))
    Cap = (pexp / alpha) ** (alpha / (pexp + alpha)) + (alpha / pexp) ** (pexp / (pexp + alpha))
    check(f"(8.2) mismatch <= C L^(p/(p+a)) delta^(pa/(p+a)), t={t}",
          mis <= Cap * L ** (pexp / (pexp + alpha)) * dl ** (pexp * alpha / (pexp + alpha)))

print(f"analytic.py: {NFAIL} FAIL")
