"""P122 §4 (clamp, kinks, Gaussian scores), §6 (small-score attention, delta-rule energy), §7 (Wick formula (7.5),
(7.6), K/n, softmax-derivative and Leibniz constants of (7.8)/(7.10)/(7.12), final-norm derivatives (7.4)), §9.1
arithmetic, and hypothesis (1.1) on real token layouts (identical prefixes keep C^l singular at every depth)."""
import math
import itertools
import numpy as np
from scipy import integrate, special, stats, optimize
from common import check, summary, A_of, R_of

rng = np.random.default_rng(9122)

# ---- (4.1) boundary mass of the clamp increases with s; (4.11) E rho^j; the interior density and its bound A
d, c = 4, 1.0
for s in (0.4, 0.8):
    N = 2_000_000
    Z = rng.standard_normal((N, d))
    nz = np.linalg.norm(Z, axis=1)
    rho = np.minimum(s * nz / c, 1)
    pi_mc = (rho == 1).mean()
    pi_ex = special.gammaincc(d / 2, c ** 2 / (2 * s * s))
    h = 1e-5
    dpi = (special.gammaincc(d / 2, c ** 2 / (2 * (s + h) ** 2)) - special.gammaincc(d / 2, c ** 2 / (2 * (s - h) ** 2))) / (2 * h)
    fchi = lambda r: r ** (d - 1) * math.exp(-r * r / 2) / (2 ** (d / 2 - 1) * special.gamma(d / 2))
    check(f"(4.1) s = {s}: pi(s) = P(chi_d >= c/s), pi'(s) = (c/s^2) f_chi(c/s) > 0", abs(pi_mc - pi_ex) < 4 * math.sqrt(pi_ex / N) + 1e-6
          and abs(dpi - c / s ** 2 * fchi(c / s)) < 1e-6 and dpi > 0, f"MC {pi_mc:.5f} vs {pi_ex:.5f}; pi' {dpi:.5f}")
    for j in (1, 2, 3):
        a2 = c * c / (2 * s * s)
        ex = (s / c) ** j * 2 ** (j / 2) * special.gammainc((d + j) / 2, a2) * special.gamma((d + j) / 2) / special.gamma(d / 2) + special.gammaincc(d / 2, a2)
        mc, se = (rho ** j).mean(), (rho ** j).std() / math.sqrt(N)
        check(f"(4.11) s = {s}, j = {j}: E rho^j", abs(mc - ex) < 4 * se, f"MC {mc:.5f} ± {se:.1e} vs {ex:.5f}")
    g = 1 - rho[rho < 1] ** 2
    hist, edges = np.histogram(g, bins=40, range=(0, 1))
    dens = hist / N / (edges[1] - edges[0])
    mid = (edges[1:] + edges[:-1]) / 2
    ps = c ** d / (2 ** (d / 2) * special.gamma(d / 2) * s ** d) * (1 - mid) ** (d / 2 - 1) * np.exp(-c * c * (1 - mid) / (2 * s * s))
    A = c ** d * 2 ** max(1 - d / 2, 0) / (2 ** (d / 2) * special.gamma(d / 2) * s ** d)
    check(f"(4.1) s = {s}: interior density p_s(g) of G = 1 - |Q|^2 and its bound A on (0, 1/2]",
          np.abs(dens - ps).max() < 0.03 * ps.max() + 0.02 and ps[mid <= 0.5].max() <= A, f"max hist err {np.abs(dens - ps).max():.3f}; sup {ps[mid <= .5].max():.3f} <= A {A:.3f}")

# ---- (4.2) kink and jump asymptotics, exact by quadrature
p0 = 1 / math.sqrt(2 * math.pi)
for h in (1e-2, 1e-3):
    kink = integrate.quad(lambda x: (h - abs(x)) ** 2 / 4 * stats.norm.pdf(x), -h, h)[0]
    jump = integrate.quad(lambda x: 0.25 * stats.norm.pdf(x), -h, h)[0]
    check(f"(4.2) h = {h}: E Delta^2 / h^3 -> p(0)/6 (x_+), E Delta^2 / h -> p(0)/2 (indicator)",
          abs(kink / h ** 3 / (p0 / 6) - 1) < 1e-4 and abs(jump / h / (p0 / 2) - 1) < 1e-4, f"{kink / h ** 3:.6f} vs {p0 / 6:.6f}; {jump / h:.6f} vs {p0 / 2:.6f}")

# ---- (4.2)/(4.3): Gaussian score estimators of D mu and D^2 mu for a discontinuous integrand; Wick norms
S0 = np.array([[1.0, 0.3], [0.3, 0.7]])
S1 = np.array([[0.4, -0.2], [-0.2, 0.5]])                          # Sigma(s) = S0 + s S1 (affine)
fdis = lambda Y: (np.linalg.norm(Y, axis=-1) > 1.1) * Y[..., 0] ** 2


def mu_exact(s):
    Sg = S0 + s * S1
    Li = np.linalg.cholesky(Sg)
    # polar quadrature over the standard normal z: Y = L z
    f = lambda r, t: fdis(np.array([Li @ np.array([r * math.cos(t), r * math.sin(t)])])) [0] * r * math.exp(-r * r / 2) / (2 * math.pi)
    tot = 0
    for t0 in np.linspace(0, 2 * math.pi, 9)[:-1]:
        tot += integrate.dblquad(lambda r, t: f(r, t), t0, t0 + math.pi / 4, 0, 12, epsabs=1e-11, epsrel=1e-11)[0]
    return tot


hh = 0.02
mus = [mu_exact(s) for s in (-2 * hh, -hh, 0, hh, 2 * hh)]
d1 = (mus[0] - 8 * mus[1] + 8 * mus[3] - mus[4]) / (12 * hh)
d2 = (-mus[0] + 16 * mus[1] - 30 * mus[2] + 16 * mus[3] - mus[4]) / (12 * hh * hh)
Sh = np.linalg.cholesky(S0)
w, Q = np.linalg.eigh(S0)
Sih = Q @ np.diag(w ** -0.5) @ Q.T
E = Sih @ S1 @ Sih
Sr = Q @ np.diag(w ** 0.5) @ Q.T
N = 8_000_000
Z = rng.standard_normal((N, 2))
Y = Z @ Sr.T
qf = np.einsum("ni,ij,nj->n", Z, E, Z) - np.trace(E)
SE = qf / 2
TE = qf ** 2 / 4 - np.einsum("ni,ij,nj->n", Z, E @ E, Z) + np.trace(E @ E) / 2
fv = fdis(Y)
e1, s1 = (fv * SE).mean(), (fv * SE).std() / math.sqrt(N)
e2, s2 = (fv * TE).mean(), (fv * TE).std() / math.sqrt(N)
check("(4.2) D mu = E[f S_E] for a discontinuous f (score of the Gaussian density)", abs(e1 - d1) < 4 * s1, f"{e1:.5f} ± {s1:.1e} vs FD {d1:.5f}")
check("(4.2) D^2 mu = E[f T_E]", abs(e2 - d2) < 4 * s2, f"{e2:.5f} ± {s2:.1e} vs FD {d2:.5f}")
bad = (fv * (qf ** 2 / 4)).mean()
check("(4.2) control: T_E without its -Z'E^2 Z + tr E^2/2 terms", abs(bad - d2) > 10 * s2, f"{bad:.4f}")
for D in (2, 5):
    Em = rng.standard_normal((D, D))
    Em = Em + Em.T
    Z = rng.standard_normal((4_000_000, D))
    qf = np.einsum("ni,ij,nj->n", Z, Em, Z) - np.trace(Em)
    S_, T_ = qf / 2, qf ** 2 / 4 - np.einsum("ni,ij,nj->n", Z, Em @ Em, Z) + np.trace(Em @ Em) / 2
    fro = np.linalg.norm(Em)
    pred = 0.5 * fro ** 4 + np.trace(np.linalg.matrix_power(Em, 4))
    check(f"(4.3) D = {D}: ||S_E||_2^2 = |E|_F^2/2, ||T_E||_2^2 = |E|_F^4/2 + tr E^4 <= 3/2 |E|_F^4",
          abs((S_ ** 2).mean() / (fro ** 2 / 2) - 1) < 0.01 and abs((T_ ** 2).mean() / pred - 1) < 0.03 and pred <= 1.5 * fro ** 4,
          f"{(S_ ** 2).mean():.3f} vs {fro ** 2 / 2:.3f}; {(T_ ** 2).mean():.2f} vs {pred:.2f}")

# ---- (6.1) small-score attention: |Omega_theta - Omega_0|_max <= 3 r^3 theta^2 (2 log 2T + 2) / d
for T, dd in ((8, 8), (32, 8)):
    Cm = 0.5 * np.eye(T) + 0.5 * np.exp(-np.abs(np.subtract.outer(np.arange(T), np.arange(T))) / 3)
    R = R_of(Cm, 1e-6)
    r = R.diagonal().max()
    L = np.linalg.cholesky(R + 1e-12 * np.eye(T))
    Nh = 40_000
    Qs = np.einsum("ij,njc->nic", L, rng.standard_normal((Nh, T, dd)))
    Ks = np.einsum("ij,njc->nic", L, rng.standard_normal((Nh, T, dd)))
    S = np.einsum("nic,njc->nij", Qs, Ks) / dd
    mask = np.tril(np.ones((T, T), bool))

    def Om(th):
        E_ = np.where(mask, th * S, -np.inf)
        P = np.exp(E_ - E_.max(-1, keepdims=True))
        P /= P.sum(-1, keepdims=True)
        return np.einsum("nij,jk,nlk->nil", P, R, P)
    O0 = Om(0.0)[0]
    rows = []
    for th in (0.1, 0.3, 1.0):
        diff = Om(th) - O0
        mx = np.abs(diff.mean(0)).max()
        bd = min(2 * r, 3 * r ** 3 * th ** 2 / dd * (2 * math.log(2 * T) + 2))
        rows.append((th, mx, bd, mx / th ** 2))
    check(f"(6.1) T = {T}, d = {dd}: |Omega_theta - Omega_0|_max <= delta_theta (theta = 0.1, 0.3, 1)", all(m <= b for _, m, b, _ in rows),
          "; ".join(f"th {t}: {m:.2e} <= {b:.2e}" for t, m, b, _ in rows))
    check(f"(6.1) T = {T}: the change is quadratic in theta (no linear term)", abs(rows[0][3] / rows[1][3] - 1) < 0.1,
          f"diff/theta^2 = {rows[0][3]:.4f}, {rows[1][3]:.4f}, {rows[2][3]:.4f}")
for T, val in ((32, 3.869162), (256, 5.428743)):
    check(f"(6.1) coefficient 3 (2 log 2T + 2)/8 at T = {T}", abs(3 / 8 * (2 * math.log(2 * T) + 2) - val) < 1e-6, f"{3 / 8 * (2 * math.log(2 * T) + 2):.6f}")

# ---- (6.3) delta-rule energy recursion (independent coefficients, isotropic k, mean-zero isotropic v)
dk, Tn, N, sv = 4, 6, 400_000, 0.7
al = rng.uniform(0.7, 0.95, (N, Tn))
be = rng.uniform(0, 1, (N, Tn))
k = rng.standard_normal((N, Tn, dk)) * rng.uniform(0.5, 1.5, (N, Tn, 1)) / math.sqrt(dk)
v = rng.standard_normal((N, Tn, dk)) * sv
q = rng.standard_normal((N, Tn, dk)) / math.sqrt(dk)
Sst = np.zeros((N, dk, dk))
rmc, omc = [], []
for t in range(Tn):
    kk = k[:, t]
    Sst = al[:, t, None, None] * (Sst - be[:, t, None, None] * np.einsum("nij,nj,nk->nik", Sst, kk, kk)) + be[:, t, None, None] * np.einsum("ni,nj->nij", v[:, t], kk)
    rmc.append((Sst ** 2).sum((1, 2)).mean())
    omc.append((np.einsum("nij,nj->ni", Sst, q[:, t]) ** 2).sum(1).mean())
m2, m4 = (np.linalg.norm(k, axis=-1) ** 2).mean(), (np.linalg.norm(k, axis=-1) ** 4).mean()
Ea2, Ea2b, Ea2b2, Eb2 = (al ** 2).mean(), (al ** 2 * be).mean(), (al ** 2 * be ** 2).mean(), (be ** 2).mean()
lam = Ea2 - 2 * m2 / dk * Ea2b + m4 / dk * Ea2b2
lamw = Ea2 - 2 * m2 / dk * Ea2b + m2 ** 2 / dk * Ea2b2
rr, rw = 0, 0
for t in range(Tn):
    rr = lam * rr + Eb2 * dk * sv ** 2 * m2
    rw = lamw * rw + Eb2 * dk * sv ** 2 * m2
eq = (np.linalg.norm(q, axis=-1) ** 2).mean()
check("(6.3) delta-rule state energy r_t and E|o_t|^2 = E|q|^2 r_t / d (t = 6)", abs(rmc[-1] / rr - 1) < 0.01 and abs(omc[-1] / (eq / dk * rr) - 1) < 0.015,
      f"MC r {rmc[-1]:.4f} vs {rr:.4f}; |o|^2 {omc[-1]:.4f} vs {eq / dk * rr:.4f}")
check("(6.3) control: m4 replaced by m2^2 (non-Gaussian |k| makes them differ)", abs(rmc[-1] / rw - 1) > 0.02, f"{rw:.4f}")

# ---- (7.5) Wick formula and (7.6) exact zero-logit curvature; K/n for M = m I/n
n, K, B_ = 6, 3, 3
Ms = rng.standard_normal((B_, B_, n, n)) / n                        # M_ai for a, i in [B]
Zr = rng.standard_normal((1_000_000, K, n))
A, Bm = Ms[0, 1], Ms[1, 2]
c_, d_, e_, f_ = 0, 1, 0, 1
lhs = (np.einsum("ni,ij,nj->n", Zr[:, c_], A, Zr[:, d_]) * np.einsum("ni,ij,nj->n", Zr[:, e_], Bm, Zr[:, f_]))
pred = (c_ == d_) * (e_ == f_) * np.trace(A) * np.trace(Bm) + (c_ == e_) * (d_ == f_) * np.trace(A @ Bm.T) + (c_ == f_) * (d_ == e_) * np.trace(A @ Bm)
check("(7.5) E[(Z_c'AZ_d)(Z_e'BZ_f)] (c=e != d=f, nonsymmetric A, B)", abs(lhs.mean() - pred) < 4 * lhs.std() / 1000, f"{lhs.mean():.5f} vs {pred:.5f}")
y = np.array([0, 1, 1])
w = np.array([0.5, 1.0, 0.7])
v = np.array([1.0, 0.6, 0.9])
u = w[:, None] * (1 / K - np.eye(K)[y])
H0 = np.eye(K) / K - 1 / K ** 2
G = np.einsum("nci,aiij,ndj->nacdi", Zr[:200_000], np.stack([Ms[a] for a in range(B_)])[:, None].repeat(B_, 1) if False else Ms[:, :, None], Zr[:200_000]) if False else None
q_ = -np.einsum("ncj,aijk,ndk,id->nac", Zr[:200_000], Ms, Zr[:200_000], u)  # q_a = -G_a u (zero logits)
b_mc = np.einsum("a,nac,cd,nad->n", v, q_, H0, q_)
B0 = sum(v[a] * (u[i] @ u[j]) * (np.trace(Ms[a, i]) * np.trace(Ms[a, j]) / K + (K - 1) / K * np.trace(Ms[a, i] @ Ms[a, j].T)
                                   + np.trace(Ms[a, i] @ Ms[a, j]) / K) for a in range(B_) for i in range(B_) for j in range(B_))
check("(7.6) exact zero-logit curvature B_0 (nonsymmetric cross-Grams)", abs(b_mc.mean() - B0) < 4 * b_mc.std() / math.sqrt(len(b_mc)),
      f"MC {b_mc.mean():.6f} ± {b_mc.std() / math.sqrt(len(b_mc)):.1e} vs {B0:.6f}")
B0w = sum(v[a] * (u[i] @ u[j]) * (np.trace(Ms[a, i]) * np.trace(Ms[a, j]) / K + np.trace(Ms[a, i] @ Ms[a, j]) / K) for a in range(B_) for i in range(B_) for j in range(B_))
check("(7.6) control: without the (K-1)/K tr(M M^T) Wishart term", abs(b_mc.mean() - B0w) > 6 * b_mc.std() / math.sqrt(len(b_mc)), f"{B0w:.6f}")
m = rng.uniform(0.5, 1.5, (B_, B_))
nn = 40
Bi = sum(v[a] * (u[i] @ u[j]) * m[a, i] * m[a, j] / K for a in range(B_) for i in range(B_) for j in range(B_))
Bf = sum(v[a] * (u[i] @ u[j]) * (m[a, i] * m[a, j] / K + (K - 1) / K * m[a, i] * m[a, j] / nn + m[a, i] * m[a, j] / (K * nn))
         for a in range(B_) for i in range(B_) for j in range(B_))
check("§7.3 M = m I/n: the Wishart terms' relative contribution is exactly K/n (+3 at K = 3)", abs(Bf / Bi - 1 - K / nn) < 1e-12, f"{(Bf / Bi - 1) * nn:.6f}")

# ---- (7.8): softmax t-derivative l1 constants a_j and the Leibniz constants 20808/24 = 867, 792/6 = 132, 154/3
def sm_derivs(f, t, J=4, h=1e-2):
    """l1 norms of d^j/dt^j softmax(t f), j = 1..J, by Cauchy's formula on a circle (exact to rounding)."""
    th = np.linspace(0, 2 * math.pi, 64, endpoint=False)
    zc = t + h * np.exp(1j * th)
    x = zc[:, None] * f[None, :]
    e = np.exp(x - x.real.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    return [np.abs((p * np.exp(-1j * j * th)[:, None]).mean(0) * math.factorial(j) / h ** j).sum() for j in range(1, J + 1)]


aj = [2, 6, 26, 150]
worst = np.zeros(4)
for _ in range(3000):
    Kc = rng.integers(2, 7)
    f = rng.standard_normal(Kc) * rng.choice([0.3, 1, 3])
    Fs = np.abs(f).max()
    t = rng.uniform(-2, 2)
    worst = np.maximum(worst, np.array(sm_derivs(f, t, h=0.05 / Fs)) / (np.array(aj) * Fs ** np.arange(1, 5)))
check("(7.8) ||d^j/dt^j softmax(t f)||_1 <= a_j F*^j, a = (2, 6, 26, 150) (j = 1..4; random t, f)", worst.max() <= 1 + 1e-6,
      f"max ratios {np.round(worst, 3).tolist()}")
c = [2, 2, 6, 26, 150]
h = [2, 6, 26, 150, 1082]
a = [1, 2, 6, 26, 150]
hcalc = [a[j] + sum(math.comb(j, i) * a[i] * a[j - i] for i in range(j + 1)) for j in range(5)]
s4 = sum(math.factorial(4) // (math.factorial(i) * math.factorial(j) * math.factorial(4 - i - j)) * c[i] * h[j] * c[4 - i - j]
         for i in range(5) for j in range(5 - i))
s3 = sum(math.factorial(3) // (math.factorial(i) * math.factorial(j) * math.factorial(3 - i - j)) * c[i] * c[j] * c[3 - i - j]
         for i in range(4) for j in range(4 - i))
check("(7.8) h_j = a_j + sum_i C(j,i) a_i a_(j-i) = (2,6,26,150,1082); Leibniz sum 20808, /24 = 867", hcalc == h and s4 == 20808,
      f"h {hcalc}; sum {s4}")
check("(7.12) third-derivative coefficient sum 792, /6 = 132", s3 == 792, f"{s3}")
# (7.10): the gain's 4th Taylor coefficient: r (c) times G u (c): sum_{i+j=4} C(4,i) c_i c_j / 4! * ... the answer's 154/3
s_gain = sum(math.comb(4, i) * c[i] * c[4 - i] for i in range(5)) / 24
check("(7.10) gain remainder constant sum_i C(4,i) c_i c_(4-i) / 4! = 154/3", abs(s_gain - 154 / 3) < 1e-12, f"{s_gain:.4f}")

# ---- (7.4) final RMSNorm derivatives
nn, eps = 7, 0.3
x, uu, vv = rng.standard_normal((3, nn))
Nf = lambda x: x / math.sqrt(eps + x @ x / nn)
s = math.sqrt(eps + x @ x / nn)
DN = uu / s - x * (x @ uu) / (nn * s ** 3)
D2N = -(uu * (x @ vv) + vv * (x @ uu) + x * (uu @ vv)) / (nn * s ** 3) + 3 * x * (x @ uu) * (x @ vv) / (nn ** 2 * s ** 5)
hh = 1e-4
fd1 = (Nf(x + hh * uu) - Nf(x - hh * uu)) / (2 * hh)
fd2 = (Nf(x + hh * uu + hh * vv) - Nf(x + hh * uu - hh * vv) - Nf(x - hh * uu + hh * vv) + Nf(x - hh * uu - hh * vv)) / (4 * hh * hh)
check("(7.4) DN and D^2N of RMSNorm_eps", np.abs(fd1 - DN).max() < 1e-6 and np.abs(fd2 - D2N).max() < 1e-6, f"{np.abs(fd1 - DN).max():.1e}, {np.abs(fd2 - D2N).max():.1e}")

# ---- §9.1 arithmetic
for lab, B, T, L in (("tiny", 4, 32, 4), ("demo", 2, 256, 12)):
    M, dh = B * T, 8
    samp = 4 * M * M * dh + B * T * (T + 1) * dh
    integ = 2 * M * M * dh + 2 * M * M * T + B * T * (T + 1) * dh // 2
    mem = 3 * (L + 2) * M * M * 8
    print(f"   {lab}: M {M}, sampled-value MAC/head {samp:,}, value-integrated {integ:,} (x{integ / samp:.2f}), "
          f"3-path memory {mem / 2 ** 20:.3f} MiB, x32 {32 * mem / 2 ** 20:.1f} MiB; joint train+held-out M = {2 * M}: "
          f"memory x4 = {4 * mem / 2 ** 20:.1f} MiB (x32: {128 * mem / 2 ** 30:.2f} GiB)")
check("§9.1 MAC counts 558,080 / 9,441,280 / 1,327,616 / 138,938,368; memory 2.25 / 84 MiB, x32 72 MiB / 2.625 GiB",
      (4 * 128 ** 2 * 8 + 4 * 32 * 33 * 8, 4 * 512 ** 2 * 8 + 2 * 256 * 257 * 8, 2 * 128 ** 2 * 8 + 2 * 128 ** 2 * 32 + 4 * 32 * 33 * 4,
       2 * 512 ** 2 * 8 + 2 * 512 ** 2 * 256 + 2 * 256 * 257 * 4) == (558080, 9441280, 1327616, 138938368)
      and 3 * 6 * 128 ** 2 * 8 / 2 ** 20 == 2.25 and 3 * 14 * 512 ** 2 * 8 / 2 ** 20 == 84, "reproduced")
ew = 2 + 5 * math.sqrt(2) / 4
check("§9.1 head evaluations 32 x L x 3.767767 N0: 482.274 / 1446.823 / 361.706; setups 1 + 2q = 1.707107",
      abs(32 * 4 * ew - 482.274) < 1e-3 and abs(32 * 12 * ew - 1446.823) < 1e-3 and abs(32 * 3 * ew - 361.706) < 1e-3
      and abs(1 + 2 * 2 ** -1.5 - 1.707107) < 1e-6, f"{32 * 4 * ew:.3f}, {32 * 12 * ew:.3f}, {32 * 3 * ew:.3f}")

# ---- hypothesis (1.1) on token layouts: C^0 = token Gram (embeddings N(0,1)); identical prefixes stay identical
def pop_attention_step(C, Bq, T, d=8, eps=1e-5, alpha2=1.0, heads=4000):
    Mx = Bq * T
    A = A_of(C, eps)
    Zq, Zk, Zv = rng.standard_normal((3, heads, Mx, d))
    Q, K_, V = A @ Zq, A @ Zk, A @ Zv
    mask = np.kron(np.eye(Bq, dtype=bool), np.tril(np.ones((T, T), bool)))
    E_ = np.where(mask, Q @ np.swapaxes(K_, 1, 2) / d, -np.inf)
    P = np.exp(E_ - E_.max(-1, keepdims=True))
    P /= P.sum(-1, keepdims=True)
    O = P @ V
    return C + alpha2 * np.einsum("hmc,hkc->mk", O, O) / d / heads


for lab, toks in (("two sequences sharing a BOS", [[0, 5, 7, 5], [0, 9, 5, 2]]), ("no shared prefix, repeated token", [[1, 5, 7, 5], [0, 9, 5, 2]])):
    Bq, T = len(toks), len(toks[0])
    flat = sum(toks, [])
    C = np.array([[float(a == b) for b in flat] for a in flat])
    lams = [np.linalg.eigvalsh(C)[0]]
    for _ in range(3):
        C = pop_attention_step(C, Bq, T)
        lams.append(np.linalg.eigvalsh(C)[0])
    print(f"   {lab}: lambda_min(C^l), l = 0..3: {[f'{x:.1e}' for x in lams]}")
    if "BOS" in lab:
        check("(1.1) fails at every depth when two sequences share a prefix (identical rows stay identical)", max(lams) < 1e-10,
              f"lambda_min {max(lams):.1e}")
    else:
        check("(1.1) a repeated token alone: C^0 singular, C^1 positive definite (prefixes differ)", lams[0] < 1e-12 and min(lams[1:]) > 1e-3,
              f"{lams[0]:.1e} then {min(lams[1:]):.2e}")
summary()
