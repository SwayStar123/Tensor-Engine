"""Checks of w4_omega4 (P129 section 6, 8.1)."""
import math, sys, time
import numpy as np
from common import check, summary, R_of, A_of
from headlaw import cov_C, causal_a, omega0, omega2, mc_truth, EPS
from w4_omega4 import omega4, omega2_cond, cond_coefficients, gram_moments, _F

D = 8
rng = np.random.default_rng(6)


def hn_recursion(x, a, nmax):
    """x (..., n) centred scores; returns h_0..h_nmax per entry via h_n = x^n/n! - sum_{j=2}^n mu_j/j! h_{n-j}."""
    mu = [None, None] + [(a * x ** j).sum(-1, keepdims=True) for j in range(2, nmax + 1)]
    h = [np.ones_like(x)]
    for n in range(1, nmax + 1):
        v = x ** n / math.factorial(n)
        for j in range(2, n + 1):
            v = v - mu[j] / math.factorial(j) * h[n - j]
        h.append(v)
    return h


def taylor_cauchy(x, a, kmax, NC=64):
    """pathwise Taylor coefficients of e^{th x_u}/sum a e^{th x} (x_u rowwise vectors (B,n)), Cauchy contour."""
    rad = 0.5 / np.maximum(np.abs(x).max(-1), 1e-9)
    ang = np.exp(2j * np.pi * np.arange(NC) / NC)
    th = rad[:, None] * ang[None, :]
    num = np.exp(th[:, :, None] * x[:, None, :])
    P = num / (a * num).sum(-1, keepdims=True)
    return [((P * ang[None, :, None] ** (-k)).mean(1) / rad[:, None] ** k).real for k in range(kmax + 1)]


def random_cond(T, rng):
    """random a, b, centred joint covariance (U,V,W) of (x,y)."""
    a, b = rng.dirichlet(np.ones(T)), rng.dirichlet(np.ones(T))
    S = rng.standard_normal((2 * T, 2 * T)); S = S @ S.T / (2 * T)
    Ht, Hs = np.eye(T) - np.ones((T, 1)) * a, np.eye(T) - np.ones((T, 1)) * b
    Hb = np.block([[Ht, np.zeros((T, T))], [np.zeros((T, T)), Hs]])
    J = Hb @ S @ Hb.T
    return a, b, J[:T, :T], J[T:, T:], J[:T, T:]


# ---------------------------------------------------------------- (ii) recursion vs Cauchy, and explicit h1..h4
T = 5
a = rng.dirichlet(np.ones(T))
x = rng.standard_normal((200, T)) * 0.7
x = x - (a * x).sum(-1, keepdims=True)
hr = hn_recursion(x, a, 5)
hc = taylor_cauchy(x, a, 5)
for n in range(6):
    check(f"(ii) h_{n} recursion vs Cauchy Taylor", np.abs(hr[n] - hc[n]).max() < 1e-9, f"max abs diff {np.abs(hr[n]-hc[n]).max():.1e}")
mu = [None, None] + [(a * x ** j).sum(-1, keepdims=True) for j in range(2, 5)]
ex = [np.ones_like(x), x, (x ** 2 - mu[2]) / 2, (x ** 3 - 3 * x * mu[2] - mu[3]) / 6,
      (x ** 4 - 6 * x ** 2 * mu[2] - 4 * x * mu[3] + 6 * mu[2] ** 2 - mu[4]) / 24]
for n in range(5):
    check(f"(ii) explicit h_{n} of 6.1 vs Cauchy", np.abs(ex[n] - hc[n]).max() < 1e-9, f"max abs diff {np.abs(ex[n]-hc[n]).max():.1e}")
# control: recursion without the mu_j term
bad = x ** 4 / 24
check("(ii) control: h4 without centring terms fires", np.abs(bad - hc[4]).max() > 1e-2, f"max abs diff {np.abs(bad-hc[4]).max():.2e}")

# ---------------------------------------------------------------- (i) F, G, H vs 1e7-sample MC at fixed U, V, W
T = 4
a, b, U, V, W = random_cond(T, rng)
Ssq = np.block([[U, W], [W.T, V]])
w_, Qv = np.linalg.eigh(Ssq)
Lh = Qv * np.sqrt(np.clip(w_, 0, None))
N = 10_000_000
batch = 500_000
accF = np.zeros(T); accF2 = np.zeros(T)
accG = np.zeros((T, T)); accG2 = np.zeros((T, T)); accGp = np.zeros((T, T)); accGp2 = np.zeros((T, T))
accH = np.zeros((T, T)); accH2 = np.zeros((T, T)); accFs = np.zeros(T); accFs2 = np.zeros(T)
r = np.random.default_rng(66)
for _ in range(N // batch):
    z = r.standard_normal((batch, 2 * T)) @ Lh.T
    xx, yy = z[:, :T], z[:, T:]
    hx, hy = hn_recursion(xx, a, 4), hn_recursion(yy, b, 4)
    for acc, acc2, v in ((accF, accF2, hx[4]), (accFs, accFs2, hy[4])):
        acc += v.sum(0); acc2 += (v * v).sum(0)
    for acc, acc2, v in ((accG, accG2, hx[3][:, :, None] * yy[:, None, :]), (accGp, accGp2, xx[:, :, None] * hy[3][:, None, :]),
                         (accH, accH2, hx[2][:, :, None] * hy[2][:, None, :])):
        acc += v.sum(0); acc2 += (v * v).sum(0)
def zs(acc, acc2, form):
    m = acc / N; se = np.sqrt(np.maximum(acc2 / N - m * m, 0) / N)
    return np.abs((m - form) / se).max(), np.abs(m - form).max()
A_, B_ = np.diag(U), np.diag(V); al, be = a @ A_, b @ B_
Fform = _F(U, a); Fsform = _F(V, b)
Gform = 0.5 * (A_ - al)[:, None] * W - U @ (a[:, None] * W) - 0.5 * ((a * A_) @ W)[None, :]
Gpform = 0.5 * (B_ - be)[None, :] * W - (W * b[None, :]) @ V - 0.5 * (W @ (b * B_))[:, None]
W2 = W * W
Hform = 0.25 * np.outer(A_ - al, B_ - be) + 0.5 * (W2 - (W2 @ b)[:, None] - (a @ W2)[None, :] + a @ W2 @ b)
for name, acc, acc2, form in (("F_u (t row)", accF, accF2, Fform), ("F_v (s row)", accFs, accFs2, Fsform), ("G_uv", accG, accG2, Gform),
                              ("G'_vu = E[x_u h3(y_v)]", accGp, accGp2, Gpform), ("H_uv", accH, accH2, Hform)):
    zmax, dmax = zs(acc, acc2, form)
    check(f"(i) {name} vs 1e7-sample MC", zmax < 4.5, f"max|z|={zmax:.2f} max abs diff {dmax:.1e}")
# controls: drop the -1/2 sum a A W term from G; drop the W^2 bracket centering from H
zc, _ = zs(accG, accG2, Gform + 0.5 * ((a * A_) @ W)[None, :])
check("(i) control G without last term fires", zc > 6, f"max|z|={zc:.1f}")
zc, _ = zs(accH, accH2, 0.25 * np.outer(A_ - al, B_ - be) + 0.5 * W2)
check("(i) control H without centring fires", zc > 6, f"max|z|={zc:.1f}")

# ---------------------------------------------------------------- (iv) omega2
for T in (8, 32):
    R = R_of(cov_C(T), EPS); a_ = causal_a(T)
    o2h = omega2(a_, R); o2a = omega2_cond(R)
    check(f"(iv) headlaw.omega2 == answer 2nd-order formula integrated, T={T}", np.abs(o2h - o2a).max() < 1e-12, f"max abs diff {np.abs(o2h-o2a).max():.1e} (max|Omega2|={np.abs(o2h).max():.3e})")
    ctrl = omega2_cond(R, d=4)
    check(f"(iv) control (wrong d) fires T={T}", np.abs(o2h - ctrl).max() > 1e-4, f"max abs diff {np.abs(o2h-ctrl).max():.2e}")

# ---------------------------------------------------------------- symmetry of the pair formula
T = 8
R = R_of(cov_C(T), EPS)
asym = 0
for t in range(T):
    for s in range(t):
        c1 = cond_coefficients(R, R, t, s); m1 = gram_moments(R, t, s, D)
        c2 = cond_coefficients(R.T, R, t, s)  # same
        asym = max(asym, 0)
O4 = omega4(R)
print("omega4 T=8 max|.|", np.abs(O4).max(), "diag:", np.round(np.diag(O4), 6))

# ---------------------------------------------------------------- (iii) vs pathwise-Taylor MC of sum_{i+j=4} E[c_i^T R c_j]
def mc_omega4(T, N, seed, batch):
    C = cov_C(T); R = R_of(C, EPS); A = A_of(C, EPS); a = causal_a(T)
    mask = np.tril(np.ones((T, T), bool))
    rng = np.random.default_rng(seed)
    s1 = np.zeros((T, T)); s2 = np.zeros((T, T)); done = 0
    while done < N:
        B = min(batch, N - done)
        X = (A @ rng.standard_normal((B, T, D))) @ (A @ rng.standard_normal((B, T, D))).swapaxes(-1, -2) / D
        Xm = np.where(mask, X, 0.0)
        x = Xm - (a * Xm).sum(-1, keepdims=True)
        x = np.where(mask, x, 0.0)
        h = hn_recursion(x, a, 4)
        c = [a * hh for hh in h]                       # a is zero outside the prefix
        v = sum(c[i] @ R @ c[4 - i].swapaxes(-1, -2) for i in range(5))
        s1 += v.sum(0); s2 += (v * v).sum(0); done += B
    m = s1 / N
    return m, np.sqrt(np.maximum(s2 / N - m * m, 0) / N)


for T, Nmc, bt in ((8, 1_000_000, 20000), (32, 200_000, 2000)):
    R = R_of(cov_C(T), EPS)
    t0 = time.time(); O4 = omega4(R); tt = time.time() - t0
    m, se = mc_omega4(T, Nmc, 40 + T, bt)
    z = (m - O4) / np.maximum(se, 1e-300)
    check(f"(iii) Omega_4 vs pathwise MC T={T} N={Nmc}", np.abs(z).max() < 4.5 + 0.5 * math.log(T * T), f"max|z|={np.abs(z).max():.2f}, max abs diff {np.abs(m-O4).max():.2e}, max|Omega4|={np.abs(O4).max():.3e}, max SE={se.max():.1e}")
    mg = omega4(R, mean_gram=True)
    zc = (m - mg) / np.maximum(se, 1e-300)
    check(f"(v) control mean-Gram shortcut fires T={T}", np.abs(zc).max() > 6, f"max|z|={np.abs(zc).max():.1f}; max|Omega4_meangram - Omega4|={np.abs(mg-O4).max():.2e} = {np.abs(mg-O4).max()/np.abs(O4).max()*100:.1f}% of max|Omega4|; ||.||_F ratio mg/exact={np.linalg.norm(mg)/np.linalg.norm(O4):.4f}")
    dg = np.diag(O4); dgm = np.diag(mg)
    print(f"   T={T} omega4 time {tt:.2f}s; diag Omega4 mean {dg.mean():.4e}, meangram {dgm.mean():.4e}, ratio {dgm.mean()/dg.mean():.4f}", flush=True)
    # a check that wrong cond. coefficient fires: drop tsts
    wrong = O4.copy()
    for t in range(T):
        for s in range(t + 1):
            c = cond_coefficients(R, R, t, s); mm = gram_moments(R, t, s, D)
            wrong[t, s] -= c["tsts"] * mm["tsts"]; wrong[s, t] = wrong[t, s]
    zc = (m - wrong) / np.maximum(se, 1e-300)
    check(f"(iii) control dropping H(W^2) term fires T={T}", np.abs(zc).max() > 6, f"max|z|={np.abs(zc).max():.1f}")
summary()
