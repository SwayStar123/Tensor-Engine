"""Identities and bounds: (6)-(7), (24), (27), (32)-(33), (36), (43) J, (52), (54), (59)-(63), (64) by finite
differences, (65)-(67), (69), (73), (77) q, and the arithmetic of section 12 / (49)."""
import math
import numpy as np
from scipy import special, integrate
from common import check, summary, silu, sigmoid, l2

rng = np.random.default_rng(7)

# ---- (6)-(7): A A^T + b b^T <= I and ||l_t|| <= 1, worst case over random and extreme packets
d, p, T = 8, 8, 40
worst, worst_l = -1, 0
for trial in range(2000):
    k = l2(rng.standard_normal((T, d))) * rng.uniform(0, 1, (T, 1)) ** (trial % 2 == 0)
    beta = rng.uniform(0, 1, T) if trial % 3 else np.ones(T)
    lam = rng.uniform(0, 1, (T, d)) if trial % 5 else np.ones((T, d))
    L = np.zeros((d, 0))
    for t in range(T):
        A = (np.eye(d) - beta[t] * np.outer(k[t], k[t])) @ np.diag(lam[t])
        b = beta[t] * k[t]
        worst = max(worst, np.linalg.eigvalsh(A @ A.T + np.outer(b, b)).max())
        L = np.hstack([A @ L, b[:, None]])
    q = l2(rng.standard_normal(d))
    worst_l = max(worst_l, np.linalg.norm(L.T @ q), np.linalg.eigvalsh(L @ L.T).max())
check("(6) lambda_max(A A^T + b b^T) <= 1 (2000 sequences x 40 packets; beta = 1, Lam = I edges)", worst <= 1 + 1e-12,
      f"max {worst:.15f}")
check("(7) ||L_t L_t^T|| <= 1, ||l_t|| <= 1", worst_l <= 1 + 1e-12, f"max {worst_l:.15f}")
kbig = l2(rng.standard_normal(d)) * 1.3
A = np.eye(d) - np.outer(kbig, kbig)
check("(6) control: ||k|| = 1.3 (no clamp) violates it", np.linalg.eigvalsh(A @ A.T + np.outer(kbig, kbig)).max() > 1,
      f"{np.linalg.eigvalsh(A @ A.T + np.outer(kbig, kbig)).max():.3f}")

# ---- (5) value elimination: E_v[o_t o_s^T] = (l_t^T R l_s) I_p, Gaussian v with AR(1) R
k = l2(rng.standard_normal((T, d)))
q = l2(rng.standard_normal((T, d)))
beta, lam = rng.uniform(0, 1, T), rng.uniform(0.5, 1, (T, d))
R = 0.7 ** np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
L = np.zeros((d, 0))
ell = []
for t in range(T):
    A = (np.eye(d) - beta[t] * np.outer(k[t], k[t])) @ np.diag(lam[t])
    L = np.hstack([A @ L, (beta[t] * k[t])[:, None]])
    ell.append(np.concatenate([L.T @ q[t], np.zeros(T - t - 1)]))
ell = np.array(ell)
Gam = ell @ R @ ell.T
n = 200_000
v = np.einsum("ts,nsp->ntp", np.linalg.cholesky(R), rng.standard_normal((n, T, p)))
S = np.zeros((n, d, p))
o = []
for t in range(T):
    S = lam[t][None, :, None] * S
    S = S - beta[t] * k[t][None, :, None] * np.einsum("k,nkv->nv", k[t], S)[:, None, :]
    S = S + beta[t] * k[t][None, :, None] * v[:, t, None, :]
    o.append(np.einsum("k,nkv->nv", q[t], S))
o = np.stack(o, 1)
emp = np.einsum("ntp,nsp->ts", o, o) / (n * p)
check("(5) Gamma = l^T R l against MC over values (fixed packets, AR(1) R)", np.abs(emp - Gam).max() < 0.01,
      f"max|diff| {np.abs(emp - Gam).max():.4f} (MC se ~{Gam.max() * np.sqrt(2 / (n * p)):.4f}), max|Gamma| "
      f"{np.abs(Gam).max():.4f} <= ||R|| {np.linalg.eigvalsh(R).max():.3f}")
off = np.abs(np.einsum("ntp,nsq->tspq", o[:, -3:], o[:, -3:]) / n)
off = off[..., ~np.eye(p, dtype=bool)].max()
check("(5) value channels uncorrelated (Gaussian centred v)", off < 0.01, f"max off-diag {off:.4f}")

# ---- (64): reverse scan vs central finite differences, GDN and KDA (key-channel decay = engine orientation)
def fwd(q, k, v, b, a):
    S = np.zeros((p, d))       # answer's orientation S in R^{p x d}: S_t = S_{t-1} Lam H + v b^T
    outs, Ss = [], [S]
    for t in range(len(b)):
        Lam = np.diag(a[t]) if a.ndim == 2 else a[t] * np.eye(d)
        H = np.eye(d) - b[t] * np.outer(k[t], k[t])
        S = S @ Lam @ H + b[t] * np.outer(v[t], k[t])
        Ss.append(S)
        outs.append(S @ q[t])
    return np.array(outs), Ss


def engine_fwd(q, k, v, b, a):
    S = np.zeros((d, p))
    outs = []
    for t in range(len(b)):
        S = (a[t][:, None] if a.ndim == 2 else a[t]) * S
        S = S - b[t] * np.outer(k[t], k[t] @ S)
        S = S + b[t] * np.outer(k[t], v[t])
        outs.append(S.T @ q[t])
    return np.array(outs)


Tt = 7
for kda in (False, True):
    q, k, v = rng.standard_normal((Tt, d)), rng.standard_normal((Tt, d)) / 3, rng.standard_normal((Tt, p))
    b = rng.uniform(0.2, 0.9, Tt)
    a = rng.uniform(0.5, 1, (Tt, d)) if kda else rng.uniform(0.5, 1, Tt)
    g = rng.standard_normal((Tt, p))
    o, Ss = fwd(q, k, v, b, a)
    eo = engine_fwd(q, k, v, b, a)
    check(f"{'KDA' if kda else 'GDN'} (1) S_{{t-1}} Lam H + v b^T = torch_ops.delta_rule (transposed)",
          np.abs(o - eo).max() < 1e-12, f"max diff {np.abs(o - eo).max():.1e}")
    grads = {x: np.zeros_like(y) for x, y in zip("qkvba", (q, k, v, b, a))}
    G = np.zeros((p, d))
    for t in reversed(range(Tt)):
        Lam = np.diag(a[t]) if kda else a[t] * np.eye(d)
        H = np.eye(d) - b[t] * np.outer(k[t], k[t])
        G = G + np.outer(g[t], q[t])
        Y = Ss[t]
        U = Y @ Lam
        e = v[t] - U @ k[t]
        grads["v"][t] = b[t] * G @ k[t]
        grads["b"][t] = e @ G @ k[t]
        grads["k"][t] = b[t] * G.T @ e - b[t] * U.T @ G @ k[t]
        grads["q"][t] = Ss[t + 1].T @ g[t]
        grads["a"][t] = np.diag(Y.T @ G @ H) if kda else np.sum(G * (Y @ H))
        G = G @ H @ Lam
    err = 0
    args = dict(zip("qkvba", (q, k, v, b, a)))
    for x in "qkvba":
        for idx in np.ndindex(args[x].shape):
            h = 1e-6
            plus = {y: z.copy() for y, z in args.items()}
            minus = {y: z.copy() for y, z in args.items()}
            plus[x][idx] += h
            minus[x][idx] -= h
            fd = ((fwd(**plus)[0] * g).sum() - (fwd(**minus)[0] * g).sum()) / (2 * h)
            err = max(err, abs(fd - grads[x][idx]))
    check(f"{'KDA' if kda else 'GDN'} (64) reverse scan = central FD (all of q, k, v, beta, alpha)", err < 1e-7,
          f"max |FD - (64)| {err:.1e}")
    if kda:   # control: the value-channel decay reading of alpha_t S_{t-1}
        S = np.zeros((p, d))
        ow = []
        for t in range(Tt):
            S = np.diag(a[t][:p]) @ S @ (np.eye(d) - b[t] * np.outer(k[t], k[t])) + b[t] * np.outer(v[t], k[t])
            ow.append(S @ q[t])
        check("KDA control: the left (value-channel) decay is a different scan", np.abs(np.array(ow) - o).max() > 1e-3,
              f"max diff {np.abs(np.array(ow) - o).max():.3f}")

# ---- (27) radial moments rho_j and (24) M2, K4 for unclamped-by-silu radial keys
for dd, sig, c in ((8, 0.4, 1.0), (8, 1.0, 1.5), (4, 1.0, 0.7)):
    z = sig * rng.standard_normal((2_000_000, dd))
    r = np.linalg.norm(z, axis=1)
    kk = z / np.maximum(r, c)[:, None]
    x = c ** 2 / (2 * sig ** 2)
    for j in (2, 4):
        rho = (2 ** (j / 2) * sig ** j / c ** j * special.gammainc((dd + j) / 2, x) * special.gamma((dd + j) / 2)
               / special.gamma(dd / 2) + special.gammaincc(dd / 2, x))
        mc = (np.minimum(r / c, 1) ** j).mean()
        se = (np.minimum(r / c, 1) ** j).std() / np.sqrt(len(r))
        check(f"(27) rho_{j} d={dd} sigma={sig} c={c}", abs(rho - mc) < 4 * se, f"{rho:.6f} vs MC {mc:.6f} +- {se:.1e}")
    X = rng.standard_normal((dd, dd))
    u, vv = (np.minimum(r / c, 1) ** 2).mean() / dd, (np.minimum(r / c, 1) ** 4).mean() / (dd * (dd + 2))
    K4 = np.einsum("ni,nj,nk,nl,jk->il", kk[:400_000], kk[:400_000], kk[:400_000], kk[:400_000], X, optimize=True) / 400_000
    pred = vv * (np.trace(X) * np.eye(dd) + X + X.T)
    check(f"(24) K4(X) = v (tr X I + X + X^T), d={dd}", np.abs(K4 - pred).max() < 3e-3,
          f"max diff {np.abs(K4 - pred).max():.1e} (scale {np.abs(pred).max():.3f})")

# ---- (32)/(33): commutant dimensions of O(h) fixing r coordinates, acting on Mat_d / Sym_d by conjugation
def commutant_dim(dd, r, sym, special_only=False):
    hh = dd - r
    basis = []
    for i in range(dd):
        for j in range(dd):
            if sym and j < i:
                continue
            E = np.zeros((dd, dd))
            E[i, j] = 1
            if sym:
                E[j, i] = 1
            basis.append(E)
    B = np.array([E.ravel() for E in basis]).T
    Bp = np.linalg.pinv(B)
    eqs = []
    for i in range(4):
        Qh, _ = np.linalg.qr(rng.standard_normal((hh, hh)))
        if np.linalg.det(Qh) * (1 if special_only else (-1) ** i) < 0:       # alternate det +1 / -1: O(h), not SO(h)
            Qh[:, 0] *= -1
        g = np.eye(dd)
        g[r:, r:] = Qh
        rho = np.array([Bp @ (g @ E @ g.T).ravel() for E in basis]).T       # rep matrix
        n = rho.shape[0]
        eqs.append(np.kron(np.eye(n), rho) - np.kron(rho.T, np.eye(n)))      # X rho = rho X
    M = np.vstack(eqs)
    return M.shape[1] - np.linalg.matrix_rank(M, tol=1e-8)


ok = []
for dd, r in ((4, 0), (4, 1), (5, 2), (5, 3), (6, 1), (4, 2)):
    got_m, got_s = commutant_dim(dd, r, False), commutant_dim(dd, r, True)
    exp_m, exp_s = (r * r + 1) ** 2 + 4 * r * r + 2, (r * (r + 1) // 2 + 1) ** 2 + r * r + 1
    ok.append((dd, r, got_m, exp_m, got_s, exp_s))
check("(32)/(33) commutant dims (d, r) in (4,0),(4,1),(5,2),(5,3),(6,1),(4,2)",
      all(a == b and c == e for _, _, a, b, c, e in ok), str([(dd, r, gm, em, gs, es) for dd, r, gm, em, gs, es in ok]))

check("(32) needs reflections: SO(4) at r = 0 has the Hodge star, Mat_4 commutant 4 not 3", commutant_dim(4, 0, False, True) == 4,
      f"{commutant_dim(4, 0, False, True)}")

# ---- exchangeable reduction (28)-(31): orbits of S_d on index 4-tuples (permutation commutant on Mat_d) and pairs
def orbits(n, d=8):
    return len({tuple(x.index(y) for y in x) for x in map(tuple, np.ndindex(*(d,) * n))})


check("permutation commutant on Mat_8: dim 15 (Bell B_4); invariant matrices {I, J}: 2", orbits(4) == 15 and orbits(2) == 2,
      f"{orbits(4)}, {orbits(2)}")

# ---- (52) Phi_eps and (60)/(61) psi_8, (62) tail, (59) truncation, (63) deficit bound, (54) concavity counterexample
def Phi(a, b, z, eps, p=8):
    f = lambda y, x: (z / math.pi) * 4 * np.exp(-eps * (x * x + y * y)) * (
        1 + 2 * a * x * x / p + 2 * b * y * y / p + 4 * (a * b - z * z) * x * x * y * y / p ** 2) ** (-p / 2 - 1)
    return integrate.dblquad(f, 0, np.inf, 0, np.inf, epsabs=1e-11, epsrel=1e-9)[0]   # u = x^2, v = y^2


def Phi_mc(a, b, z, eps, n=4_000_000, p=8):
    L = np.linalg.cholesky(np.array([[a, z], [z, b]]) + 1e-15 * np.eye(2))
    g = rng.standard_normal((n, p, 2)) @ L.T
    ot, os_ = g[..., 0], g[..., 1]
    y = (ot / np.sqrt(eps + (ot ** 2).mean(1, keepdims=True))) * (os_ / np.sqrt(eps + (os_ ** 2).mean(1, keepdims=True)))
    per = y.mean(1)
    return per.mean(), per.std() / np.sqrt(n)


for a, b, z, eps in ((1.0, 0.5, 0.4, 0.3), (0.2, 2.0, -0.5, 0.05), (1.0, 1.0, 1.0, 0.1), (0.01, 0.02, 0.01, 1e-3)):
    ph, (m, se) = Phi(a, b, z, eps), Phi_mc(a, b, z, eps)
    check(f"(52) Phi_eps(a={a}, b={b}, z={z}, eps={eps}) = MC", abs(ph - m) < 4.5 * se, f"{ph:.6f} vs {m:.6f} +- {se:.1e}")
ph = Phi(1.0, 0.5, 0.4, 0.3)
wrong = integrate.dblquad(lambda y, x: (0.4 / math.pi) * 4 * np.exp(-0.3 * (x * x + y * y)) * (
    1 + 2 * x * x / 8 + 2 * 0.5 * y * y / 8 + 4 * (0.5 - 0.16) * x * x * y * y / 64) ** (-4), 0, np.inf, 0, np.inf)[0]
check("(52) control: exponent -p/2 in place of -p/2-1", abs(wrong - ph) > 0.01, f"{wrong:.5f} vs {ph:.5f}")


def psi8(rho, N=200):
    n = np.arange(N)
    coef = np.exp(2 * special.gammaln(n + 0.5) - 2 * special.gammaln(0.5) - special.gammaln(n + 5)
                  + special.gammaln(5) - special.gammaln(n + 1))
    return 1225 * math.pi / 4096 * rho * np.sum(coef * rho ** (2 * n))


for rho in (0.3, -0.7, 0.95):
    m, se = Phi_mc(1.0, 2.0, rho * math.sqrt(2.0), 0.0)
    general = (2 * math.exp(2 * special.gammaln(4.5) - 2 * special.gammaln(4)) / 8 * rho
               * special.hyp2f1(0.5, 0.5, 5, rho ** 2))
    check(f"(60)/(61) Phi_0 = psi_8(rho={rho}) = E cos angle (MC)", abs(psi8(rho) - m) < 4.5 * se
          and abs(general - psi8(rho)) < 1e-12, f"psi8 {psi8(rho):.6f}, 2F1 form {general:.6f}, MC {m:.6f} +- {se:.1e}")
tails = []
for N in (1, 3, 10, 30):
    nn = np.arange(N + 1, 200_000)
    coef = np.exp(2 * special.gammaln(nn + 0.5) - 2 * special.gammaln(0.5) - special.gammaln(nn + 5)
                  + special.gammaln(5) - special.gammaln(nn + 1))
    tails.append((N, 1225 * math.pi / 4096 * coef.sum(), 6 / (N + 1) ** 4))
check("(62) sup tail <= 6/(N+1)^4 (at rho = 1)", all(t <= b for _, t, b in tails),
      "; ".join(f"N={N}: {t:.2e} <= {b:.2e} (ratio {b / t:.1f})" for N, t, b in tails))
nsamp = np.arange(0, 60)
lhs = np.exp(2 * special.gammaln(nsamp + 0.5) - 2 * special.gammaln(0.5) - special.gammaln(nsamp + 5) + special.gammaln(5)
             - special.gammaln(nsamp + 1))
rhs = 24 / ((nsamp + 1) * (nsamp + 2) * (nsamp + 3) * (nsamp + 4)) * (special.comb(2 * nsamp, nsamp) / 4.0 ** nsamp) ** 2
check("(62) coefficient identity and <= 24/(n+1)^5", np.allclose(lhs, rhs, rtol=1e-12) and np.all(lhs <= 24 / (nsamp + 1) ** 5),
      f"max rel {np.abs(lhs / rhs - 1).max():.1e}")
for eps, U in ((0.3, 5.0), (0.05, 30.0), (0.3, 1.0)):
    a, b, z = 1.0, 0.5, 0.4
    f = lambda y, x: (z / math.pi) * 4 * np.exp(-eps * (x * x + y * y)) * (
        1 + 2 * a * x * x / 8 + 2 * b * y * y / 8 + 4 * (a * b - z * z) * x * x * y * y / 64) ** (-5)
    tr = integrate.dblquad(f, 0, math.sqrt(U), 0, math.sqrt(U), epsabs=1e-12)[0]
    full = Phi(a, b, z, eps)
    check(f"(59) truncation |Phi - Phi_U| <= 2 erfc sqrt(eps U), eps={eps} U={U}",
          abs(full - tr) <= 2 * special.erfc(math.sqrt(eps * U)),
          f"{abs(full - tr):.2e} <= {2 * special.erfc(math.sqrt(eps * U)):.2e}")
for a, eps in ((1.0, 0.05), (0.3, 0.01)):
    chi = rng.chisquare(8, 4_000_000)
    deficit = np.mean(8 * eps / (8 * eps + a * chi))
    bound = min((eps * 8 / 2) ** qq * math.exp(special.gammaln(4 - qq) - special.gammaln(4)) * a ** -qq for qq in (0.5, 1.0))
    check(f"(63) 1 - E y^2 <= (eps p/2)^q Gamma(p/2-q)/Gamma(p/2) a^-q (a={a}, eps={eps})", deficit <= bound,
          f"{deficit:.4f} <= {bound:.4f}")
f = lambda a: np.mean(a * chi / (8 * 0.1 + a * chi))
check("(54)/(55) counterexample: E Phi(a) at a in {0, 2} vs a = 1 (equal E a)", abs(0.5 * f(2.0) - f(1.0)) > 0.01,
      f"{0.5 * f(2.0):.4f} vs {f(1.0):.4f}")

# ---- (43) J(nu) and (42) <= (43); (65)-(67) sups; (69) radial clamp-Jacobian sandwich; (73)
for nu in (0.1, 0.5, 0.9, 0.99):
    J = (-math.log(1 - nu) - nu) / nu ** 2
    num = integrate.quad(lambda th: (1 - th) / (1 - th * nu) ** 2, 0, 1)[0]
    check(f"(43) J({nu}) = int (1-th)/(1-nu th)^2", abs(J - num) < 1e-10, f"{J:.8f} vs {num:.8f}")
h = np.array([-0.6, 0.3, 1.5, 0.0, -0.2])
for mg in (1, 8):
    inner = lambda th: (1 - th) * math.sqrt(mg ** 2 / 2 * np.sum(h ** 2 / (1 + th * h) ** 2) ** 2
                                            + mg * np.sum(h ** 4 / (1 + th * h) ** 4))
    b42 = integrate.quad(inner, 0, 1)[0]
    b43 = math.sqrt(mg ** 2 / 2 * np.sum(h ** 2) ** 2 + mg * np.sum(h ** 4)) * (-math.log(0.4) - 0.6) / 0.36
    check(f"(42) <= (43), m_g={mg}", b42 <= b43, f"{b42:.4f} <= {b43:.4f}")
x = np.linspace(-30, 30, 2_000_001)
ds = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
check("(65) |silu'| <= 5/4", np.abs(ds).max() <= 1.25, f"sup {np.abs(ds).max():.5f} (true sup ~1.0998)")
for A in (0.5, 1.0, 5.0):
    alpha = np.exp(-A * np.logaddexp(0, x))
    dal = np.abs(np.gradient(alpha, x))
    check(f"(67) sup|alpha'| = (A/(A+1))^(A+1), A={A}", abs(dal.max() - (A / (A + 1)) ** (A + 1)) < 1e-6,
          f"{dal.max():.6f} vs {(A / (A + 1)) ** (A + 1):.6f}")
eng = np.abs(np.gradient(np.exp(-5 * sigmoid(x - 4)), x)).max()
check("(67) does not cover the engine decay exp(-5 sigmoid(x - 4)) (a different map); its sup|alpha'|", True,
      f"{eng:.4f} = max_s 5 s(1-s) e^(-5 s)")
dd, c, sig = 8, 1.0, 0.35
z = sig * rng.standard_normal((2_000_000, dd))
r = np.linalg.norm(z, axis=1)
inside = r < c
X = rng.standard_normal((dd, dd))
u = z / r[:, None]
Jx = np.where(inside[:, None, None], np.eye(dd) / c, (np.eye(dd) - np.einsum("ni,nj->nij", u, u)) / r[:, None, None])
emp = np.einsum("nij,jk,nkl->il", Jx[:300_000], X, Jx[:300_000], optimize=True) / 300_000
pc, hc = inside.mean(), np.where(inside, 0, r ** -2.0).mean()
pred = (pc / c ** 2 + (1 - 2 / dd) * hc) * X + hc / (dd * (dd + 2)) * (X + X.T + np.trace(X) * np.eye(dd))
check("(69) E[J X J] radial (p_c = {:.3f})".format(pc), np.abs(emp - pred).max() < 0.03 * np.abs(pred).max(),
      f"max diff {np.abs(emp - pred).max():.3e} of {np.abs(pred).max():.3f}")
xx = rng.standard_normal((1000, 8)) * rng.uniform(0, 3, (1000, 1))
eps = 0.01
rr = np.sqrt(eps + (xx ** 2).mean(1))
nrm = max(np.linalg.norm(np.eye(8) / r_ - np.outer(v_, v_) / (8 * r_ ** 3), 2) for v_, r_ in zip(xx, rr))
check("(73) ||J_eps|| <= eps^-1/2", nrm <= eps ** -0.5 + 1e-9, f"{nrm:.3f} <= {eps ** -0.5:.3f}")

# ---- section 12 and (49) arithmetic
rows = [(4 * 32 * 33 // 2, 2112), (2 * 256 * 257 // 2, 65792), (4 * 32 ** 2, 4096), (2 * 256 ** 2, 131072),
        (36 * 36 * 128, 165888), (36 * 36 * 512, 663552), (512 * 2112, 1081344), (512 * 65792, 33685504),
        (4 ** 24, 281474976710656), (129 * 130 // 2, 8385), (193 * 194 // 2, 18721), (math.comb(11, 4), 330)]
check("section 12.1, 12.3, 10.4, 6.1 counts", all(a == b for a, b in rows), str(rows))
check("(49) storage 4^24 x 36 x 8 B = 81.06 PB; 4^32 x 128, x 512",
      abs(4 ** 24 * 36 * 8 / 1e15 - 81.06) < 0.01 and abs(4 ** 32 * 128 / 2.3612e21 - 1) < 1e-4
      and abs(4 ** 32 * 512 / 9.4447e21 - 1) < 1e-4, f"{4 ** 24 * 36 * 8 / 1e15:.2f} PB")
summary()
