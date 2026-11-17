"""Sec 1.2 example, (5.1)-(5.2) Jacobians, (5.6)-(5.8) value integration, (5.11), Th 7, Th 8, (5.15), (5.16)-(5.17)."""
import numpy as np
from scipy import integrate, special, stats
from common import check, summary, psi

rng = np.random.default_rng(3)
sm = lambda s: np.exp(s - s.max()) / np.exp(s - s.max()).sum()


def attn(q, Kk, Vv):
    p = sm(Kk @ q / q.size)
    return p @ Vv, p


# Sec 1.2: uniform softmax with nonzero query derivative (answer uses logits <q,k> without 1/d; scale irrelevant)
q, Kk, Vv = np.array([1.0, 0]), np.array([[0, 1.0], [0, -1.0]]), np.array([[1.0], [-1.0]])
h = 1e-6
dq = np.array([(attn(q + h * e, Kk, Vv)[0] - attn(q - h * e, Kk, Vv)[0]) / (2 * h) for e in np.eye(2)]).ravel()
check("Sec1.2 do/dq at uniform softmax", np.allclose(dq, [0, 0.5]), f"do/dq={dq} (answer: (0,1/2)) at zero logits")

# (5.1)-(5.2) Jacobians by finite differences
d, m, dv = 4, 5, 3
q, Kk, Vv = rng.normal(size=d), rng.normal(size=(m, d)), rng.normal(size=(m, dv))
o, p = attn(q, Kk, Vv)
Jq = sum(p[u] * np.outer(Vv[u] - o, Kk[u]) for u in range(m)) / d
fd = np.array([(attn(q + h * e, Kk, Vv)[0] - attn(q - h * e, Kk, Vv)[0]) / (2 * h) for e in np.eye(d)]).T
check("(5.1) J^q", np.abs(Jq - fd).max() < 1e-8, f"max err {np.abs(Jq-fd).max():.1e}")
errk = 0
for u in range(m):
    Jk = p[u] / d * np.outer(Vv[u] - o, q)
    E_ = np.zeros((m, d))
    fdk = []
    for e in np.eye(d):
        E_[:] = 0
        E_[u] = e * h
        fdk.append((attn(q, Kk + E_, Vv)[0] - attn(q, Kk - E_, Vv)[0]) / (2 * h))
    errk = max(errk, np.abs(Jk - np.array(fdk).T).max())
check("(5.2) J^k", errk < 1e-8, f"max err {errk:.1e}")

# (5.6)-(5.8): local contractions with Gaussian values integrated. Positions u<=t, input covariance C, q,k,v = sigma L Z.
M, d, dv, sq, sk, sv = 3, 4, 2, 1.1, 0.9, 1.3
X0 = rng.normal(size=(M, M)); C = X0 @ X0.T / M
Lc = np.linalg.cholesky(C)
t, s = 2, 1
nd = 200000
Zq, Zk, Zv = (rng.normal(size=(nd, M, k)) for k in (d, d, dv))
Q = sq * np.einsum("uv,nvj->nuj", Lc, Zq); Kx = sk * np.einsum("uv,nvj->nuj", Lc, Zk); Vx = sv * np.einsum("uv,nvj->nuj", Lc, Zv)
def probs(tt):
    sc = np.einsum("nj,nuj->nu", Q[:, tt], Kx[:, :tt + 1]) / d
    sc -= sc.max(1, keepdims=True)
    e = np.exp(sc)
    return e / e.sum(1, keepdims=True)
pt, ps = probs(t), probs(s)
ot = np.einsum("nu,nuj->nj", pt, Vx[:, :t + 1]); os_ = np.einsum("nu,nuj->nj", ps, Vx[:, :s + 1])
raw = (ot * os_).sum(1)
pred = dv * sv ** 2 * np.einsum("uv,nu,nv->n", C[:t + 1, :s + 1], pt, ps)
z = (raw.mean() - pred.mean()) / np.sqrt(raw.var() / nd + pred.var() / nd)
check("(5.6) Theta^o value integration", abs(z) < 4, f"raw {raw.mean():.5f} integrated {pred.mean():.5f} z={z:.2f}")
# (5.7) Theta^q = C_ts E tr(J_t J_s^T)
kb_t = np.einsum("nu,nuj->nj", pt, Kx[:, :t + 1]); kb_s = np.einsum("nu,nuj->nj", ps, Kx[:, :s + 1])
Jt = np.einsum("nu,nui,nuj->nij", pt, Vx[:, :t + 1] - ot[:, None], Kx[:, :t + 1]) / d
Js = np.einsum("nu,nui,nuj->nij", ps, Vx[:, :s + 1] - os_[:, None], Kx[:, :s + 1]) / d
raw = C[t, s] * np.einsum("nij,nij->n", Jt, Js)
pred = dv * sv ** 2 * C[t, s] / d ** 2 * np.einsum("nu,nv,uv,nuj,nvj->n", pt, ps, C[:t + 1, :s + 1], Kx[:, :t + 1] - kb_t[:, None], Kx[:, :s + 1] - kb_s[:, None])
z = (raw.mean() - pred.mean()) / np.sqrt(raw.var() / nd + pred.var() / nd)
check("(5.7) Theta^q value integration", abs(z) < 4, f"raw {raw.mean():.6f} integrated {pred.mean():.6f} z={z:.2f}")
# (5.8) Theta^k
raw = np.zeros(nd)
for u in range(t + 1):
    for v in range(s + 1):
        Jtu = pt[:, u, None, None] / d * np.einsum("ni,nj->nij", Vx[:, u] - ot, Q[:, t])
        Jsv = ps[:, v, None, None] / d * np.einsum("ni,nj->nij", Vx[:, v] - os_, Q[:, s])
        raw += C[u, v] * np.einsum("nij,nij->n", Jtu, Jsv)
Ct = (C[None, :t + 1, :s + 1] - np.einsum("nb,ub->nu", ps, C[:t + 1, :s + 1])[:, :, None]
      - np.einsum("na,av->nv", pt, C[:t + 1, :s + 1])[:, None, :] + np.einsum("na,nb,ab->n", pt, ps, C[:t + 1, :s + 1])[:, None, None])
pred = dv * sv ** 2 / d ** 2 * (Q[:, t] * Q[:, s]).sum(1) * np.einsum("uv,nu,nv,nuv->n", C[:t + 1, :s + 1], pt, ps, Ct)
z = (raw.mean() - pred.mean()) / np.sqrt(raw.var() / nd + pred.var() / nd)
check("(5.8) Theta^k value integration", abs(z) < 4, f"raw {raw.mean():.6f} integrated {pred.mean():.6f} z={z:.2f}")

# (5.11) characteristic function of Z_q Z_k^T / d_k
r, dk = 3, 4
U = rng.normal(size=(r, r)) * 0.8
Zq, Zk = rng.normal(size=(400000, r, dk)), rng.normal(size=(400000, r, dk))
Mx = np.einsum("nik,njk->nij", Zq, Zk) / dk
emp = np.cos(np.einsum("ij,nij->n", U, Mx))
pred = np.linalg.det(np.eye(r) + U @ U.T / dk ** 2) ** (-dk / 2)
z = (emp.mean() - pred) / (emp.std() / np.sqrt(emp.size))
check("(5.11) characteristic function", abs(z) < 4, f"pred {pred:.5f} MC {emp.mean():.5f} z={z:.2f}")

# Th 7 Haar averaging
def haar(dd, nn):
    A = rng.normal(size=(nn, dd, dd))
    Qm, R = np.linalg.qr(A)
    return Qm * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
for dd, eps in [(2, 0.0), (8, 0.0), (8, 0.4), (3, 2.0)]:
    x, y = rng.normal(size=dd), rng.normal(size=dd)
    O = haar(dd, 400000)
    val = np.einsum("nij,j,ni->n", O, x, psi(np.einsum("nij,j->ni", O, y), eps))
    rr = np.linalg.norm(y)
    if eps == 0:
        c = dd * special.gamma(dd / 2) / (np.sqrt(np.pi) * special.gamma((dd + 1) / 2)) / rr
    else:
        bet = stats.beta(0.5, (dd - 1) / 2)
        c = dd * integrate.quad(lambda b: b / (rr * np.sqrt(b) + eps) * bet.pdf(b), 0, 1, limit=200)[0]
    z = (val.mean() - c * x @ y) / (val.std() / np.sqrt(val.size))
    check(f"Th7 (5.12)-(5.13) d={dd} eps={eps}", abs(z) < 4, f"pred {c * x @ y:.5f} MC {val.mean():.5f} z={z:.2f}")

# Th 8 two-key softmax and (5.15) tail
for dd, sq_, sd in [(8, 1.0, 1.0), (8, 3.0, 2.0), (2, 2.0, 1.5), (1, 4.0, 4.0)]:
    a = sq_ ** 2 * sd ** 2 / dd ** 2
    f = lambda w_: w_ / np.sinh(np.pi * w_) * (1 + a * w_ * w_) ** (-dd / 2) if w_ > 0 else 1 / np.pi
    pred = integrate.quad(f, 0, np.inf, limit=200)[0]
    qq = rng.normal(size=(2_000_000, dd)) * sq_
    dk = rng.normal(size=(2_000_000, dd)) * sd
    p1 = special.expit((qq * dk).sum(1) / dd)
    val = p1 * (1 - p1)
    z = (val.mean() - pred) / (val.std() / np.sqrt(val.size))
    z1 = (p1.mean() - 0.5) / (p1.std() / np.sqrt(p1.size))
    check(f"Th8 (5.14) d={dd} a={a:.3g}", abs(z) < 4 and abs(z1) < 4, f"pred E p1p2={pred:.6f} MC {val.mean():.6f} z={z:.2f}; E p1 z={z1:.2f}; E p1^2={0.5-pred:.4f}>1/4")
    for Lt in [1.0, 3.0]:
        tail = integrate.quad(f, Lt, np.inf)[0]
        b = 2 * np.exp(-np.pi * Lt) / (1 - np.exp(-2 * np.pi * Lt)) * (Lt / np.pi + 1 / np.pi ** 2)
        if dd == 8 and sq_ == 1.0:
            check(f"(5.15) tail L={Lt}", tail <= b, f"{tail:.3e} <= {b:.3e}")


# (5.16)-(5.17): fourth directional derivative bounds 66 S^4 and 538 S^4, and the expansions
def soft(x):
    e = np.exp(x - x.max())
    return e / e.sum()
worst_i, worst_ij = 0, 0
for _ in range(3000):
    mm = rng.integers(2, 7)
    x = rng.normal(size=mm) * rng.uniform(0.1, 5)
    x -= x.mean()
    x /= np.abs(x).max()          # S = 1 by scale invariance; derivative at t0*x
    Sx = 1.0
    hh = 1e-2
    ts = np.array([-2, -1, 0, 1, 2]) * hh
    t0 = rng.uniform(0, 20)
    P = np.array([soft((t0 + tt) * x) for tt in ts])
    d4 = (P[0] - 4 * P[1] + 6 * P[2] - 4 * P[3] + P[4]) / hh ** 4
    pp = P[:, 0] * P[:, 1]
    d4p = (pp[0] - 4 * pp[1] + 6 * pp[2] - 4 * pp[3] + pp[4]) / hh ** 4
    worst_i = max(worst_i, np.abs(d4).max() / Sx ** 4)
    worst_ij = max(worst_ij, abs(d4p) / Sx ** 4)
check("(5.16) |p_i''''| <= 66 S^4", worst_i <= 66, f"max ratio {worst_i:.3f} (bound 66)")
check("(5.17) |(p_i p_j)''''| <= 538 S^4", worst_ij <= 538, f"max ratio {worst_ij:.3f} (bound 538)")
# expansion vs MC for Gaussian scores of attention form, with remainder bound
mm, dd = 4, 8
for scale in [0.3, 1.0]:
    Kk = rng.normal(size=(mm, dd)) * scale
    qq = rng.normal(size=(2_000_000, dd)) * scale
    s_ = qq @ Kk.T / np.sqrt(dd)
    x = s_ - s_.mean(1, keepdims=True)
    G = x.T @ x / x.shape[0]
    Gpop = (scale ** 2 / dd) * (Kk - Kk.mean(0)) @ (Kk - Kk.mean(0)).T
    e = np.exp(x - x.max(1, keepdims=True)); Pm = e / e.sum(1, keepdims=True)
    Ep = Pm.mean(0)
    pred = 1 / mm + (np.diag(Gpop) - np.trace(Gpop) / mm) / (2 * mm)
    S4 = (np.abs(x).max(1) ** 4).mean()
    Epp = (Pm[:, 0] * Pm[:, 1]).mean()
    predpp = 1 / mm ** 2 + (Gpop[0, 1] + (Gpop[0, 0] + Gpop[1, 1]) / 2 - np.trace(Gpop) / mm) / mm ** 2
    b4 = 3 * (1 + 2 / dd) * (np.diag(Gpop) ** 2).sum()
    check(f"(5.16)/(5.17) expansion remainder scale={scale}",
          np.abs(Ep - pred).max() <= 11 / 4 * S4 + 3e-4 and abs(Epp - predpp) <= 269 / 12 * S4 + 3e-4 and S4 <= b4 * 1.01,
          f"|R_i|max={np.abs(Ep-pred).max():.2e} vs {11/4*S4:.2e}; |R_01|={abs(Epp-predpp):.2e} vs {269/12*S4:.2e}; E||x||^4_inf={S4:.3e} <= {b4:.3e}")
summary()
